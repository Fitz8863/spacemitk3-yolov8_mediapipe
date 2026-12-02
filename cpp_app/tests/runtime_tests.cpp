#include "frame_pool.hpp"
#include "config.hpp"
#include "../src/hand_tracking.hpp"
#include "inspection.hpp"
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <sys/wait.h>
#include <unistd.h>
using namespace cppall;
static void require(bool test, const char *message) {
    if (!test)
        throw std::runtime_error(message);
}
static HandResult synthetic_hand(float wrist_x, float wrist_y, float scale_x = 1.f,
                                 bool mirror = false) {
    constexpr std::array<std::array<float, 2>, 21> shape = {{
        {0, 0},   {-20, -10}, {-35, -18}, {-48, -29}, {-58, -41}, {-20, -27}, {-22, -49},
        {-23, -69}, {-24, -88}, {-7, -32}, {-7, -57}, {-7, -79}, {-7, -98}, {8, -29},
        {10, -51}, {11, -70}, {12, -86}, {23, -24}, {27, -43}, {29, -59}, {31, -73},
    }};
    HandResult hand;
    hand.presence = .8f;
    for (int i = 0; i < 21; ++i) {
        const float x = shape[i][0] * scale_x * (mirror ? -1.f : 1.f);
        hand.points[i] = {wrist_x + x, wrist_y + shape[i][1], 0};
    }
    return hand;
}
static void check_hand_deduplication() {
    auto first = synthetic_hand(70, 130);
    auto duplicate = synthetic_hand(73, 128, 1.02f);
    duplicate.presence = .95f;
    require(hand_tracking::duplicate_hands(first, duplicate), "recognize duplicate hand landmarks");

    auto nearby_hand = synthetic_hand(115, 130);
    require(!hand_tracking::duplicate_hands(first, nearby_hand),
            "keep two distinct hands with overlapping landmark bounds");
    auto different_pose = synthetic_hand(70, 130, 1.f, true);
    require(!hand_tracking::duplicate_hands(first, different_pose),
            "keep different hand poses at the same location");

    auto invalid = duplicate;
    invalid.points[5].x = std::numeric_limits<float>::quiet_NaN();
    require(!hand_tracking::duplicate_hands(first, invalid), "ignore non-finite landmark geometry");

    std::vector<HandResult> hands{first};
    std::vector<Roi> next_rois{{70, 130, 180, 0}};
    hand_tracking::merge_hand(duplicate, {73, 128, 184, 0}, 2, hands, next_rois);
    require(hands.size() == 1 && hands.front().presence == duplicate.presence && next_rois.size() == 1 &&
                next_rois.front().cx == 73,
            "retain the higher-confidence duplicate and its matching next ROI");
    hand_tracking::merge_hand(nearby_hand, {115, 130, 180, 0}, 2, hands, next_rois);
    require(hands.size() == 2 && next_rois.size() == 2, "retain both distinct hand tracks");

    cv::Mat original(180, 240, CV_8UC3, cv::Scalar::all(0));
    cv::Mat rendered = original.clone();
    draw_hands(rendered, hands, 1.0);
    for (const auto &hand : hands) {
        const int x = int(std::nearbyint(hand.points[0].x));
        const int y = int(std::nearbyint(hand.points[0].y));
        require(rendered.at<cv::Vec3b>(y, x) == cv::Vec3b(40, 240, 40),
                "draw a skeleton wrist for each accepted hand");
    }
}
int main() {
    try {
        check_hand_deduplication();
        std::string name = "/cpp_test_" + std::to_string(getpid());
        FramePool pool(name, 16, 12, 8, 3, true);
        FramePool::Writer first;
        require(pool.reserve(0, first), "reserve first");
        std::memset(first.bgr, 42, 16 * 12 * 3);
        FramePool::Meta meta;
        meta.sequence = 0;
        first.commit(meta);
        FramePool::Lease a, b;
        require(pool.acquire(-1, a, 10), "first reader");
        require(pool.acquire(-1, b, 10), "second reader");
        require(pool.readers() == 2, "reader refs");
        FramePool::Writer second;
        require(pool.reserve(1, second), "reserve second");
        std::memset(second.bgr, 64, 16 * 12 * 3);
        meta.sequence = 1;
        second.commit(meta);
        FramePool::Lease c;
        require(pool.acquire(0, c, 10), "latest reader");
        FramePool::Writer third;
        require(pool.reserve(2, third), "third slot");
        meta.sequence = 2;
        third.commit(meta);
        FramePool::Writer full;
        require(!pool.reserve(3, full), "never overwrite leased slots");
        require(a.bgr[0] == 42 && b.bgr[0] == 42 && c.bgr[0] == 64, "leases remained immutable");
        a.release();
        b.release();
        c.release();
        require(pool.readers() == 0, "all refs released");
        {
            FramePool::Writer abandoned;
            require(pool.reserve(3, abandoned), "abort reservation");
        }
        FramePool::Writer retry;
        require(pool.reserve(3, retry), "aborted slot reusable");
        meta.sequence = 3;
        retry.commit(meta);
        FramePool::Lease none;
        require(!pool.acquire(3, none, 2), "no duplicate frames");
        pid_t child = fork();
        if (!child) {
            try {
                FramePool opened(name, 16, 12, 8, 3, false);
                FramePool::Lease read;
                bool valid = opened.acquire(2, read, 30) && read.meta.sequence == 3;
                read.release();
                _exit(valid ? 0 : 2);
            } catch (...) {
                _exit(3);
            }
        }
        int status = 0;
        waitpid(child, &status, 0);
        require(WIFEXITED(status) && WEXITSTATUS(status) == 0, "cross-process open and consume");
        require(pool.readers() == 0, "child released its shared input");
        auto original =
            std::filesystem::canonical("/proc/self/exe").parent_path().parent_path().parent_path() /
            "config.json";
        auto cfg = load_config(original);
        require(cfg.workers.at("yolov8s").affinity == "9;10", "fixed core groups");
        auto bad = cfg.used;
        bad.erase("metrics");
        auto config_test = std::filesystem::temp_directory_path() /
                           ("cpp-config-test-" + std::to_string(getpid()) + ".json");
        write_json(config_test, bad);
        require(load_config(config_test).prepare_fps == cfg.prepare_fps,
                "runtime does not require metrics or an output directory");
        bad["yolov8s"]["ep_affinity"] = "11;15";
        write_json(config_test, bad);
        bool rejected = false;
        try {
            load_config(config_test);
        } catch (const std::exception &) {
            rejected = true;
        }
        std::filesystem::remove(config_test);
        require(rejected, "reject conflicting model cores");
        Json first_snapshot = {{"1", {{"allowed", "11"}, {"ticks", 10}, {"starttime", 1}, {"cpu", 11}}}};
        Json after_snapshot = first_snapshot;
        after_snapshot["1"]["ticks"] = 20;
        require(ep_activity(first_snapshot, after_snapshot, {11})["binding_verified"].get<bool>(),
                "activity on requested core");
        require(!ep_activity(first_snapshot, after_snapshot, {15})["binding_verified"].get<bool>(),
                "detect wrong active core");
        std::cout << "PASS hand deduplication, distinct nearby hands, skeleton rendering, shared leases, "
                     "backpressure, cross-process mapping\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
