#include "config.hpp"
#include "hand_pipeline.hpp"
#include <opencv2/videoio.hpp>
#include <cmath>
#include <iostream>
#include <stdexcept>

using namespace cppall;

static void require(bool ok, const std::string &message) {
    if (!ok)
        throw std::runtime_error(message);
}

static void test_single_hand_rescan(const AppConfig &config) {
    auto worker = config.workers.at("mediapi");
    worker.tracking = true;
    worker.landmark_batch = true;
    worker.landmark_overlap = true;
    worker.recheck_interval = 5;
    HandPipeline pipeline(config.root, worker);
    bind_x100();
    pipeline.warmup();
    cv::VideoCapture video(config.root / "demo/customer-demo.mp4");
    cv::Mat frame;
    require(video.set(cv::CAP_PROP_POS_MSEC, 35000) && video.read(frame), "read the fixed single-hand frame");
    std::vector<std::string> calls;
    pipeline.observe_tensor = [&](const std::string &model, const auto &) { calls.push_back(model); };
    for (int i = 0; i <= 2 * worker.recheck_interval; ++i) {
        calls.clear();
        HandStats stats;
        const auto hands = pipeline.process(frame, stats, false);
        require(hands.size() == 1, "the tracked and redetected palm must produce one skeleton");
        require(stats.palm_runs == (i % worker.recheck_interval == 0), "periodic palm scan cadence changed");
        if (i > 0 && stats.palm_runs)
            require(calls == std::vector<std::string>{"palm", "batch"},
                    "validate the tracked hand and overlapping palm in one landmark batch");
    }
    // The second hand appears immediately after a rescan, at the start of the full interval.
    require(video.set(cv::CAP_PROP_POS_MSEC, 7000) && video.read(frame), "read the fixed dual-hand frame");
    for (int i = 0; i < worker.recheck_interval; ++i) {
        HandStats stats;
        const auto hands = pipeline.process(frame, stats, false);
        if (hands.size() == 2) {
            const auto delta = hands[0].points[0] - hands[1].points[0];
            if (std::hypot(delta.x, delta.y) > 150)
                return;
        }
    }
    throw std::runtime_error("second distinct hand missing at the next scheduled scan");
}

int main(int argc, char **argv) {
    try {
        cv::setNumThreads(1);
        const auto root =
            std::filesystem::canonical("/proc/self/exe").parent_path().parent_path().parent_path();
        const auto config = load_config(root / "config.json");
        if (argc == 2 && std::string(argv[1]) == "--single-rescan") {
            test_single_hand_rescan(config);
            return 0;
        }
        auto worker = config.workers.at("mediapi");
        worker.tracking = true;
        worker.recheck_interval = 1;
        HandPipeline pipeline(config.root, worker);
        bind_x100();
        pipeline.warmup();

        cv::VideoCapture video(config.root / "demo/customer-demo.mp4");
        require(video.isOpened(), "open the fixed customer demo");
        const double fps = video.get(cv::CAP_PROP_FPS);
        require(std::isfinite(fps) && fps > 0, "read the customer demo frame rate");

        int source_frame = 0;
        int sample_index = 0;
        int dual_hand_frames = 0;
        cv::Mat frame;
        while (source_frame < int(std::round(fps * 10.0)) && video.read(frame)) {
            const int target_frame = int(std::llround(sample_index * fps / 20.0));
            if (source_frame >= target_frame) {
                HandStats stats;
                const auto hands = pipeline.process(frame, stats, false);
                const double timestamp = source_frame / fps;
                if (timestamp >= 5.0 && timestamp <= 9.0) {
                    if (hands.size() != 2) {
                        throw std::runtime_error("expected two hands at " + std::to_string(timestamp) +
                                                 " seconds, got " + std::to_string(hands.size()));
                    }
                    const double wrist_distance =
                        std::hypot(double(hands[0].points[0].x - hands[1].points[0].x),
                                   double(hands[0].points[0].y - hands[1].points[0].y));
                    if (wrist_distance <= 150) {
                        throw std::runtime_error("duplicate skeletons at " + std::to_string(timestamp) +
                                                 " seconds");
                    }

                    cv::Mat rendered = frame.clone();
                    draw_hands(rendered, hands, 1.0);
                    for (const auto &hand : hands) {
                        const int x = int(std::nearbyint(hand.points[0].x));
                        const int y = int(std::nearbyint(hand.points[0].y));
                        if (x < 0 || x >= rendered.cols || y < 0 || y >= rendered.rows ||
                            rendered.at<cv::Vec3b>(y, x) != cv::Vec3b(40, 240, 40)) {
                            throw std::runtime_error("missing skeleton drawing at " +
                                                     std::to_string(timestamp) + " seconds");
                        }
                    }
                    ++dual_hand_frames;
                }
                ++sample_index;
            }
            ++source_frame;
        }
        require(dual_hand_frames == 81, "check all 81 sampled dual-hand frames from 5 to 9 seconds");
        std::cout << "PASS startup-to-dual-hand replay, distinct skeletons and rendering on "
                  << dual_hand_frames << " frames\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
