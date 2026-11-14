#include "frame_pool.hpp"
#include "config.hpp"
#include "inspection.hpp"
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <sys/wait.h>
#include <unistd.h>
using namespace cppall;
static void require(bool test, const char *message) {
    if (!test)
        throw std::runtime_error(message);
}
int main() {
    try {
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
        std::cout << "PASS shared leases, latest selection, abort, backpressure, cross-process mapping\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
