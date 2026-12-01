#include "runtime_control.hpp"
#include <chrono>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <iostream>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>
using namespace cppall;
static void require(bool ok, const char *message) {
    if (!ok)
        throw std::runtime_error(message);
}
static bool exists(const std::string &name) {
    int fd = shm_open(name.c_str(), O_RDWR, 0600);
    if (fd < 0)
        return false;
    close(fd);
    return true;
}
static void check_frame_counts(const std::string &name) {
    using S = ProgressStage;
    RuntimeControl owner(name, true), worker(name, false);
    worker.completed(S::inference, 2, 5);
    worker.completed(S::inference, 2, 19);
    worker.completed(S::display, 2, 19);
    require(worker.last_completed(S::inference, 2) == 19, "latest sequence remains available");
    require(worker.completed_count(S::inference, 2) == 2,
            "inference count measures completions, not latest-only sequence gaps");
    require(worker.completed_count(S::display, 2) == 1, "display count is independent");
    require(worker.completed_count(S::inference, 1) == 0, "per-route counters are independent");
    require(worker.completed_count(S::source, 0) == 0, "capture path has no FPS counter overhead");
}
static void check_fps_samples(const std::string &name) {
    RuntimeControl owner(name, true), worker(name, false);
    require(!worker.current_fps(2), "HUD waits for the first shared FPS sample");
    const auto published = owner.publish_fps(2, 20.7494, 21.0514);
    require(std::abs(published.inference_fps - 20.749) < 1e-9 &&
                std::abs(published.display_fps - 21.051) < 1e-9,
            "published FPS sample has millifps precision");
    const auto observed = worker.current_fps(2);
    require(observed && std::abs(observed->inference_fps - published.inference_fps) < 1e-9 &&
                std::abs(observed->display_fps - published.display_fps) < 1e-9,
            "worker HUD reads the same paired sample as the supervisor");
    owner.publish_fps(2, 19.7, 20.7);
    const auto updated = worker.current_fps(2);
    require(updated && std::abs(updated->inference_fps - 19.7) < 1e-9 &&
                std::abs(updated->display_fps - 20.7) < 1e-9,
            "worker observes the next shared sample");
    require(!worker.current_fps(1), "FPS samples are isolated by model route");
}
static void check_stages(const std::string &name) {
    using S = ProgressStage;
    RuntimeControl control(name, true), worker(name, false);
    const std::array<unsigned, 6> routes{0, 0, 0, 1, 1, 1};
    ProgressWatchdog monitor(routes);
    require(!monitor.poll(control, 0, true), "boot is outside watchdog");
    for (unsigned i = 0; i < 6; ++i) worker.model_ready(i);
    worker.source_ready(0);
    require(!monitor.poll(control, 100, true), "slow second camera is not a runtime stall");
    worker.source_ready(1);
    auto publish = [&](int seq) {
        for (unsigned i = 0; i < 2; ++i) worker.completed(S::source, i, seq);
        for (unsigned i = 0; i < 6; ++i) {
            worker.completed(S::inference, i, seq);
            worker.completed(S::display, i, seq);
        }
    };
    publish(0);
    require(!monitor.poll(control, 101, true), "first sampled frame zero counts");
    for (unsigned t = 1; t <= 8; ++t) {
        worker.completed(S::source, 0, t);
        for (unsigned i = 0; i < 3; ++i) {
            worker.completed(S::inference, i, t);
            worker.completed(S::display, i, t);
        }
        auto fault = monitor.poll(control, 101+t, true);
        if (t < 8) require(!fault, "stall grace period");
        else require(fault && fault->stage == S::source && fault->index == 1 && fault->sequence == 0,
                     "blocked capture takes priority over dependent workers");
    }
    auto isolate = [&](S target, bool display) {
        ProgressWatchdog m(routes);
        publish(20);
        require(!m.poll(control, 200, display), "initial observation");
        std::optional<StageStall> fault;
        for (unsigned n = 1; n <= 8; ++n) {
            for (unsigned i = 0; i < 2; ++i) worker.completed(S::source, i, 20+n);
            for (unsigned i = 0; i < 6; ++i) {
                if (i == 2 && target == S::inference) continue;
                worker.completed(S::inference, i, 20+n);
                if (i != 2 || target != S::display) worker.completed(S::display, i, 20+n);
            }
            fault = m.poll(control, 200+n, display);
        }
        if (target == S::display && !display) require(!fault, "headless ignores display");
        else require(fault && fault->stage == target && fault->index == 2 && fault->sequence == 20,
                     "report the blocked stage and last completed frame");
    };
    isolate(S::inference, true); isolate(S::display, true); isolate(S::display, false);
    control.request_stop();
    require(!monitor.poll(control, 400, true), "intentional shutdown bypasses watchdog");
}
struct Children {
    std::vector<pid_t> pids;
    ~Children() {
        for (pid_t pid : pids) {
            int status;
            if (waitpid(pid, &status, WNOHANG) == 0) {
                kill(pid, SIGKILL);
                waitpid(pid, &status, 0);
            }
        }
    }
};
int main(int argc, char **argv) {
    try {
        if (argc == 4 && std::string(argv[1]) == "--child") {
            RuntimeControl opened(argv[2], false);
            unsigned index = std::stoul(argv[3]);
            if (index < 6)
                opened.model_ready(index);
            else
                opened.source_ready(index - 6);
            auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
            while (!opened.stopped() && std::chrono::steady_clock::now() < deadline)
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
            return opened.stopped() && opened.models_ready() && opened.sources_ready() ? 0 : 2;
        }
        const std::string prefix = "/cpp_control_test_" + std::to_string(getpid());
        check_frame_counts(prefix + "_fps");
        check_fps_samples(prefix + "_shared_fps");
        check_stages(prefix + "_progress");
        const auto name = prefix + "_flags";
        {
            RuntimeControl owner(name, true);
            require(!owner.models_ready() && !owner.sources_ready() && !owner.stopped(), "fresh state");
            bool collision = false;
            try {
                RuntimeControl duplicate(name, true);
            } catch (const std::exception &) {
                collision = true;
            }
            require(collision && exists(name), "collision must not unlink another owner's control");
            for (unsigned i = 0; i < 5; ++i)
                owner.model_ready(i);
            require(!owner.models_ready(), "start waits for all six models");
            owner.model_ready(5);
            owner.model_ready(5);
            require(owner.models_ready() && !owner.sources_ready(), "duplicate readiness is idempotent");
            owner.source_ready(0);
            require(!owner.sources_ready(), "duration waits for both cameras");
            owner.source_ready(1);
            require(owner.sources_ready(), "both sources ready");
            RuntimeControl reader(name, false);
            owner.request_stop();
            require(reader.stopped(), "stop shared across mappings");
        }
        require(!exists(name), "owner cleans the control object");
        const auto concurrent = prefix + "_exec";
        {
            RuntimeControl owner(concurrent, true);
            Children children;
            for (unsigned i = 0; i < 8; ++i) {
                pid_t pid = fork();
                require(pid >= 0, "fork");
                if (!pid) {
                    auto index = std::to_string(i);
                    execl("/proc/self/exe", "control_tests", "--child", concurrent.c_str(), index.c_str(),
                          nullptr);
                    _exit(127);
                }
                children.pids.push_back(pid);
            }
            auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
            while ((!owner.models_ready() || !owner.sources_ready()) &&
                   std::chrono::steady_clock::now() < deadline)
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
            require(owner.models_ready() && owner.sources_ready(), "eight exec workers publish readiness");
            owner.request_stop();
            for (pid_t pid : children.pids) {
                int status = 0;
                require(waitpid(pid, &status, 0) == pid && WIFEXITED(status) && WEXITSTATUS(status) == 0,
                        "each exec worker observes stop and exits");
            }
            children.pids.clear();
        }
        require(!exists(concurrent), "control cleanup after eight-worker shutdown");
        std::cout << "PASS startup barrier, exec workers, shared stop, ownership and cleanup\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
