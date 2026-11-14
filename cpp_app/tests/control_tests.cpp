#include "runtime_control.hpp"
#include <chrono>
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
