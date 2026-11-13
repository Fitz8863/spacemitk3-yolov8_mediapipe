#pragma once
#include <nlohmann/json.hpp>
#include <chrono>
#include <atomic>
#include <unistd.h>
#include <filesystem>
#include <fstream>
#include <string>
#include <stdexcept>
#include <pthread.h>
#include <sched.h>
namespace cppall {
using Json = nlohmann::json;
using Clock = std::chrono::steady_clock;
inline double seconds() { return std::chrono::duration<double>(Clock::now().time_since_epoch()).count(); }
inline double thread_seconds() {
    timespec t{};
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t))
        throw std::runtime_error("thread clock failed");
    return t.tv_sec + t.tv_nsec * 1e-9;
}
inline void bind_x100() {
    cpu_set_t mask;
    CPU_ZERO(&mask);
    for (int i = 0; i < 8; ++i)
        CPU_SET(i, &mask);
    if (pthread_setaffinity_np(pthread_self(), sizeof(mask), &mask))
        throw std::runtime_error("cannot bind caller to X100");
}
inline Json read_json(const std::filesystem::path &p, Json fallback = Json::object()) {
    std::ifstream f(p);
    if (!f)
        return fallback;
    Json j;
    f >> j;
    return j;
}
inline void write_json(const std::filesystem::path &p, const Json &j) {
    auto tmp = p;
    static std::atomic<unsigned> next{0};
    tmp += ".tmp."+std::to_string(getpid())+"."+std::to_string(next.fetch_add(1));
    {
        std::ofstream f(tmp);
        if (!f)
            throw std::runtime_error("cannot write " + tmp.string());
        f << j.dump(2) << '\n';
        if (!f)
            throw std::runtime_error("write failed " + tmp.string());
    }
    std::filesystem::rename(tmp, p);
}
} // namespace cppall
