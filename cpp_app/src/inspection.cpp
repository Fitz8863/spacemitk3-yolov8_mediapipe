#include "inspection.hpp"
#include <algorithm>
#include <fstream>
#include <set>
#include <sstream>
#include <sys/mman.h>
#include <unistd.h>
namespace cppall {
static std::set<int> parse_cpus(const std::string &mask) {
    std::set<int> cpus;
    std::stringstream input(mask);
    std::string part;
    while (std::getline(input, part, ',')) {
        auto dash = part.find('-');
        int first = std::stoi(part),
            last = dash == std::string::npos ? first : std::stoi(part.substr(dash + 1));
        for (int i = first; i <= last; ++i)
            cpus.insert(i);
    }
    return cpus;
}
Json thread_snapshot(int pid) {
    Json out = Json::object();
    std::filesystem::path dir = "/proc/" + std::to_string(pid) + "/task";
    if (!std::filesystem::exists(dir))
        return out;
    for (const auto &task : std::filesystem::directory_iterator(dir)) {
        std::ifstream stat(task.path() / "stat"), status(task.path() / "status");
        std::string text;
        std::getline(stat, text);
        auto pos = text.rfind(')');
        if (pos == std::string::npos)
            continue;
        std::stringstream fields(text.substr(pos + 2));
        std::vector<std::string> f;
        std::string value;
        while (fields >> value)
            f.push_back(value);
        std::string mask;
        while (std::getline(status, text))
            if (text.starts_with("Cpus_allowed_list:")) {
                mask = text.substr(text.find(':') + 1);
                mask.erase(0, mask.find_first_not_of(" \t"));
                break;
            }
        if (f.size() < 37 || mask.empty())
            continue;
        out[task.path().filename().string()] = {{"allowed", mask},
                                                {"ticks", std::stoll(f[11]) + std::stoll(f[12])},
                                                {"cpu", std::stoi(f[36])},
                                                {"starttime", std::stoll(f[19])}};
    }
    return out;
}
Json ep_activity(const Json &before, const Json &after, const std::vector<int> &requested) {
    Json active = Json::array(), bad = Json::array();
    std::set<int> observed;
    std::set<int> target(requested.begin(), requested.end());
    for (auto &[tid, row] : after.items()) {
        long long delta = row.at("ticks");
        bool fresh = !before.contains(tid) || before[tid]["starttime"] != row["starttime"];
        if (!fresh)
            delta -= before[tid]["ticks"].get<long long>();
        if (delta <= 0)
            continue;
        auto cpus = parse_cpus(row.at("allowed"));
        if (!cpus.empty() && *cpus.rbegin() < 8)
            continue;
        Json item = row;
        item["tid"] = std::stoi(tid);
        item["delta_ticks"] = delta;
        item["new_during_window"] = fresh;
        active.push_back(item);
        if (cpus.size() != 1 || !target.count(*cpus.begin()))
            bad.push_back(item);
        else
            observed.insert(*cpus.begin());
    }
    std::vector<int> cpus(observed.begin(), observed.end());
    return {{"actual_ep_cpus", cpus},
            {"active_ep_threads", active},
            {"unexpected_active_threads", bad},
            {"binding_verified", bad.empty() && cpus == requested}};
}
Json runtime_evidence(int pid) {
    Json fds = Json::object(), libraries = Json::array();
    auto root = std::filesystem::path("/proc") / std::to_string(pid);
    std::error_code ec;
    for (const auto &fd : std::filesystem::directory_iterator(root / "fd", ec)) {
        auto target = std::filesystem::read_symlink(fd.path(), ec).string();
        if (!ec && target.starts_with("/dev/video"))
            fds[fd.path().filename().string()] = target;
        ec.clear();
    }
    std::ifstream maps(root / "maps");
    std::set<std::string> unique;
    std::string line;
    while (std::getline(maps, line))
        if (line.find("libspacemit") != std::string::npos ||
            line.find("libonnxruntime") != std::string::npos || line.find("libspert") != std::string::npos ||
            line.find("libPVR") != std::string::npos || line.find("libOpenCL") != std::string::npos ||
            line.find("libv4l2") != std::string::npos) {
            auto pos = line.find_last_of(' ');
            if (pos != std::string::npos)
                unique.insert(line.substr(pos + 1));
        }
    for (const auto &lib : unique)
        libraries.push_back(lib);
    return {{"device_fds", fds}, {"libraries", libraries}};
}
Json advise_large_pages() {
    const size_t page = sysconf(_SC_PAGESIZE), huge = 2 * 1024 * 1024, limit = 512 * 1024 * 1024;
    Json report = {{"eligible_bytes", 0}, {"collapsed_bytes", 0}, {"scope", "private process memory"}};
    std::ifstream maps("/proc/self/maps");
    std::string line;
    std::vector<std::pair<uintptr_t, size_t>> regions;
    while (std::getline(maps, line)) {
        std::stringstream s(line);
        std::string addresses, perms, offset, dev, inode, name;
        s >> addresses >> perms >> offset >> dev >> inode >> name;
        if (perms != "rw-p" || inode != "0" || (!name.empty() && name != "[heap]"))
            continue;
        auto dash = addresses.find('-');
        uintptr_t low = std::stoull(addresses.substr(0, dash), nullptr, 16),
                  high = std::stoull(addresses.substr(dash + 1), nullptr, 16);
        low = (low + huge - 1) / huge * huge;
        high = high / huge * huge;
        if (high > low)
            regions.emplace_back(low, high - low);
    }
    size_t eligible = 0, collapsed = 0;
    for (auto [low, size] : regions) {
        std::vector<unsigned char> resident(size / page);
        if (mincore(reinterpret_cast<void *>(low), size, resident.data()))
            continue;
        for (size_t off = 0; off < size && eligible < limit; off += huge) {
            size_t count = 0;
            for (size_t i = off / page; i < (off + huge) / page; ++i)
                count += (resident[i] & 1);
            if (count < (huge / page) * .9)
                continue;
            eligible += huge;
            void *address = reinterpret_cast<void *>(low + off);
            madvise(address, huge, MADV_HUGEPAGE);
            if (madvise(address, huge, 25) == 0)
                collapsed += huge;
        }
    }
    report["eligible_bytes"] = eligible;
    report["collapsed_bytes"] = collapsed;
    return report;
}
} // namespace cppall
