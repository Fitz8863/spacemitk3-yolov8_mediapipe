#pragma once
#include "common.hpp"
#include <map>
#include <vector>
namespace cppall {
Json thread_snapshot(int pid);
Json ep_activity(const Json &before, const Json &after, const std::vector<int> &requested);
Json runtime_evidence(int pid);
Json advise_large_pages();
} // namespace cppall
