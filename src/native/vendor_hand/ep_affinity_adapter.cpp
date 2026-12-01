// EP builds use either the count-only or the configured SpeRT stream entry point.
#include "ep_affinity_adapter.h"
#include <spert_engine.hpp>
#include <dlfcn.h>
#include <atomic>
#include <algorithm>
#include <fstream>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <vector>
#include <set>

namespace {
std::mutex config_mutex;
std::vector<int> linux_cpus;
std::vector<int> runtime_cores;
std::atomic<unsigned> configured_streams{0};
}

void configure_ep_binding(int threads,const char* text) {
  std::string value=text?text:"";
  if (value.empty() || value.front()==';' || value.back()==';' || value.find(";;")!=std::string::npos ||
      value.find_first_not_of("0123456789;")!=std::string::npos)
    throw std::runtime_error("Invalid ep_affinity; example: 10;11");
  std::vector<int> cpus,cores;
  std::set<int> unique;
  std::stringstream parser(value);std::string token;
  while (std::getline(parser,token,';')) {
    int cpu=std::stoi(token);
    if (cpu<8 || cpu>15 || !unique.insert(cpu).second)
      throw std::runtime_error("ep_affinity requires distinct A100 Linux CPU IDs 8..15");
    std::ifstream online("/sys/devices/system/cpu/cpu"+std::to_string(cpu)+"/online");
    int enabled=0;
    if (!(online>>enabled) || enabled!=1) throw std::runtime_error("Requested EP CPU is offline");
    cpus.push_back(cpu);cores.push_back(cpu);
  }
  if (static_cast<int>(cpus.size())!=threads)
    throw std::runtime_error("ep_affinity CPU count must equal intra_threads");
  std::lock_guard<std::mutex> lock(config_mutex);
  if (!linux_cpus.empty() && linux_cpus!=cpus)
    throw std::runtime_error("EP sessions share a core selection; restart to change ep_affinity");
  linux_cpus=cpus;runtime_cores=cores;
}

std::string ep_binding_json() {
  std::lock_guard<std::mutex> lock(config_mutex);

  std::ostringstream out;
  out << "{\"configured\":" << (configured_streams.load()>0?"true":"false") << ",\"linux_cpus\":[";
  for (size_t i=0;i<linux_cpus.size();++i) out << (i?",":"") << linux_cpus[i];
  out << "],\"runtime_core_ids\":[";
  for (size_t i=0;i<runtime_cores.size();++i) out << (i?",":"") << runtime_cores[i];
  out << "],\"configured_streams\":" << configured_streams.load() << "}";
  return out.str();
}

namespace spert { namespace detail {
StreamState* stream_create_config_with_backend(BackendInstance* backend, uint32_t count,
                                               const int* ids, uint32_t id_count) {
  using Create = decltype(&stream_create_config_with_backend);
  static const auto create = reinterpret_cast<Create>(dlsym(
      RTLD_NEXT, "_ZN5spert6detail33stream_create_config_with_backendEPNS0_15BackendInstanceEjPKij"));
  if (!create) return nullptr;
  std::lock_guard<std::mutex> lock(config_mutex);
  if (runtime_cores.empty()) return create(backend,count,ids,id_count);
  const uint32_t selected=count==0?runtime_cores.size():std::min<uint32_t>(count,runtime_cores.size());
  auto* stream=create(backend,selected,runtime_cores.data(),selected);
  if (stream && stream_granted(stream)==selected) configured_streams.fetch_add(1);
  return stream;
}

StreamState* stream_create_with_backend(BackendInstance* backend, uint32_t count) {
  return stream_create_config_with_backend(backend,count,nullptr,0);
}
}}
