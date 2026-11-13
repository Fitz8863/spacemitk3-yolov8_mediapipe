#include <onnxruntime_cxx_api.h>
#include "ep_affinity_adapter.h"
#include <spacemit_ort_env.h>
#include <cstring>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace {
thread_local std::string error;
struct Model {
  Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "mediapi_hand"};
  std::unique_ptr<Ort::Session> session;
  std::vector<int64_t> shape;
  std::string input;
  std::vector<std::string> names;
  std::vector<const char*> outputs;
  std::vector<Ort::Value> values;
  std::string binding="{\"configured\":false}";
  bool accelerated=false;
};
}

extern "C" {
const char* hm_affinity(void* handle) {
  auto* m=static_cast<Model*>(handle);
  if (m->accelerated) m->binding=ep_binding_json();
  return m->binding.c_str();
}
const char* hm_error() { return error.c_str(); }
void* hm_create(const char* path, int threads, int accelerated, const char* affinity) {
  try {
    if (accelerated) configure_ep_binding(threads,affinity);
    auto m = std::make_unique<Model>();
    m->accelerated=accelerated;
    Ort::SessionOptions options;
    options.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
    options.SetIntraOpNumThreads(threads);
    options.SetInterOpNumThreads(1);
    options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    options.AddConfigEntry("session.intra_op.allow_spinning", "0");
    if (const char* profile=std::getenv("MEDIAPI_PROFILE_PREFIX"))
      options.EnableProfiling(profile);
    if (accelerated) {
      std::unordered_map<std::string,std::string> ep;
      ep["SPACEMIT_EP_INTRA_THREAD_NUM"] = std::to_string(threads);
      ep["SPACEMIT_EP_INTER_THREAD_NUM"] = "1";
      ep["SPACEMIT_EP_INTRA_THREAD_AFFINITY"] = affinity;
      if (const char* profile = std::getenv("MEDIAPI_EP_PROFILE"))
        ep["SPACEMIT_EP_DEBUG_PROFILE"] = profile;
      auto status=Ort::SessionOptionsSpaceMITEnvInit(options, ep);
        if (!status.IsOK()) throw std::runtime_error(status.GetErrorMessage());
    }
    m->session = std::make_unique<Ort::Session>(m->env, path, options);
    if (accelerated) m->binding=ep_binding_json();
    Ort::AllocatorWithDefaultOptions allocator;
    m->input = m->session->GetInputNameAllocated(0, allocator).get();
    m->shape = m->session->GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
    for (size_t i=0; i<m->session->GetOutputCount(); ++i)
      m->names.emplace_back(m->session->GetOutputNameAllocated(i, allocator).get());
    for (auto& name:m->names) m->outputs.push_back(name.c_str());
    return m.release();
  } catch (const std::exception& e) { error=e.what(); return nullptr; }
}

int hm_run(void* handle, float* data, size_t count) {
  try {
    auto& m=*static_cast<Model*>(handle);
    size_t expected=1;
    for (auto d:m.shape) expected*=d;
    if (count != expected) throw std::runtime_error("Input element count mismatch");
    auto memory=Ort::MemoryInfo::CreateCpu(OrtArenaAllocator,OrtMemTypeDefault);
    auto input=Ort::Value::CreateTensor<float>(memory,data,count,m.shape.data(),m.shape.size());
    const char* names[]={m.input.c_str()};
    m.values=m.session->Run(Ort::RunOptions{nullptr}, names,&input,1,
                            m.outputs.data(),m.outputs.size());
    if (m.accelerated && ep_binding_json().find("\"configured\":true")==std::string::npos)
      throw std::runtime_error("EP core adapter was not loaded; start with ./run.sh");
    return 0;
  } catch (const std::exception& e) { error=e.what(); return -1; }
}

int hm_run_copy(void* handle,float* data,size_t count,
                float** destinations,const size_t* sizes,size_t outputs) {
  try {
    if (!handle || !destinations || !sizes)
      throw std::runtime_error("Invalid output destinations");
    auto& m=*static_cast<Model*>(handle);
    if (outputs!=m.outputs.size()) throw std::runtime_error("Output count mismatch");
    for (size_t i=0;i<outputs;++i)
      if (!destinations[i]) throw std::runtime_error("Null output destination");
    if (hm_run(handle,data,count)) return -1;
    for (size_t i=0;i<outputs;++i) {
      const auto actual=m.values[i].GetTensorTypeAndShapeInfo().GetElementCount();
      if (actual!=sizes[i]) throw std::runtime_error("Output size mismatch");
      std::memcpy(destinations[i],m.values[i].GetTensorData<float>(),actual*sizeof(float));
    }
    return 0;
  } catch (const std::exception& e) { error=e.what(); return -1; }
}

const float* hm_output(void* handle, int index, size_t* count) {
  try {
    auto& value=static_cast<Model*>(handle)->values.at(index);
    *count=value.GetTensorTypeAndShapeInfo().GetElementCount();
    return value.GetTensorData<float>();
  } catch (const std::exception& e) { error=e.what(); *count=0; return nullptr; }
}

void hm_delete(void* handle) {
  auto* m=static_cast<Model*>(handle);
  if (std::getenv("MEDIAPI_PROFILE_PREFIX")) {
    try {
      Ort::AllocatorWithDefaultOptions allocator;
      auto path=m->session->EndProfilingAllocated(allocator);
      std::cout << "ORT_PROFILE " << path.get() << std::endl;
    } catch (const std::exception& e) { error=e.what(); }
  }
  delete m;
}
}
