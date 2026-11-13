#include "bridge.hpp"
#include <dlfcn.h>
#include <stdexcept>
namespace cppall {
NativeLibrary::NativeLibrary(const std::filesystem::path &path) {
    handle_ = dlopen(path.c_str(), RTLD_NOW | RTLD_GLOBAL);
    if (!handle_)
        throw std::runtime_error("load " + path.string() + ": " + dlerror());
}
NativeLibrary::~NativeLibrary() {
    if (handle_)
        dlclose(handle_);
}
void *NativeLibrary::symbol(const char *name) const {
    dlerror();
    auto p = dlsym(handle_, name);
    if (const char *error = dlerror())
        throw std::runtime_error(std::string(name) + ": " + error);
    return p;
}
HandApi::HandApi(const std::filesystem::path &path) : library(path) {
    create = library.get<decltype(create)>("hm_create");
    run_copy = library.get<decltype(run_copy)>("hm_run_copy");
    error = library.get<decltype(error)>("hm_error");
    affinity = library.get<decltype(affinity)>("hm_affinity");
    destroy = library.get<decltype(destroy)>("hm_delete");
    crop = library.get<decltype(crop)>("hm_crop");
    crop_error = library.get<decltype(crop_error)>("hm_crop_error");
}
YoloApi::YoloApi(const std::filesystem::path &path) : library(path) {
    create = library.get<decltype(create)>("yolo_create");
    run = library.get<decltype(run)>("yolo_run");
    error = library.get<decltype(error)>("yolo_error");
    binding = library.get<decltype(binding)>("yolo_binding");
    destroy = library.get<decltype(destroy)>("yolo_close");
}
CameraApi::CameraApi(const std::filesystem::path &path) : library(path) {
    open = library.get<decltype(open)>("cam_open");
    read = library.get<decltype(read)>("cam_read");
    error = library.get<decltype(error)>("cam_error");
    status = library.get<decltype(status)>("cam_status");
    close = library.get<decltype(close)>("cam_close");
    gpu_create = library.get<decltype(gpu_create)>("gp_create");
    gpu_run = library.get<decltype(gpu_run)>("gp_run");
    gpu_error = library.get<decltype(gpu_error)>("gp_error");
    gpu_device = library.get<decltype(gpu_device)>("gp_device");
    gpu_close = library.get<decltype(gpu_close)>("gp_close");
}
} // namespace cppall
