#include "bridge.hpp"
#include "config.hpp"
#include <cmath>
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
SourceApi::SourceApi(const std::filesystem::path &path, const StreamConfig &stream)
    : library_(path), input_(nullptr, library_.get<Close>(stream.type == "file" ? "file_close" : "cam_close")) {
    const bool file = stream.type == "file";
    read_ = library_.get<decltype(read_)>(file ? "file_read" : "cam_read");
    error_ = library_.get<decltype(error_)>(file ? "file_error" : "cam_error");
    gpu_create = library_.get<decltype(gpu_create)>("gp_create");
    gpu_run = library_.get<decltype(gpu_run)>("gp_run");
    gpu_error = library_.get<decltype(gpu_error)>("gp_error");
    gpu_device = library_.get<decltype(gpu_device)>("gp_device");
    gpu_close = library_.get<decltype(gpu_close)>("gp_close");
    if (file) {
        auto open = library_.get<void *(*)(const char *, int, const char *)>("file_open");
        input_.reset(open(stream.source.c_str(), stream.loop, stream.decoder.c_str()));
    } else {
        auto open = library_.get<void *(*)(const char *, int, int, int, const char *)>("cam_open");
        input_.reset(open(stream.source.c_str(), stream.width, stream.height, static_cast<int>(stream.fps),
                          stream.decoder.c_str()));
    }
    if (!input_)
        throw std::runtime_error(stream.name + " (" + stream.source + "): " + error_());
    if (file) {
        auto status = library_.get<const char *(*)(void *)>("file_status");
        auto info = Json::parse(status(input_.get()));
        const int width = info.at("width"), height = info.at("height");
        const double fps = info.at("fps");
        // Allow decimal notation for common fractional rates such as 30000/1001.
        if (width != stream.width || height != stream.height || std::abs(fps - stream.fps) > .001)
            throw std::runtime_error(stream.name + ": MP4 format mismatch for " + stream.source +
                ": configured " + std::to_string(stream.width) + "x" + std::to_string(stream.height) +
                "@" + std::to_string(stream.fps) + ", file " + std::to_string(width) + "x" +
                std::to_string(height) + "@" + std::to_string(fps));
    }
}
int SourceApi::read(uint8_t *nv12, std::size_t capacity, double *pts, int timeout_ms) const {
    const int rc = read_(input_.get(), nv12, capacity, pts, timeout_ms);
    if (rc < 0)
        throw std::runtime_error(error_());
    return rc;
}
} // namespace cppall
