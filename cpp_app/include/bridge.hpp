#pragma once
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
namespace cppall {
struct StreamConfig;
class NativeLibrary {
  public:
    explicit NativeLibrary(const std::filesystem::path &path);
    ~NativeLibrary();
    NativeLibrary(const NativeLibrary &) = delete;
    NativeLibrary &operator=(const NativeLibrary &) = delete;
    template <class F> F get(const char *name) const { return reinterpret_cast<F>(symbol(name)); }

  private:
    void *handle_ = nullptr;
    void *symbol(const char *) const;
};
struct HandApi {
    NativeLibrary library;
    void *(*create)(const char *, int, int, const char *);
    int (*run_copy)(void *, float *, std::size_t, float **, const std::size_t *, std::size_t);
    const char *(*error)();
    const char *(*affinity)(void *);
    void (*destroy)(void *);
    int (*crop)(const uint8_t *, int, int, std::size_t, const float *, int, int, uint8_t *, uint8_t *,
                float *);
    const char *(*crop_error)();
    explicit HandApi(const std::filesystem::path &path);
};
struct YoloApi {
    NativeLibrary library;
    void *(*create)(const char *, int, const char *);
    int (*run)(void *, const float *, std::size_t, float, float, int, int, int, int, float *, std::size_t);
    const char *(*error)();
    const char *(*binding)(void *);
    void (*destroy)(void *);
    explicit YoloApi(const std::filesystem::path &path);
};
class SourceApi {
  public:
    SourceApi(const std::filesystem::path &library, const StreamConfig &stream);
    int read(uint8_t *nv12, std::size_t capacity, double *pts, int timeout_ms) const;
    void *(*gpu_create)(int, int);
    int (*gpu_run)(void *, const uint8_t *, int, int, float *, std::size_t, float *, int *, int *, double *);
    const char *(*gpu_error)();
    const char *(*gpu_device)(void *);
    void (*gpu_close)(void *);
  private:
    NativeLibrary library_;
    using Close = void (*)(void *);
    std::unique_ptr<void, Close> input_;
    int (*read_)(void *, uint8_t *, std::size_t, double *, int);
    const char *(*error_)();
};
} // namespace cppall
