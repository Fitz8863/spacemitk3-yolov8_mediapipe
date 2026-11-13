#pragma once
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
namespace cppall {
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
struct CameraApi {
    NativeLibrary library;
    void *(*open)(const char *, int, int, int, const char *);
    int (*read)(void *, uint8_t *, std::size_t, double *, int);
    const char *(*error)();
    const char *(*status)(void *);
    void (*close)(void *);
    void *(*gpu_create)(int, int);
    int (*gpu_run)(void *, const uint8_t *, int, int, float *, std::size_t, float *, int *, int *, double *);
    const char *(*gpu_error)();
    const char *(*gpu_device)(void *);
    void (*gpu_close)(void *);
    explicit CameraApi(const std::filesystem::path &path);
};
} // namespace cppall
