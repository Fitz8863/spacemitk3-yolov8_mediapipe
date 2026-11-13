#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
namespace cppall {
class FramePool {
  public:
    struct Meta {
        int64_t sequence = -1;
        double captured = 0, pts = 0, scale = 1, gpu_ms = 0;
        int pad_x = 0, pad_y = 0;
    };
    struct Writer {
        FramePool *pool = nullptr;
        int slot = -1;
        int64_t sequence = -1;
        uint8_t *nv12 = nullptr;
        uint8_t *bgr = nullptr;
        uint8_t *preview = nullptr;
        float *tensor = nullptr;
        Writer() = default;
        Writer(const Writer &) = delete;
        Writer &operator=(const Writer &) = delete;
        Writer(Writer &&) noexcept;
        Writer &operator=(Writer &&) noexcept;
        ~Writer();
        void abort();
        void commit(const Meta &);
    };
    struct Lease {
        FramePool *pool = nullptr;
        int slot = -1;
        Meta meta{};
        const uint8_t *bgr = nullptr;
        const uint8_t *preview = nullptr;
        const float *tensor = nullptr;
        Lease() = default;
        Lease(const Lease &) = delete;
        Lease &operator=(const Lease &) = delete;
        Lease(Lease &&) noexcept;
        Lease &operator=(Lease &&) noexcept;
        ~Lease();
        void release();
    };
    FramePool(std::string name, int width, int height, int preview_width, int slots, bool owner);
    ~FramePool();
    FramePool(const FramePool &) = delete;
    FramePool &operator=(const FramePool &) = delete;
    int width() const { return width_; }
    int height() const { return height_; }
    int preview_width() const { return pw_; }
    int preview_height() const { return ph_; }
    bool reserve(int64_t, Writer &);
    bool acquire(int64_t last, Lease &, int timeout_ms);
    void wake_all();
    int readers() const;

  private:
    struct Shared;
    std::string name_;
    int fd_ = -1;
    bool owner_ = false;
    int width_ = 0, height_ = 0, pw_ = 0, ph_ = 0, slots_ = 0;
    std::size_t size_ = 0, slot_bytes_ = 0, header_bytes_ = 0, nv_bytes_ = 0, bgr_offset_ = 0,
                preview_offset_ = 0, tensor_offset_ = 0;
    Shared *shared_ = nullptr;
    uint8_t *data(int) const;
    void lock() const;
    void unlock() const;
    void release(int);
    void abort(int);
    void commit(int, const Meta &);
};
} // namespace cppall
