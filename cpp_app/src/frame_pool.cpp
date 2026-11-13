#include "frame_pool.hpp"
#include <atomic>
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <fcntl.h>
#include <linux/futex.h>
#include <new>
#include <pthread.h>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>
namespace cppall {
struct FramePool::Shared {
    pthread_mutex_t mutex;
    std::atomic<uint32_t> generation{0};
    int64_t latest = -1;
    int latest_slot = -1;
    uint32_t magic = 0x43504632;
    int refs[8]{};
    Meta meta[8]{};
};
static_assert(std::atomic<uint32_t>::is_always_lock_free);
static size_t aligned(size_t n) { return (n + 63) & ~size_t(63); }
FramePool::FramePool(std::string name, int w, int h, int pw, int slots, bool owner)
    : name_(std::move(name)), owner_(owner), width_(w), height_(h), slots_(slots) {
    if (w <= 0 || h <= 0 || w % 2 || h % 2 || pw < 2 || slots < 2 || slots > 8)
        throw std::runtime_error("invalid frame pool dimensions/slots");
    pw_ = std::min(pw, w) / 2 * 2;
    ph_ = std::max(2, h * pw_ / w / 2 * 2);
    header_bytes_ = aligned(sizeof(Shared));
    nv_bytes_ = size_t(w) * h * 3 / 2;
    bgr_offset_ = aligned(nv_bytes_);
    preview_offset_ = bgr_offset_ + aligned(size_t(w) * h * 3);
    tensor_offset_ = preview_offset_ + aligned(size_t(pw_) * ph_ * 3);
    slot_bytes_ = tensor_offset_ + aligned(3 * 640 * 640 * sizeof(float));
    size_ = header_bytes_ + slot_bytes_ * slots;
    try {
        fd_ = shm_open(name_.c_str(), O_RDWR | (owner ? O_CREAT | O_EXCL : 0), 0600);
        if (fd_ < 0)
            throw std::runtime_error("shm_open " + name_ + ": " + strerror(errno));
        if (owner && ftruncate(fd_, size_))
            throw std::runtime_error("shared memory allocation failed");
        struct stat st{};
        if (fstat(fd_, &st) || size_t(st.st_size) != size_)
            throw std::runtime_error("shared memory size mismatch");
        auto mapping = mmap(nullptr, size_, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, 0);
        if (mapping == MAP_FAILED)
            throw std::runtime_error("mmap failed");
        shared_ = static_cast<Shared *>(mapping);
        if (owner) {
            new (shared_) Shared();
            pthread_mutexattr_t attr;
            pthread_mutexattr_init(&attr);
            pthread_mutexattr_setpshared(&attr, PTHREAD_PROCESS_SHARED);
            pthread_mutexattr_setrobust(&attr, PTHREAD_MUTEX_ROBUST);
            int rc = pthread_mutex_init(&shared_->mutex, &attr);
            pthread_mutexattr_destroy(&attr);
            if (rc)
                throw std::runtime_error("shared mutex init failed");
        } else if (shared_->magic != 0x43504632)
            throw std::runtime_error("shared memory protocol mismatch");
    } catch (...) {
        if (shared_)
            munmap(shared_, size_);
        if (fd_ >= 0)
            close(fd_);
        if (owner_)
            shm_unlink(name_.c_str());
        throw;
    }
}
FramePool::~FramePool() {
    if (shared_)
        munmap(shared_, size_);
    if (fd_ >= 0)
        close(fd_);
    if (owner_)
        shm_unlink(name_.c_str());
}
void FramePool::lock() const {
    int rc = pthread_mutex_lock(&shared_->mutex);
    if (rc == EOWNERDEAD) {
        pthread_mutex_consistent(&shared_->mutex);
        pthread_mutex_unlock(&shared_->mutex);
        throw std::runtime_error("frame pool owner died inside transaction");
    }
    if (rc)
        throw std::runtime_error("frame pool mutex failed");
}
void FramePool::unlock() const { pthread_mutex_unlock(&shared_->mutex); }
uint8_t *FramePool::data(int slot) const {
    return reinterpret_cast<uint8_t *>(shared_) + header_bytes_ + slot * slot_bytes_;
}
void FramePool::wake_all() {
    shared_->generation.fetch_add(1, std::memory_order_release);
    syscall(SYS_futex, &shared_->generation, FUTEX_WAKE, INT32_MAX, nullptr, nullptr, 0);
}
FramePool::Writer::Writer(Writer &&o) noexcept { *this = std::move(o); }
FramePool::Writer &FramePool::Writer::operator=(Writer &&o) noexcept {
    if (this != &o) {
        abort();
        pool = o.pool;
        slot = o.slot;
        sequence = o.sequence;
        nv12 = o.nv12;
        bgr = o.bgr;
        preview = o.preview;
        tensor = o.tensor;
        o.pool = nullptr;
    }
    return *this;
}
FramePool::Writer::~Writer() { abort(); }
void FramePool::Writer::abort() {
    if (pool) {
        pool->abort(slot);
        pool = nullptr;
    }
}
void FramePool::Writer::commit(const Meta &m) {
    if (!pool || m.sequence != sequence)
        throw std::runtime_error("writer sequence mismatch");
    pool->commit(slot, m);
    pool = nullptr;
}
FramePool::Lease::Lease(Lease &&o) noexcept { *this = std::move(o); }
FramePool::Lease &FramePool::Lease::operator=(Lease &&o) noexcept {
    if (this != &o) {
        release();
        pool = o.pool;
        slot = o.slot;
        meta = o.meta;
        bgr = o.bgr;
        preview = o.preview;
        tensor = o.tensor;
        o.pool = nullptr;
    }
    return *this;
}
FramePool::Lease::~Lease() { release(); }
void FramePool::Lease::release() {
    if (pool) {
        pool->release(slot);
        pool = nullptr;
    }
}
void FramePool::release(int slot) {
    lock();
    if (slot < 0 || slot >= slots_ || shared_->refs[slot] <= 0) {
        unlock();
        throw std::runtime_error("invalid shared read lease");
    }
    --shared_->refs[slot];
    unlock();
}
void FramePool::abort(int slot) {
    lock();
    if (slot >= 0 && slot < slots_ && shared_->refs[slot] == -1)
        shared_->refs[slot] = 0;
    unlock();
}
void FramePool::commit(int slot, const Meta &m) {
    lock();
    if (shared_->refs[slot] != -1 || m.sequence <= shared_->latest) {
        unlock();
        throw std::runtime_error("invalid frame publish order");
    }
    shared_->meta[slot] = m;
    shared_->refs[slot] = 0;
    shared_->latest = m.sequence;
    shared_->latest_slot = slot;
    unlock();
    wake_all();
}
bool FramePool::reserve(int64_t seq, Writer &writer) {
    if (writer.pool)
        throw std::runtime_error("writer already holds a slot");
    lock();
    if (seq <= shared_->latest) {
        unlock();
        throw std::runtime_error("capture sequence did not increase");
    }
    int slot = -1;
    for (int i = 0; i < slots_; ++i)
        if (i != shared_->latest_slot && shared_->refs[i] == 0) {
            slot = i;
            shared_->refs[i] = -1;
            break;
        }
    unlock();
    if (slot < 0)
        return false;
    writer.pool = this;
    writer.slot = slot;
    writer.sequence = seq;
    writer.nv12 = data(slot);
    writer.bgr = data(slot) + bgr_offset_;
    writer.preview = data(slot) + preview_offset_;
    writer.tensor = reinterpret_cast<float *>(data(slot) + tensor_offset_);
    return true;
}
bool FramePool::acquire(int64_t last, Lease &lease, int timeout_ms) {
    if (lease.pool)
        throw std::runtime_error("lease already owns a frame");
    auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    while (true) {
        auto generation = shared_->generation.load(std::memory_order_acquire);
        lock();
        int i = shared_->latest_slot;
        if (i >= 0 && shared_->latest > last) {
            if (shared_->refs[i] < 0) {
                unlock();
                throw std::runtime_error("reader saw a pending write");
            }
            ++shared_->refs[i];
            lease.pool = this;
            lease.slot = i;
            lease.meta = shared_->meta[i];
            lease.bgr = data(i) + bgr_offset_;
            lease.preview = data(i) + preview_offset_;
            lease.tensor = reinterpret_cast<const float *>(data(i) + tensor_offset_);
            unlock();
            return true;
        }
        unlock();
        auto remaining = end - std::chrono::steady_clock::now();
        if (remaining <= decltype(remaining)::zero())
            return false;
        auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(remaining).count();
        timespec timeout{ns / 1000000000, ns % 1000000000};
        syscall(SYS_futex, &shared_->generation, FUTEX_WAIT, generation, &timeout, nullptr, 0);
    }
}
int FramePool::readers() const {
    lock();
    int refs = 0;
    for (int i = 0; i < slots_; ++i)
        refs += std::max(0, shared_->refs[i]);
    unlock();
    return refs;
}
} // namespace cppall
