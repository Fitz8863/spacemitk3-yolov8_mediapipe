#include "runtime_control.hpp"
#include <atomic>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <new>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace cppall {
struct RuntimeControl::Shared {
    static constexpr uint32_t signature = 0x43504331;
    uint32_t magic = signature;
    std::atomic<uint32_t> models{0}, sources{0}, stop{0};
};
static_assert(std::atomic<uint32_t>::is_always_lock_free);
RuntimeControl::RuntimeControl(std::string name, bool owner) : name_(std::move(name)), owner_(owner) {
    static_assert(sizeof(Shared) == 4 * sizeof(uint32_t));
    try {
        fd_ = shm_open(name_.c_str(), O_RDWR | O_CLOEXEC | (owner ? O_CREAT | O_EXCL : 0), 0600);
        if (fd_ < 0)
            throw std::runtime_error("control shm_open: " + std::string(strerror(errno)));
        if (owner && ftruncate(fd_, sizeof(Shared)))
            throw std::runtime_error("control allocation failed");
        struct stat st{};
        if (fstat(fd_, &st) || st.st_size != sizeof(Shared))
            throw std::runtime_error("control size mismatch");
        void *mapping = mmap(nullptr, sizeof(Shared), PROT_READ | PROT_WRITE, MAP_SHARED, fd_, 0);
        if (mapping == MAP_FAILED)
            throw std::runtime_error("control mmap failed");
        shared_ = static_cast<Shared *>(mapping);
        if (owner)
            new (shared_) Shared();
        else if (shared_->magic != Shared::signature)
            throw std::runtime_error("control protocol mismatch");
    } catch (...) {
        if (shared_)
            munmap(shared_, sizeof(Shared));
        if (fd_ >= 0) {
            close(fd_);
            if (owner_)
                shm_unlink(name_.c_str());
        }
        throw;
    }
}
RuntimeControl::~RuntimeControl() {
    munmap(shared_, sizeof(Shared));
    close(fd_);
    if (owner_)
        shm_unlink(name_.c_str());
}
void RuntimeControl::model_ready(unsigned index) {
    if (index >= 6)
        throw std::runtime_error("invalid model index");
    shared_->models.fetch_or(uint32_t(1) << index, std::memory_order_release);
}
void RuntimeControl::source_ready(unsigned index) {
    if (index >= 2)
        throw std::runtime_error("invalid source index");
    shared_->sources.fetch_or(uint32_t(1) << index, std::memory_order_release);
}
bool RuntimeControl::models_ready() const {
    return shared_->models.load(std::memory_order_acquire) == 0x3f;
}
bool RuntimeControl::sources_ready() const {
    return shared_->sources.load(std::memory_order_acquire) == 3;
}
void RuntimeControl::request_stop() { shared_->stop.store(1, std::memory_order_release); }
bool RuntimeControl::stopped() const { return shared_->stop.load(std::memory_order_acquire) != 0; }
} // namespace cppall
