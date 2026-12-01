#include "runtime_control.hpp"
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <new>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace cppall {
struct RuntimeControl::Shared {
    static constexpr uint32_t signature = 0x43504334;
    uint32_t magic = signature;
    std::atomic<uint32_t> models{0}, sources{0}, stop{0};
    // Single writer per stage; keep independent workers off the same cache line.
    struct alignas(64) Slot {
        std::atomic<int64_t> sequence{-1};
        std::atomic<uint64_t> count{0};
    };
    std::array<Slot, 2> capture;
    std::array<Slot, 6> infer, display;
    struct alignas(64) FpsSlot {
        std::atomic<uint64_t> rates{0};
        std::atomic<uint32_t> ready{0};
    };
    std::array<FpsSlot, 6> fps;
    Slot &slot(ProgressStage stage, unsigned i) {
        switch (stage) {
        case ProgressStage::source: return capture.at(i);
        case ProgressStage::inference: return infer.at(i);
        case ProgressStage::display: return display.at(i);
        }
        throw std::logic_error("invalid progress stage");
    }
};
static_assert(std::atomic<uint32_t>::is_always_lock_free);
static_assert(std::atomic<int64_t>::is_always_lock_free);
static_assert(std::atomic<uint64_t>::is_always_lock_free);
RuntimeControl::RuntimeControl(std::string name, bool owner) : name_(std::move(name)), owner_(owner) {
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
void RuntimeControl::completed(ProgressStage stage, unsigned i, int64_t sequence) {
    auto &slot = shared_->slot(stage, i);
    slot.sequence.store(sequence, std::memory_order_relaxed);
    if (stage != ProgressStage::source)
        slot.count.fetch_add(1, std::memory_order_relaxed);
}
int64_t RuntimeControl::last_completed(ProgressStage stage, unsigned i) const {
    return shared_->slot(stage, i).sequence.load(std::memory_order_relaxed);
}
uint64_t RuntimeControl::completed_count(ProgressStage stage, unsigned i) const {
    return shared_->slot(stage, i).count.load(std::memory_order_relaxed);
}
FpsSample RuntimeControl::publish_fps(unsigned i, double inference_fps, double display_fps) {
    auto encode = [](double fps) {
        constexpr double scale = 1000.;
        if (!std::isfinite(fps) || fps < 0. || fps > double(std::numeric_limits<uint32_t>::max()) / scale)
            throw std::runtime_error("invalid FPS sample");
        return static_cast<uint32_t>(std::llround(fps * scale));
    };
    const uint32_t inference = encode(inference_fps), display = encode(display_fps);
    const uint64_t packed = (uint64_t(inference) << 32) | display;
    auto &slot = shared_->fps.at(i);
    slot.rates.store(packed, std::memory_order_relaxed);
    slot.ready.store(1, std::memory_order_release);
    return {double(inference) / 1000., double(display) / 1000.};
}
std::optional<FpsSample> RuntimeControl::current_fps(unsigned i) const {
    const auto &slot = shared_->fps.at(i);
    if (!slot.ready.load(std::memory_order_acquire))
        return {};
    const uint64_t packed = slot.rates.load(std::memory_order_relaxed);
    return FpsSample{double(packed >> 32) / 1000., double(uint32_t(packed)) / 1000.};
}
std::optional<StageStall> ProgressWatchdog::poll(const RuntimeControl &control, double now, bool enabled) {
    if (control.stopped() || !control.sources_ready() || !control.models_ready()) return {};
    auto sample = [&](auto &slots, ProgressStage stage) {
        for (unsigned i=0; i<slots.size(); ++i) {
            auto seq = control.last_completed(stage, i);
            if (!started_ || seq != slots[i].sequence) slots[i] = {seq, now};
        }
    };
    sample(capture_, ProgressStage::source);
    sample(inference_, ProgressStage::inference);
    if (enabled) sample(display_, ProgressStage::display);
    started_ = true;
    auto stale = [&](const Observed &s) { return now - s.changed >= timeout_seconds; };
    for (unsigned i=0; i<capture_.size(); ++i)
        if (stale(capture_[i])) return StageStall{ProgressStage::source, i, capture_[i].sequence};
    // A consumer with no newer upstream frame is waiting, not stuck.
    for (unsigned i=0; i<inference_.size(); ++i)
        if (stale(inference_[i]) && capture_.at(sources_[i]).sequence > inference_[i].sequence)
            return StageStall{ProgressStage::inference, i, inference_[i].sequence};
    if (enabled)
        for (unsigned i=0; i<display_.size(); ++i)
            if (stale(display_[i]) && inference_[i].sequence > display_[i].sequence)
                return StageStall{ProgressStage::display, i, display_[i].sequence};
    return {};
}
} // namespace cppall
