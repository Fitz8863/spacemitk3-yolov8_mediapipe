#pragma once
#include <array>
#include <cstdint>
#include <optional>
#include <string>

namespace cppall {
enum class ProgressStage { source, inference, display };
struct StageStall {
    ProgressStage stage;
    unsigned index;
    int64_t sequence;
};
struct FpsSample {
    double inference_fps = 0.;
    double display_fps = 0.;
};
// Startup and shutdown state shared by the supervisor and its eight exec'ed
// workers. No persistent files or periodic reporting are needed.
class RuntimeControl {
  public:
    RuntimeControl(std::string name, bool owner);
    ~RuntimeControl();
    RuntimeControl(const RuntimeControl &) = delete;
    RuntimeControl &operator=(const RuntimeControl &) = delete;
    void model_ready(unsigned index);
    void source_ready(unsigned index);
    bool models_ready() const;
    bool sources_ready() const;
    void request_stop();
    bool stopped() const;
    void completed(ProgressStage, unsigned index, int64_t sequence);
    int64_t last_completed(ProgressStage, unsigned index) const;
    uint64_t completed_count(ProgressStage, unsigned index) const;
    FpsSample publish_fps(unsigned index, double inference_fps, double display_fps);
    std::optional<FpsSample> current_fps(unsigned index) const;

  private:
    struct Shared;
    std::string name_;
    bool owner_;
    int fd_ = -1;
    Shared *shared_ = nullptr;
};

class ProgressWatchdog {
  public:
    static constexpr double timeout_seconds = 8.;
    explicit ProgressWatchdog(std::array<unsigned, 6> sources) : sources_(sources) {}
    std::optional<StageStall> poll(const RuntimeControl &, double now, bool display_enabled);
  private:
    struct Observed { int64_t sequence = -1; double changed = 0; };
    std::array<unsigned, 6> sources_;
    std::array<Observed, 2> capture_{};
    std::array<Observed, 6> inference_{}, display_{};
    bool started_ = false;
};
} // namespace cppall
