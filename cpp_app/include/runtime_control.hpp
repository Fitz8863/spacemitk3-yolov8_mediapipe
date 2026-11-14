#pragma once
#include <cstdint>
#include <string>

namespace cppall {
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

  private:
    struct Shared;
    std::string name_;
    bool owner_;
    int fd_ = -1;
    Shared *shared_ = nullptr;
};
} // namespace cppall
