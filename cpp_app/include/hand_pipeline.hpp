#pragma once
#include "bridge.hpp"
#include "config.hpp"
#include <opencv2/core.hpp>
#include <array>
#include <functional>
#include <future>
#include <memory>
#include <vector>
namespace cppall {
struct Roi {
    double cx = 0, cy = 0, side = 0, angle = 0;
    bool operator==(const Roi &) const = default;
};
struct HandResult {
    std::array<cv::Point3f, 21> points{}, world{};
    float presence = 0, handedness = 0, handedness_score = 0;
    std::string label;
    Roi roi;
};
struct HandStats {
    double preprocess_ms = 0, postprocess_ms = 0, palm_ms = 0, landmark_ms = 0, pipeline_ms = 0;
    double landmark_prepare_ms = 0, landmark_prepare_cpu_ms = 0, landmark_prepare_wait_ms = 0;
    double ep_caller_cpu_ms = 0, ep_queue_wait_ms = 0, ep_result_wait_ms = 0, ep_handoff_ms = 0,
           cpu_ep_overlap_ms = 0;
    int palm_runs = 0, landmark_runs = 0;
    Json json() const;
};
class SerialExecutor {
  public:
    SerialExecutor();
    ~SerialExecutor();
    std::future<void> submit(std::function<void()>);

  private:
    struct State;
    std::unique_ptr<State> state_;
};
class HandPipeline {
  public:
    HandPipeline(const std::filesystem::path &root, const WorkerConfig &);
    ~HandPipeline();
    std::vector<HandResult> process(const cv::Mat &, HandStats &, bool collect_timing = true);
    Json binding() const;
    void warmup();
    // Diagnostic observer runs synchronously before each EP call; normal runs leave it empty.
    std::function<void(const std::string &, const std::vector<float> &)> observe_tensor;
    std::function<void(const std::string &, const std::vector<float> &)> observe_output;

  private:
    struct Crop {
        int size;
        std::vector<uint8_t> crop, rgb;
        std::vector<float> tensor;
        explicit Crop(int);
    };
    HandApi api_;
    WorkerConfig config_;
    void *palm_ = nullptr;
    void *landmark_ = nullptr;
    void *batch_ = nullptr;
    Crop palm_crop_{192}, left_crop_{224}, right_crop_{224};
    std::vector<float> batch_tensor_;
    SerialExecutor crop_executor_;
    std::vector<Roi> rois_;
    int frame_index_ = 0, last_detection_ = 0;
    std::vector<std::array<float, 2>> anchors_;
    std::vector<float> palm_raw_, palm_scores_;
    std::array<std::vector<float>, 4> single_out_, batch_out_;
    void crop(const cv::Mat &, const Roi &, Crop &, int border);
    void run(void *, std::vector<float> &, std::vector<float *> &, const std::vector<size_t> &);
    std::vector<Roi> decode_palms(const cv::Mat &) const;
    bool decode_landmark(const Roi &, const std::array<std::vector<float>, 4> &, size_t, HandResult &) const;
    static Roi next_roi(const std::array<cv::Point3f, 21> &);
};
void draw_hands(cv::Mat &, const std::vector<HandResult> &, double scale);
Json hand_json(const HandResult &);
} // namespace cppall
