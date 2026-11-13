#pragma once
#include "common.hpp"
#include <map>
#include <vector>
namespace cppall {
inline const std::vector<std::string> worker_names = {"yolov8n",   "yolov8s",   "mediapi",
                                                      "yolov8n_2", "yolov8s_2", "mediapi_2"};
inline const std::map<std::string, std::vector<int>> worker_cores = {
    {"yolov8n", {8}},    {"yolov8s", {9, 10}},    {"mediapi", {11}},
    {"yolov8n_2", {12}}, {"yolov8s_2", {13, 14}}, {"mediapi_2", {15}}};
struct StreamConfig {
    std::string name, type, source, decoder;
    int width = 0, height = 0, fps = 0;
};
struct WorkerConfig {
    std::string name, model, models, affinity;
    int threads = 1, max_hands = 2, recheck_interval = 3;
    double conf = .25, detection_confidence = .5, presence_confidence = .5, nms_iou = .3,
           association_iou = .5;
    bool tracking = true, landmark_batch = true, landmark_overlap = true, cpu_optimization = true;
    std::vector<std::string> classes;
    bool hand() const { return name.starts_with("mediapi"); }
};
struct AppConfig {
    std::filesystem::path root, config_path;
    Json used;
    bool display = true, hugepages = true;
    int preview_width = 640, shared_slots = 3;
    double prepare_fps = 21, target_fps = 20, warmup_s = 10, sample_s = 60;
    std::filesystem::path output_dir;
    std::map<std::string, std::pair<int, int>> positions;
    std::vector<StreamConfig> streams;
    std::map<std::string, WorkerConfig> workers;
    std::map<std::string, std::string> routes;
};
AppConfig load_config(const std::filesystem::path &path);
std::filesystem::path resolve_asset(const AppConfig &, const std::string &);
} // namespace cppall
