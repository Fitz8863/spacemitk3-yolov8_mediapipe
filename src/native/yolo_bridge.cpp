#include "yolo_bridge.h"
#include "vendor_yolo/yolov8_detector.h"
#include "vendor_yolo/ep_affinity_adapter.h"

#include <cmath>
#include <exception>
#include <memory>
#include <stdexcept>
#include <string>

namespace {
constexpr size_t tensor_elements = 3 * 640 * 640;
constexpr int max_detections = 300;
thread_local std::string last_error;
thread_local std::string binding_text;

struct Model {
    Yolov8Detector detector;
};

void error(const char* message) { last_error = message; }
}

extern "C" {
const char* yolo_error(void) { return last_error.c_str(); }

void* yolo_create(const char* model, int threads, const char* affinity) {
    last_error.clear();
    try {
        if (!model || !*model || !affinity || !*affinity)
            throw std::invalid_argument("YOLO requires model path and explicit EP affinity");
        if (threads < 1 || threads > 8)
            throw std::invalid_argument("YOLO EP threads must be in 1..8");
        auto handle = std::make_unique<Model>();
        if (!handle->detector.init(model, threads, affinity))
            throw std::runtime_error("YOLO initialization failed; see worker log for ORT/EP details");
        return handle.release();
    } catch (const std::exception& exception) {
        error(exception.what());
    } catch (...) {
        error("Unexpected native YOLO initialization failure");
    }
    return nullptr;
}

int yolo_run(void* handle, const float* tensor, size_t count, float conf,
             float scale, int pad_x, int pad_y, int width, int height,
             float* boxes, size_t capacity) {
    last_error.clear();
    try {
        if (!handle || !tensor || count != tensor_elements)
            throw std::invalid_argument("YOLO input must be a live handle and 3*640*640 float32 elements");
        if (!boxes || capacity == 0)
            throw std::invalid_argument("YOLO output buffer is empty; provide capacity=300 rows");
        if (!std::isfinite(conf) || conf < 0 || conf > 1 ||
            !std::isfinite(scale) || scale <= 0 || width <= 0 || height <= 0 ||
            pad_x < 0 || pad_y < 0)
            throw std::invalid_argument("Invalid YOLO confidence, letterbox geometry or image dimensions");
        auto& detector = static_cast<Model*>(handle)->detector;
        const auto detections = detector.infer(tensor, count, conf, scale, pad_x, pad_y,
                                                width, height, 0.45f, max_detections);
        if (detections.size() > capacity)
            throw std::runtime_error("YOLO output capacity is too small; no detections were copied");
        for (size_t index = 0; index < detections.size(); ++index) {
            const auto& detection = detections[index];
            float* row = boxes + index * 6;
            row[0] = detection.x1;
            row[1] = detection.y1;
            row[2] = detection.x2;
            row[3] = detection.y2;
            row[4] = detection.confidence;
            row[5] = static_cast<float>(detection.class_id);
        }
        return static_cast<int>(detections.size());
    } catch (const std::exception& exception) {
        error(exception.what());
    } catch (...) {
        error("Unexpected native YOLO inference failure");
    }
    return -1;
}

const char* yolo_binding(void* handle) {
    last_error.clear();
    try {
        if (!handle) throw std::invalid_argument("YOLO handle is null");
        binding_text = ep_binding_json();
        return binding_text.c_str();
    } catch (const std::exception& exception) {
        error(exception.what());
    } catch (...) {
        error("Unexpected native YOLO binding query failure");
    }
    return nullptr;
}

void yolo_close(void* handle) {
    last_error.clear();
    try {
        delete static_cast<Model*>(handle);
    } catch (...) {
        error("Unexpected native YOLO close failure");
    }
}
}
