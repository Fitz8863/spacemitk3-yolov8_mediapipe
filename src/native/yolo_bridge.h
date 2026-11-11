#pragma once
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

// Each handle belongs to one worker. Do not call run/close concurrently.
// All sessions in a process share the EP selection; use separate processes
// for YOLOv8n (8) and YOLOv8s (9;10).
void* yolo_create(const char* model, int threads, const char* affinity);

// Input is contiguous float32 CHW [1,3,640,640], owned by the caller until
// this synchronous call returns. scale/pad describe the original letterbox.
// boxes contains capacity rows of [x1,y1,x2,y2,confidence,class_id] float32.
// Returns copied row count, or -1 with yolo_error(). capacity=300 preserves
// the original detector's maximum. An undersized output is never truncated.
int yolo_run(void* handle, const float* tensor, size_t count, float conf,
             float scale, int pad_x, int pad_y, int width, int height,
             float* boxes, size_t capacity);

// Thread-local error and binding strings remain valid until the next bridge
// call on the same thread. Binding describes selection; independently verify
// actual active EP worker CPUs after warmup before accepting a benchmark.
const char* yolo_error(void);
const char* yolo_binding(void* handle);
void yolo_close(void* handle);

#ifdef __cplusplus
}
#endif
