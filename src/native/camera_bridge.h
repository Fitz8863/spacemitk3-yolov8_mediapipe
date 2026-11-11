#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif
// decoder: vpu=strict hardware, cpu=explicit software, auto=logged startup fallback.
void* cam_open(const char* device, int width, int height, int fps, const char* decoder);
// 1=frame copied, 0=timeout, -1=error. Output has tightly packed NV12 planes.
int cam_read(void* handle, uint8_t* nv12, size_t capacity, double* source_pts_ms, int timeout_ms);
const char* cam_error(void);
const char* cam_status(void* handle);
// Stop/join the reading thread before closing its handle.
void cam_close(void* handle);

void* gp_create(int out_width, int out_height);
int gp_run(void* handle, const uint8_t* nv12, int width, int height,
           float* tensor, size_t float_count, float* scale, int* pad_x, int* pad_y, double* ms);
const char* gp_device(void* handle);
const char* gp_error(void);
void gp_close(void* handle);
#ifdef __cplusplus
}
#endif
