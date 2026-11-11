#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif
// MP4 containing one H.264 video track. Playback is clock paced, latest only.
// decoder: vpu=strict hardware, cpu=explicit software, auto=logged startup fallback.
// loop: 0 returns EOS after one playback; 1 repeats without rescanning metadata.
void* file_open(const char* path, int loop, const char* decoder);
// 1=packed NV12 frame copied, 0=timeout, 2=EOS (loop disabled), -1=error.
// source_pts_ms is monotonic across repeats; Python frame sequence IDs must also
// increase across repeats. Stop/join the reading thread before file_close().
int file_read(void* handle, uint8_t* nv12, size_t capacity,
              double* source_pts_ms, int timeout_ms);
// JSON metadata includes width,height,fps,fps_n,fps_d,backend,frames_per_loop,
// duration_ms,loop_index,copied_frames,decoded_frames,pts_repaired,pipeline.
const char* file_status(void* handle);
const char* file_error(void);
void file_close(void* handle);
#ifdef __cplusplus
}
#endif
