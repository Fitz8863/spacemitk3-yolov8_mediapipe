#include "camera_bridge.h"
#include "vendor_yolo/opencl_preprocess.h"
#include <gst/app/gstappsink.h>
#include <gst/gst.h>
#include <gst/video/video.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
thread_local std::string camera_error;
thread_local std::string gpu_error;
thread_local std::string status_json;
std::once_flag gst_once;

std::string json_string(const std::string& value) {
    std::string result = "\"";
    for (const unsigned char c : value) {
        if (c == '\\' || c == '"') { result += '\\'; result += c; }
        else if (c < 32) {
            char escaped[7];
            std::snprintf(escaped, sizeof(escaped), "\\u%04x", c);
            result += escaped;
        } else result += c;
    }
    return result + "\"";
}

// The C930e emits DRI=0 (restart disabled). The installed Linlon MJPEG
// path returns error/black frames for this marker; omitting it restores
// valid output in the saved-frame comparison. Removing DRI=0 is exactly
// equivalent JPEG syntax: quantization, Huffman tables and entropy stay intact.
std::vector<uint8_t> omit_zero_dri(const uint8_t* data, size_t size) {
    if (size < 4 || data[0] != 0xff || data[1] != 0xd8) return {};
    size_t offset = 2;
    bool found_scan = false;
    std::vector<std::pair<size_t, size_t>> removed;
    while (offset + 3 < size) {
        if (data[offset] != 0xff) return {};
        size_t marker_offset = offset;
        while (offset < size && data[offset] == 0xff) ++offset;
        if (offset >= size) return {};
        const uint8_t marker = data[offset++];
        if (marker == 0xda) { found_scan = true; break; }
        if (marker == 0xd9) return {};
        if (marker == 0x00 || marker == 0xd8 || marker == 0x01 ||
            (marker >= 0xd0 && marker <= 0xd7) || offset + 1 >= size) return {};
        const size_t length = (static_cast<size_t>(data[offset]) << 8) | data[offset + 1];
        if (length < 2 || length > size - offset) return {};
        if (marker == 0xdd) {
            // Leave real restart intervals and ambiguous mixed DRI headers intact.
            if (length != 4 || data[offset + 2] != 0 || data[offset + 3] != 0) return {};
            removed.emplace_back(marker_offset, offset + length);
        }
        offset += length;
    }
    if (!found_scan || removed.empty()) return {};
    std::vector<uint8_t> result;
    result.reserve(size);
    size_t copied = 0;
    for (const auto& span : removed) {
        result.insert(result.end(), data + copied, data + span.first);
        copied = span.second;
    }
    result.insert(result.end(), data + copied, data + size);
    return result;
}

struct Capture {
    GstElement* pipeline = nullptr;
    GstAppSink* sink = nullptr;
    int width = 0, height = 0, fps = 0;
    std::string backend, description;
    std::vector<uint8_t> first;
    double first_pts = -1;
    uint64_t copied_frames = 0;
    uint64_t rejected_frames = 0, startup_discarded = 0;
    std::atomic<uint64_t> zero_dri_frames{0};
    bool eos = false;
    std::mutex read_mutex;

    ~Capture() { shutdown(); }

    std::string bus_error() {
        GstBus* bus = gst_element_get_bus(pipeline);
        GstMessage* message = gst_bus_pop_filtered(bus,
            static_cast<GstMessageType>(GST_MESSAGE_ERROR | GST_MESSAGE_EOS));
        gst_object_unref(bus);
        if (!message) return {};
        std::string text;
        if (GST_MESSAGE_TYPE(message) == GST_MESSAGE_EOS) {
            eos = true; text = "Camera stream reached EOS";
        } else {
            GError* error = nullptr; gchar* debug = nullptr;
            gst_message_parse_error(message, &error, &debug);
            text = error ? error->message : "Unknown camera pipeline error";
            if (debug) { text += " ("; text += debug; text += ')'; }
            if (error) g_error_free(error);
            g_free(debug);
        }
        gst_message_unref(message);
        return text;
    }

    void shutdown() {
        first.clear();
        if (!pipeline) return;
        // Every sample is copied/unmapped inside pull(), so no consumer retains
        // vendor decoder buffers when the decoder is drained and stopped.
        GstBus* bus = gst_element_get_bus(pipeline);
        if (!eos) {
            gst_element_send_event(pipeline, gst_event_new_eos());
            GstMessage* message = gst_bus_timed_pop_filtered(bus, 2 * GST_SECOND,
                static_cast<GstMessageType>(GST_MESSAGE_EOS | GST_MESSAGE_ERROR));
            if (message) gst_message_unref(message);
        }
        gst_element_set_state(pipeline, GST_STATE_NULL);
        gst_element_get_state(pipeline, nullptr, nullptr, 2 * GST_SECOND);
        gst_object_unref(bus);
        if (sink) gst_object_unref(sink);
        gst_object_unref(pipeline);
        pipeline = nullptr; sink = nullptr;
    }

    int pull(uint8_t* target, double* pts, int timeout_ms) {
        using Clock = std::chrono::steady_clock;
        const auto deadline = Clock::now() + std::chrono::milliseconds(std::max(1,timeout_ms));
        GstSample* sample = nullptr;
        while (true) {
            const auto now = Clock::now();
            if (now >= deadline) return 0;
            const auto remaining = std::chrono::duration_cast<std::chrono::nanoseconds>(deadline-now).count();
            sample = gst_app_sink_try_pull_sample(sink,static_cast<GstClockTime>(remaining));
            if (!sample) {
                const auto error = bus_error();
                if (!error.empty()) throw std::runtime_error(error);
                if (gst_app_sink_is_eos(sink)) throw std::runtime_error("Camera appsink reached EOS");
                return 0;
            }
            GstBuffer* buffer = gst_sample_get_buffer(sample);
            if (buffer && (GST_BUFFER_FLAG_IS_SET(buffer,GST_BUFFER_FLAG_CORRUPTED) ||
                           GST_BUFFER_FLAG_IS_SET(buffer,GST_BUFFER_FLAG_DECODE_ONLY) ||
                           GST_BUFFER_FLAG_IS_SET(buffer,GST_BUFFER_FLAG_GAP))) {
                ++rejected_frames;
                gst_sample_unref(sample);
                continue;
            }
            break;
        }
        GstVideoInfo info{};
        GstCaps* caps = gst_sample_get_caps(sample);
        GstBuffer* buffer = gst_sample_get_buffer(sample);
        GstVideoFrame frame{};
        if (!caps || !buffer || !gst_video_info_from_caps(&info, caps) ||
            GST_VIDEO_INFO_FORMAT(&info) != GST_VIDEO_FORMAT_NV12 ||
            GST_VIDEO_INFO_WIDTH(&info) != width || GST_VIDEO_INFO_HEIGHT(&info) != height ||
            !gst_video_frame_map(&frame, &info, buffer, GST_MAP_READ)) {
            gst_sample_unref(sample);
            throw std::runtime_error("Camera did not negotiate requested NV12 dimensions");
        }
        const auto* y = static_cast<const uint8_t*>(GST_VIDEO_FRAME_PLANE_DATA(&frame, 0));
        const auto* uv = static_cast<const uint8_t*>(GST_VIDEO_FRAME_PLANE_DATA(&frame, 1));
        const int ys = GST_VIDEO_FRAME_PLANE_STRIDE(&frame, 0);
        const int uvs = GST_VIDEO_FRAME_PLANE_STRIDE(&frame, 1);
        if (!y || !uv || ys < width || uvs < width) {
            gst_video_frame_unmap(&frame); gst_sample_unref(sample);
            throw std::runtime_error("Camera NV12 plane layout is invalid");
        }
        for (int row = 0; row < height; ++row)
            std::memcpy(target + static_cast<size_t>(row) * width,
                        y + static_cast<ptrdiff_t>(row) * ys, width);
        uint8_t* target_uv = target + static_cast<size_t>(width) * height;
        for (int row = 0; row < height / 2; ++row)
            std::memcpy(target_uv + static_cast<size_t>(row) * width,
                        uv + static_cast<ptrdiff_t>(row) * uvs, width);
        const GstClockTime stamp = GST_BUFFER_PTS(buffer);
        *pts = GST_CLOCK_TIME_IS_VALID(stamp) ? static_cast<double>(stamp) / GST_MSECOND : -1.0;
        gst_video_frame_unmap(&frame);
        gst_sample_unref(sample);
        return 1;
    }

    static GstPadProbeReturn jpeg_compat(GstPad*, GstPadProbeInfo* info, gpointer user) {
        auto& self = *static_cast<Capture*>(user);
        GstBuffer* input = GST_PAD_PROBE_INFO_BUFFER(info);
        if (!input) return GST_PAD_PROBE_OK;
        GstMapInfo mapped{};
        if (!gst_buffer_map(input, &mapped, GST_MAP_READ)) return GST_PAD_PROBE_OK;
        const auto cleaned = omit_zero_dri(mapped.data, mapped.size);
        gst_buffer_unmap(input, &mapped);
        if (cleaned.empty()) return GST_PAD_PROBE_OK;
        GstBuffer* replacement = gst_buffer_new_allocate(nullptr, cleaned.size(), nullptr);
        if (!replacement) return GST_PAD_PROBE_OK;
        gst_buffer_fill(replacement, 0, cleaned.data(), cleaned.size());
        // Preserve timestamp, duration, offsets, flags and all applicable metadata.
        gst_buffer_copy_into(replacement, input, GST_BUFFER_COPY_METADATA, 0, -1);
        GST_PAD_PROBE_INFO_DATA(info) = replacement;
        gst_buffer_unref(input);
        if (self.zero_dri_frames.fetch_add(1, std::memory_order_relaxed) == 0)
            std::fputs("CAMERA_JPEG_COMPAT omitted zero DRI; entropy unchanged\n", stderr);
        return GST_PAD_PROBE_OK;
    }

    void start(const std::string& device, const std::string& selected) {
        backend = selected;
        gchar* escaped = g_strescape(device.c_str(), nullptr);
        description = "v4l2src device=\"" + std::string(escaped) + "\" io-mode=2 extra-controls=\"c,exposure_dynamic_framerate=0\" ! image/jpeg,width=" +
            std::to_string(width) + ",height=" + std::to_string(height) +
            ",framerate=" + std::to_string(fps) + "/1 ! " +
            (selected == "vpu" ? "spacemitdec name=vpu_decoder code-type=9 doceder-parse=false ! " :
                                  "jpegdec ! videoconvert n-threads=1 ! ") +
            "video/x-raw,format=NV12 ! appsink name=frames max-buffers=1 drop=true "
            "enable-last-sample=false wait-on-eos=false sync=false";
        g_free(escaped);
        GError* error = nullptr;
        pipeline = gst_parse_launch(description.c_str(), &error);
        if (error || !pipeline) {
            std::string why = error ? error->message : "Cannot create camera pipeline";
            if (error) g_error_free(error);
            throw std::runtime_error(why);
        }
        GstElement* element = gst_bin_get_by_name(GST_BIN(pipeline), "frames");
        if (!element || !GST_IS_APP_SINK(element)) {
            if (element) gst_object_unref(element);
            throw std::runtime_error("Camera appsink was not created");
        }
        sink = GST_APP_SINK(element);
        if (selected == "vpu") {
            GstElement* decoder = gst_bin_get_by_name(GST_BIN(pipeline), "vpu_decoder");
            GstPad* input = gst_element_get_static_pad(decoder, "sink");
            gst_pad_add_probe(input, GST_PAD_PROBE_TYPE_BUFFER, jpeg_compat, this, nullptr);
            gst_object_unref(input);
            gst_object_unref(decoder);
        }
        if (gst_element_set_state(pipeline, GST_STATE_PLAYING) == GST_STATE_CHANGE_FAILURE) {
            const auto why = bus_error();
            throw std::runtime_error(why.empty() ? "Camera could not enter PLAYING" : why);
        }
        first.resize(static_cast<size_t>(width) * height * 3 / 2);
        // The installed VPU also emits an unflagged error image while its
        // output ports change size. Drain the initial decoding cycle before
        // publishing the cached first frame; later flagged errors are rejected.
        const int settle_frames = selected == "vpu" ? 8 : 1;
        const auto startup_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(8);
        for (int frame = 0; frame < settle_frames; ++frame) {
            const auto remaining = std::chrono::duration_cast<std::chrono::milliseconds>(
                startup_deadline-std::chrono::steady_clock::now()).count();
            if (remaining <= 0 || pull(first.data(), &first_pts, static_cast<int>(remaining)) != 1)
                throw std::runtime_error("Camera startup produced no frame in 8 seconds");
            if (frame + 1 < settle_frames) ++startup_discarded;
        }
        std::fprintf(stderr, "CAMERA_BACKEND %s %dx%d@%d NV12 single-open\n",
                     backend.c_str(), width, height, fps);
    }
};

struct Gpu {
    OpenClPreprocessor preprocessor;
    int width = 640, height = 640;
    std::mutex run_mutex;
};
}

extern "C" {
const char* cam_error() { return camera_error.c_str(); }
void* cam_open(const char* device, int width, int height, int fps, const char* decoder) {
    try {
        camera_error.clear();
        if (!device || !*device || width <= 0 || height <= 0 ||
            (width & 1) || (height & 1) || fps <= 0 || fps > 240)
            throw std::runtime_error("Invalid camera device, dimensions or frame rate");
        const std::string selected = decoder ? decoder : "vpu";
        if (selected != "vpu" && selected != "cpu" && selected != "auto")
            throw std::runtime_error("camera.decoder must be vpu, cpu or auto");
        std::call_once(gst_once, [] { gst_init(nullptr, nullptr); });
        auto capture = std::make_unique<Capture>();
        capture->width = width; capture->height = height; capture->fps = fps;
        try { capture->start(device, selected == "cpu" ? "cpu" : "vpu"); }
        catch (const std::exception& first_error) {
            if (selected != "auto") throw;
            std::fprintf(stderr, "CAMERA_FALLBACK VPU failed: %s; trying CPU\n", first_error.what());
            capture->shutdown(); capture->eos = false;
            capture->start(device, "cpu");
        }
        return capture.release();
    } catch (const std::exception& error) { camera_error = error.what(); return nullptr; }
}

int cam_read(void* handle, uint8_t* nv12, size_t capacity, double* pts, int timeout_ms) {
    try {
        if (!handle || !nv12 || !pts) throw std::runtime_error("Invalid camera read arguments");
        auto& capture = *static_cast<Capture*>(handle);
        std::lock_guard<std::mutex> lock(capture.read_mutex);
        const size_t bytes = static_cast<size_t>(capture.width) * capture.height * 3 / 2;
        if (capacity < bytes) throw std::runtime_error("Camera destination buffer is too small");
        if (!capture.first.empty()) {
            std::memcpy(nv12, capture.first.data(), bytes);
            *pts = capture.first_pts; capture.first.clear();
        } else if (!capture.pull(nv12, pts, timeout_ms)) return 0;
        ++capture.copied_frames;
        return 1;
    } catch (const std::exception& error) { camera_error = error.what(); return -1; }
}

const char* cam_status(void* handle) {
    if (!handle) { camera_error = "Camera handle is null"; return "{}"; }
    auto& capture = *static_cast<Capture*>(handle);
    std::lock_guard<std::mutex> lock(capture.read_mutex);
    std::ostringstream result;
    result << "{\"backend\":" << json_string(capture.backend)
           << ",\"hardware_decoder\":" << (capture.backend == "vpu" ? "true" : "false")
           << ",\"width\":" << capture.width << ",\"height\":" << capture.height
           << ",\"fps\":" << capture.fps << ",\"copied_frames\":" << capture.copied_frames
           << ",\"rejected_frames\":" << capture.rejected_frames
           << ",\"startup_discarded\":" << capture.startup_discarded
           << ",\"zero_dri_frames\":" << capture.zero_dri_frames.load(std::memory_order_relaxed)
           << ",\"format\":\"NV12\",\"pipeline\":" << json_string(capture.description) << '}';
    status_json = result.str(); return status_json.c_str();
}
void cam_close(void* handle) { delete static_cast<Capture*>(handle); }

const char* gp_error() { return gpu_error.c_str(); }
void* gp_create(int out_width, int out_height) {
    try {
        gpu_error.clear();
        auto gpu = std::make_unique<Gpu>();
        if (out_width <= 0 || out_height <= 0 || (out_width & 1) || (out_height & 1))
            throw std::runtime_error("GPU output dimensions must be positive and even");
        gpu->width = out_width; gpu->height = out_height;
        if (!gpu->preprocessor.init(out_width, out_height))
            throw std::runtime_error("OpenCL GPU preprocessing initialization failed");
        return gpu.release();
    } catch (const std::exception& error) { gpu_error = error.what(); return nullptr; }
}
int gp_run(void* handle, const uint8_t* nv12, int width, int height, float* tensor,
           size_t count, float* scale, int* pad_x, int* pad_y, double* ms) {
    try {
        if (!handle || !nv12 || !tensor || !scale || !pad_x || !pad_y || !ms ||
            width <= 0 || height <= 0 || (width & 1) || (height & 1))
            throw std::runtime_error("Invalid GPU preprocessing arguments");
        auto& gpu = *static_cast<Gpu*>(handle);
        std::lock_guard<std::mutex> lock(gpu.run_mutex);
        if (count != static_cast<size_t>(3) * gpu.width * gpu.height)
            throw std::runtime_error("GPU destination tensor has an invalid element count");
        cv::Mat frame(height * 3 / 2, width, CV_8UC1, const_cast<uint8_t*>(nv12));
        const auto result = gpu.preprocessor.preprocess_into(frame, tensor, count);
        *scale = result.scale; *pad_x = result.pad_x; *pad_y = result.pad_y; *ms = result.ms;
        return 0;
    } catch (const std::exception& error) { gpu_error = error.what(); return -1; }
}
const char* gp_device(void* handle) {
    return handle ? static_cast<Gpu*>(handle)->preprocessor.device_name() : "";
}
void gp_close(void* handle) { delete static_cast<Gpu*>(handle); }
}
