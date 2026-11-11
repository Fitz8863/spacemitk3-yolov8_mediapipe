#include "file_bridge.h"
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
#include <thread>
#include <vector>

namespace {
thread_local std::string file_last_error;
thread_local std::string file_status_json;
std::once_flag file_gst_once;
using SteadyClock = std::chrono::steady_clock;

std::string json_quote(const std::string& text) {
    std::string out = "\"";
    for (const unsigned char c : text) {
        if (c == '\\' || c == '"') { out += '\\'; out += c; }
        else if (c < 32) {
            char escaped[7];
            std::snprintf(escaped, sizeof(escaped), "\\u%04x", c);
            out += escaped;
        } else out += c;
    }
    return out + '"';
}

std::string escaped_path(const std::string& path) {
    gchar* escaped = g_strescape(path.c_str(), nullptr);
    if (!escaped) throw std::runtime_error("Cannot escape video file path");
    std::string result = std::string("\"") + escaped + "\"";
    g_free(escaped);
    return result;
}

std::string pipeline_error(GstElement* pipeline) {
    if (!pipeline) return {};
    GstBus* bus = gst_element_get_bus(pipeline);
    GstMessage* message = gst_bus_pop_filtered(bus, GST_MESSAGE_ERROR);
    gst_object_unref(bus);
    if (!message) return {};
    GError* error = nullptr;
    gchar* debug = nullptr;
    gst_message_parse_error(message, &error, &debug);
    std::string why = error ? error->message : "Unknown MP4 pipeline error";
    if (debug) { why += " ("; why += debug; why += ')'; }
    if (error) g_error_free(error);
    g_free(debug);
    gst_message_unref(message);
    return why;
}

// h264parse is forced to Annex B / access-unit alignment. SPS/PPS-only
// buffers carry no displayed image and must never enter the PTS ordinal map.
bool has_vcl(const uint8_t* data, size_t size) {
    for (size_t i = 0; i + 3 < size; ++i) {
        if (data[i] != 0 || data[i + 1] != 0) continue;
        size_t nal = 0;
        if (data[i + 2] == 1) nal = i + 3;
        else if (i + 4 < size && data[i + 2] == 0 && data[i + 3] == 1)
            nal = i + 4;
        if (!nal || nal >= size) continue;
        const unsigned kind = data[nal] & 0x1f;
        if (kind >= 1 && kind <= 5) return true;
        i = nal;
    }
    return false;
}

struct Pipeline {
    GstElement* pipeline = nullptr;
    GstAppSink* sink = nullptr;
    ~Pipeline() { stop(); }
    void stop() {
        if (!pipeline) return;
        gst_element_set_state(pipeline, GST_STATE_NULL);
        gst_element_get_state(pipeline, nullptr, nullptr, 2 * GST_SECOND);
        if (sink) gst_object_unref(sink);
        gst_object_unref(pipeline);
        pipeline = nullptr;
        sink = nullptr;
    }
    void create(const std::string& description) {
        stop();
        GError* error = nullptr;
        pipeline = gst_parse_launch(description.c_str(), &error);
        if (error || !pipeline) {
            std::string why = error ? error->message : "Cannot create MP4 pipeline";
            if (error) g_error_free(error);
            throw std::runtime_error(why);
        }
        GstElement* element = gst_bin_get_by_name(GST_BIN(pipeline), "frames");
        if (!element || !GST_IS_APP_SINK(element)) {
            if (element) gst_object_unref(element);
            throw std::runtime_error("MP4 appsink was not created");
        }
        sink = GST_APP_SINK(element);
    }
    void play() {
        if (gst_element_set_state(pipeline, GST_STATE_PLAYING) == GST_STATE_CHANGE_FAILURE) {
            const auto why = pipeline_error(pipeline);
            throw std::runtime_error(why.empty() ? "MP4 pipeline cannot enter PLAYING" : why);
        }
    }
};

struct Timeline {
    int width = 0, height = 0, fps_n = 0, fps_d = 1;
    std::vector<GstClockTime> pts;
    std::vector<GstClockTime> durations;
    GstClockTime span = 0;
    uint64_t headers = 0;

    void scan(const std::string& path) {
        // This pass never instantiates a decoder. Sorting presentation PTS from
        // demux/parser access units reconstructs the display-order timestamps
        // lost by the installed spacemitdec H.264 implementation (B-frames).
        Pipeline parser;
        parser.create("filesrc location=" + escaped_path(path) +
            " ! qtdemux ! h264parse ! "
            "video/x-h264,stream-format=byte-stream,alignment=au ! "
            "appsink name=frames max-buffers=16 drop=false sync=false "
            "enable-last-sample=false wait-on-eos=false");
        parser.play();
        const auto deadline = SteadyClock::now() + std::chrono::seconds(60);
        while (true) {
            GstSample* sample = gst_app_sink_try_pull_sample(parser.sink, 2 * GST_SECOND);
            if (!sample) {
                const auto why = pipeline_error(parser.pipeline);
                if (!why.empty())
                    throw std::runtime_error("MP4 must contain H.264 video: " + why);
                if (gst_app_sink_is_eos(parser.sink)) break;
                throw std::runtime_error("H.264 MP4 parser produced no access unit in 2 seconds");
            }
            GstCaps* caps = gst_sample_get_caps(sample);
            GstBuffer* buffer = gst_sample_get_buffer(sample);
            if (caps && gst_caps_get_size(caps) > 0) {
                const GstStructure* structure = gst_caps_get_structure(caps, 0);
                gst_structure_get_int(structure, "width", &width);
                gst_structure_get_int(structure, "height", &height);
                gst_structure_get_fraction(structure, "framerate", &fps_n, &fps_d);
            }
            GstMapInfo mapped{};
            if (!buffer || !gst_buffer_map(buffer, &mapped, GST_MAP_READ)) {
                gst_sample_unref(sample);
                throw std::runtime_error("Cannot map H.264 access unit");
            }
            const bool picture = has_vcl(mapped.data, mapped.size);
            gst_buffer_unmap(buffer, &mapped);
            const auto stamp = GST_BUFFER_PTS(buffer);
            gst_sample_unref(sample);
            if (picture) {
                if (!GST_CLOCK_TIME_IS_VALID(stamp))
                    throw std::runtime_error("MP4 picture has no presentation timestamp");
                pts.push_back(stamp);
            } else ++headers;
            if (pts.size() > 1000000 || SteadyClock::now() > deadline)
                throw std::runtime_error("MP4 timestamp index exceeds 1 million frames or 60 seconds");
        }
        if (width <= 0 || height <= 0 || (width & 1) || (height & 1) || pts.empty())
            throw std::runtime_error("MP4 needs an even-sized H.264 video track with valid timestamps");
        std::sort(pts.begin(), pts.end());
        if (std::adjacent_find(pts.begin(), pts.end()) != pts.end())
            throw std::runtime_error("MP4 has duplicate picture PTS; display-order repair is ambiguous");
        std::vector<GstClockTime> intervals;
        for (size_t i = 1; i < pts.size(); ++i) intervals.push_back(pts[i] - pts[i - 1]);
        GstClockTime period = 0;
        if (!intervals.empty()) {
            auto mid = intervals.begin() + intervals.size() / 2;
            std::nth_element(intervals.begin(), mid, intervals.end());
            period = *mid;
        } else if (fps_n > 0 && fps_d > 0) {
            period = gst_util_uint64_scale_int(GST_SECOND, fps_d, fps_n);
        }
        if (!period || period > 10 * GST_SECOND)
            throw std::runtime_error("MP4 has no usable frame interval");
        if (fps_n <= 0 || fps_d <= 0) {
            // Only the status nominal FPS uses this fallback. Every frame is
            // still clock paced by its original presentation timestamp.
            fps_n = static_cast<int>(gst_util_uint64_scale_round(GST_SECOND, 1000, period));
            fps_d = 1000;
        }
        durations.reserve(pts.size());
        for (size_t i = 0; i < pts.size(); ++i)
            durations.push_back(i + 1 < pts.size() ? pts[i + 1] - pts[i] : period);
        span = pts.back() - pts.front() + durations.back();
    }
};

struct FileCapture {
    ~FileCapture() { stream.stop(); }
    Timeline timeline;
    Pipeline stream;
    std::string path, backend, description;
    bool loop = false;
    std::mutex read_mutex, metadata_mutex;
    std::vector<uint8_t> first;
    double first_pts = -1;
    std::atomic<uint64_t> output_ordinal{0}, decoded_frames{0}, copied_frames{0}, loop_index{0};
    std::atomic<bool> timestamp_fault{false};
    std::atomic<double> last_source_pts_ms{-1};
    SteadyClock::time_point epoch;
    bool epoch_set = false, reached_eos = false;
    std::string startup_fallback;

    static GstPadProbeReturn repair_pts(GstPad*, GstPadProbeInfo* info, gpointer user) {
        auto& self = *static_cast<FileCapture*>(user);
        GstBuffer* buffer = GST_PAD_PROBE_INFO_BUFFER(info);
        if (!buffer) return GST_PAD_PROBE_OK;
        const auto index = self.output_ordinal.fetch_add(1, std::memory_order_relaxed);
        if (index >= self.timeline.pts.size()) {
            self.timestamp_fault.store(true, std::memory_order_relaxed);
            return GST_PAD_PROBE_DROP;
        }
        GstBuffer* writable = gst_buffer_make_writable(buffer);
        if (!writable) {
            self.timestamp_fault.store(true, std::memory_order_relaxed);
            return GST_PAD_PROBE_DROP;
        }
        GST_PAD_PROBE_INFO_DATA(info) = writable;
        GST_BUFFER_PTS(writable) = self.timeline.pts[index];
        GST_BUFFER_DTS(writable) = GST_CLOCK_TIME_NONE;
        GST_BUFFER_DURATION(writable) = self.timeline.durations[index];
        self.decoded_frames.fetch_add(1, std::memory_order_relaxed);
        return GST_PAD_PROBE_OK;
    }

    void start(const std::string& selected) {
        const std::string chosen = selected;
        {
            std::lock_guard<std::mutex> lock(metadata_mutex);
            backend = chosen;
        }
        output_ordinal.store(0, std::memory_order_relaxed);
        timestamp_fault.store(false, std::memory_order_relaxed);
        reached_eos = false;
        const std::string decoder = chosen == "cpu" ?
            "avdec_h264 name=file_decoder max-threads=2 ! videoconvert n-threads=2" :
            "spacemitdec name=file_decoder";
        const std::string launch = "filesrc location=" + escaped_path(path) +
            " ! qtdemux ! h264parse ! "
            "video/x-h264,stream-format=byte-stream,alignment=au ! " + decoder +
            " ! video/x-raw,format=NV12 ! appsink name=frames "
            "max-buffers=1 drop=true sync=true qos=false "
            "enable-last-sample=false wait-on-eos=false";
        {
            std::lock_guard<std::mutex> lock(metadata_mutex);
            description = launch;
        }
        stream.create(launch);
        GstElement* element = gst_bin_get_by_name(GST_BIN(stream.pipeline), "file_decoder");
        GstPad* pad = element ? gst_element_get_static_pad(element, "src") : nullptr;
        if (!pad) {
            if (element) gst_object_unref(element);
            throw std::runtime_error("H.264 decoder source pad is missing");
        }
        gst_pad_add_probe(pad, GST_PAD_PROBE_TYPE_BUFFER, repair_pts, this, nullptr);
        gst_object_unref(pad);
        gst_object_unref(element);
        stream.play();
        if (!epoch_set) { epoch = SteadyClock::now(); epoch_set = true; }
    }

    // 1=frame, 0=timeout, 2=EOS. No external output sequence is incremented here:
    // the prefetch used to verify startup must not count twice in metrics.
    int pull(uint8_t* target, double* source_pts, int timeout_ms) {
        GstSample* sample = gst_app_sink_try_pull_sample(stream.sink,
            static_cast<GstClockTime>(std::max(0, timeout_ms)) * GST_MSECOND);
        if (timestamp_fault.load(std::memory_order_relaxed)) {
            if (sample) gst_sample_unref(sample);
            throw std::runtime_error("Decoded MP4 frame count exceeds the parser PTS index");
        }
        if (!sample) {
            const auto why = pipeline_error(stream.pipeline);
            if (!why.empty()) throw std::runtime_error(why);
            if (gst_app_sink_is_eos(stream.sink)) {
                const auto produced = output_ordinal.load(std::memory_order_relaxed);
                if (produced != timeline.pts.size())
                    throw std::runtime_error("Decoded MP4 ended before all indexed pictures: " +
                        std::to_string(produced) + "/" + std::to_string(timeline.pts.size()));
                reached_eos = true;
                return 2;
            }
            return 0;
        }
        GstVideoInfo info{};
        GstVideoFrame frame{};
        GstCaps* caps = gst_sample_get_caps(sample);
        GstBuffer* buffer = gst_sample_get_buffer(sample);
        if (!caps || !buffer || !gst_video_info_from_caps(&info, caps) ||
            GST_VIDEO_INFO_FORMAT(&info) != GST_VIDEO_FORMAT_NV12 ||
            GST_VIDEO_INFO_WIDTH(&info) != timeline.width ||
            GST_VIDEO_INFO_HEIGHT(&info) != timeline.height ||
            !gst_video_frame_map(&frame, &info, buffer, GST_MAP_READ)) {
            gst_sample_unref(sample);
            throw std::runtime_error("MP4 decoder did not negotiate indexed NV12 dimensions");
        }
        const auto* y = static_cast<const uint8_t*>(GST_VIDEO_FRAME_PLANE_DATA(&frame, 0));
        const auto* uv = static_cast<const uint8_t*>(GST_VIDEO_FRAME_PLANE_DATA(&frame, 1));
        const int ys = GST_VIDEO_FRAME_PLANE_STRIDE(&frame, 0);
        const int uvs = GST_VIDEO_FRAME_PLANE_STRIDE(&frame, 1);
        if (!y || !uv || ys < timeline.width || uvs < timeline.width) {
            gst_video_frame_unmap(&frame);
            gst_sample_unref(sample);
            throw std::runtime_error("MP4 NV12 plane layout is invalid");
        }
        for (int row = 0; row < timeline.height; ++row)
            std::memcpy(target + static_cast<size_t>(row) * timeline.width,
                        y + static_cast<ptrdiff_t>(row) * ys, timeline.width);
        auto* target_uv = target + static_cast<size_t>(timeline.width) * timeline.height;
        for (int row = 0; row < timeline.height / 2; ++row)
            std::memcpy(target_uv + static_cast<size_t>(row) * timeline.width,
                        uv + static_cast<ptrdiff_t>(row) * uvs, timeline.width);
        const GstClockTime stamp = GST_BUFFER_PTS(buffer);
        const uint64_t cycle = loop_index.load(std::memory_order_relaxed);
        const bool valid_stamp = GST_CLOCK_TIME_IS_VALID(stamp) && stamp >= timeline.pts.front();
        *source_pts = valid_stamp ?
            static_cast<double>(cycle * timeline.span + stamp - timeline.pts.front()) / GST_MSECOND : -1;
        gst_video_frame_unmap(&frame);
        gst_sample_unref(sample);
        if (!valid_stamp) throw std::runtime_error("Repaired MP4 output timestamp is invalid");
        return 1;
    }

    int read(uint8_t* target, double* source_pts, int timeout_ms) {
        if (!first.empty()) {
            std::memcpy(target, first.data(), first.size());
            *source_pts = first_pts;
            first.clear();
            copied_frames.fetch_add(1, std::memory_order_relaxed);
            last_source_pts_ms.store(*source_pts, std::memory_order_relaxed);
            return 1;
        }
        const auto deadline = SteadyClock::now() + std::chrono::milliseconds(timeout_ms);
        while (true) {
            if (reached_eos) {
                if (!loop) return 2;
                // A fresh decoder is intentional: vendor seeks retain stale PTS
                // reorder state. Only the parser index is reused across loops.
                // Wait for the expected loop boundary, not a new arbitrary
                // unpaced decode burst. No output frame is repeated.
                const auto next_index = loop_index.load(std::memory_order_relaxed) + 1;
                const auto ready = epoch + std::chrono::nanoseconds(next_index * timeline.span);
                if (SteadyClock::now() < ready) {
                    if (deadline < ready) {
                        std::this_thread::sleep_until(deadline);
                        return 0;
                    }
                    std::this_thread::sleep_until(ready);
                }
                stream.stop();
                loop_index.store(next_index, std::memory_order_relaxed);
                start(backend);
            }
            const int pull_remaining = static_cast<int>(std::max<int64_t>(0,
                std::chrono::duration_cast<std::chrono::milliseconds>(deadline - SteadyClock::now()).count()));
            const int result = pull(target, source_pts, pull_remaining);
            if (result == 1) {
                const auto previous = last_source_pts_ms.load(std::memory_order_relaxed);
                if (*source_pts <= previous)
                    throw std::runtime_error("MP4 output presentation time failed to increase");
                copied_frames.fetch_add(1, std::memory_order_relaxed);
                last_source_pts_ms.store(*source_pts, std::memory_order_relaxed);
                return 1;
            }
            if (result == 0 || !loop) return result;
            if (SteadyClock::now() >= deadline) return 0;
        }
    }
};
}

extern "C" {
const char* file_error(void) { return file_last_error.c_str(); }

void* file_open(const char* path, int loop, const char* decoder) {
    try {
        file_last_error.clear();
        if (!path || !*path || (loop != 0 && loop != 1))
            throw std::runtime_error("Invalid MP4 path or loop flag (must be 0 or 1)");
        if (!g_file_test(path, G_FILE_TEST_IS_REGULAR))
            throw std::runtime_error("MP4 file does not exist or is not a regular file");
        const std::string selected = decoder ? decoder : "vpu";
        if (selected != "vpu" && selected != "cpu" && selected != "auto")
            throw std::runtime_error("file.decoder must be vpu, cpu or auto");
        std::call_once(file_gst_once, [] { gst_init(nullptr, nullptr); });
        auto capture = std::make_unique<FileCapture>();
        capture->path = path;
        capture->loop = loop != 0;
        capture->timeline.scan(path);
        capture->first.resize(static_cast<size_t>(capture->timeline.width) * capture->timeline.height * 3 / 2);
        try {
            capture->start(selected == "cpu" ? "cpu" : "vpu");
            if (capture->pull(capture->first.data(), &capture->first_pts, 8000) != 1)
                throw std::runtime_error("MP4 startup produced no frame in 8 seconds");
        } catch (const std::exception& first_error) {
            if (selected != "auto") throw;
            capture->startup_fallback = first_error.what();
            capture->stream.stop();
            capture->epoch_set = false;
            capture->decoded_frames.store(0, std::memory_order_relaxed);
            capture->start("cpu");
            if (capture->pull(capture->first.data(), &capture->first_pts, 8000) != 1)
                throw std::runtime_error("CPU MP4 fallback produced no frame in 8 seconds");
            std::fprintf(stderr, "FILE_FALLBACK cpu: %s\n", capture->startup_fallback.c_str());
        }
        std::fprintf(stderr, "FILE_BACKEND %s %dx%d@%.6f NV12 realtime loop=%d pts-index=%zu\n",
            capture->backend.c_str(), capture->timeline.width, capture->timeline.height,
            static_cast<double>(capture->timeline.fps_n) / capture->timeline.fps_d,
            loop, capture->timeline.pts.size());
        return capture.release();
    } catch (const std::exception& error) {
        file_last_error = error.what();
        return nullptr;
    }
}

int file_read(void* handle, uint8_t* nv12, size_t capacity, double* source_pts_ms, int timeout_ms) {
    try {
        file_last_error.clear();
        auto* capture = static_cast<FileCapture*>(handle);
        if (!capture || !nv12 || !source_pts_ms || timeout_ms < 0 || timeout_ms > 60000)
            throw std::runtime_error("Invalid MP4 read handle, destination or timeout");
        const auto needed = static_cast<size_t>(capture->timeline.width) * capture->timeline.height * 3 / 2;
        if (capacity < needed) throw std::runtime_error("MP4 destination buffer is smaller than packed NV12 frame");
        std::lock_guard<std::mutex> lock(capture->read_mutex);
        return capture->read(nv12, source_pts_ms, timeout_ms);
    } catch (const std::exception& error) {
        file_last_error = error.what();
        return -1;
    }
}

const char* file_status(void* handle) {
    auto* capture = static_cast<FileCapture*>(handle);
    if (!capture) { file_status_json = "{}"; return file_status_json.c_str(); }
    std::lock_guard<std::mutex> lock(capture->metadata_mutex);
    std::ostringstream out;
    out.precision(12);
    out << "{\"width\":" << capture->timeline.width
        << ",\"height\":" << capture->timeline.height
        << ",\"fps\":" << static_cast<double>(capture->timeline.fps_n) / capture->timeline.fps_d
        << ",\"fps_n\":" << capture->timeline.fps_n
        << ",\"fps_d\":" << capture->timeline.fps_d
        << ",\"backend\":" << json_quote(capture->backend)
        << ",\"codec\":\"h264\",\"pixel_format\":\"NV12\",\"realtime\":true"
        << ",\"loop\":" << (capture->loop ? "true" : "false")
        << ",\"loop_index\":" << capture->loop_index.load(std::memory_order_relaxed)
        << ",\"frames_per_loop\":" << capture->timeline.pts.size()
        << ",\"duration_ms\":" << static_cast<double>(capture->timeline.span) / GST_MSECOND
        << ",\"pts_origin_ms\":" << static_cast<double>(capture->timeline.pts.front()) / GST_MSECOND
        << ",\"header_only_access_units\":" << capture->timeline.headers
        << ",\"copied_frames\":" << capture->copied_frames.load(std::memory_order_relaxed)
        << ",\"decoded_frames\":" << capture->decoded_frames.load(std::memory_order_relaxed)
        << ",\"last_source_pts_ms\":" << capture->last_source_pts_ms.load(std::memory_order_relaxed)
        << ",\"pts_repaired\":true,\"pts_repair_method\":\"sorted-vcl-presentation-ordinal\""
        << ",\"fallback_reason\":" << json_quote(capture->startup_fallback)
        << ",\"path\":" << json_quote(capture->path)
        << ",\"pipeline\":" << json_quote(capture->description) << '}';
    file_status_json = out.str();
    return file_status_json.c_str();
}

void file_close(void* handle) { delete static_cast<FileCapture*>(handle); }
}
