#include "common.hpp"
#include "bridge.hpp"
#include "config.hpp"
#include "frame_pool.hpp"
#include "hand_pipeline.hpp"
#include "inspection.hpp"
#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <atomic>
#include <cstring>
#include <cmath>
#include <ctime>
#include <csignal>
#include <condition_variable>
#include <iomanip>
#include <iostream>
#include <map>
#include <mutex>
#include <optional>
#include <sys/prctl.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
namespace cppall {
static std::atomic<bool> interrupted{false};
static_assert(std::atomic<bool>::is_always_lock_free);
static void signal_handler(int) { interrupted.store(true, std::memory_order_relaxed); }
struct Options {
    std::filesystem::path config = "config.json", run;
    std::string role, pool1, pool2;
    double duration = 0;
    bool no_display = false;
};
static bool stopped(const std::filesystem::path &run) {
    return interrupted.load(std::memory_order_relaxed) || std::filesystem::exists(run / "request-stop.json");
}
static void request_stop(const std::filesystem::path &run, const std::string &reason) {
    write_json(run / "request-stop.json", {{"reason", reason}});
    interrupted.store(true);
}
static const StreamConfig &stream_for(const AppConfig &c, const std::string &name) {
    for (const auto &s : c.streams)
        if (s.name == name)
            return s;
    throw std::runtime_error("unknown camera " + name);
}
static std::string pool_name(const AppConfig &c, const Options &o, const std::string &stream) {
    return stream == c.streams[0].name ? o.pool1 : o.pool2;
}
static void wait_for_start(const Options &o) {
    while (!stopped(o.run) && !std::filesystem::exists(o.run / "start.json"))
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
}
static std::string unique_run() {
    auto t = std::time(nullptr);
    std::tm tm{};
    localtime_r(&t, &tm);
    std::ostringstream s;
    s << std::put_time(&tm, "%Y%m%d-%H%M%S") << "-cpp-" << getpid();
    return s.str();
}
static std::unique_ptr<FramePool> open_pool(const AppConfig &c, const Options &o, const std::string &stream,
                                            bool owner) {
    auto &s = stream_for(c, stream);
    return std::make_unique<FramePool>(pool_name(c, o, stream), s.width, s.height, c.preview_width,
                                       c.shared_slots, owner);
}
static void configure_csv(std::ofstream &file) {
    file << std::setprecision(17);
    file.exceptions(std::ios::badbit | std::ios::failbit);
}
static const std::vector<std::string> stage_fields = {"palm_ms",
                                                      "landmark_ms",
                                                      "palm_runs",
                                                      "landmark_runs",
                                                      "preprocess_ms",
                                                      "postprocess_ms",
                                                      "ep_wall_ms",
                                                      "pipeline_ms",
                                                      "landmark_prepare_ms",
                                                      "landmark_prepare_cpu_ms",
                                                      "landmark_prepare_wait_ms",
                                                      "landmark_ep_ms",
                                                      "ep_caller_cpu_ms",
                                                      "ep_queue_wait_ms",
                                                      "ep_result_wait_ms",
                                                      "ep_handoff_ms",
                                                      "cpu_ep_overlap_ms",
                                                      "input_acquire_ms",
                                                      "inference_cpu_ms"};
static void source_worker(const AppConfig &c, const Options &o, const std::string &name) {
    bind_x100();
    auto &s = stream_for(c, name);
    auto pool = open_pool(c, o, name, false);
    CameraApi api(c.root / "build/liball_camera.so");
    struct Handles {
        CameraApi &a;
        void *camera = nullptr;
        void *gpu = nullptr;
        ~Handles() {
            if (gpu)
                a.gpu_close(gpu);
            if (camera)
                a.close(camera);
        }
    } handles{api};
    wait_for_start(o);
    if (stopped(o.run))
        return;
    handles.camera = api.open(s.source.c_str(), s.width, s.height, s.fps, s.decoder.c_str());
    if (!handles.camera)
        throw std::runtime_error(api.error());
    handles.gpu = api.gpu_create(640, 640);
    if (!handles.gpu)
        throw std::runtime_error(api.gpu_error());
    Json status = Json::parse(api.status(handles.camera));
    status["source"] = s.source;
    status["kind"] = "camera";
    status["stream"] = name;
    status["gpu"] = api.gpu_device(handles.gpu);
    write_json(o.run / (name + ".source.json"), status);
    if (name == c.streams[0].name)
        write_json(o.run / "camera.json", status);
    write_json(o.run / ("ready-source-" + name + ".json"), {{"pid", getpid()}, {"ready_at", seconds()}});
    std::ofstream capture(o.run / (name + ".capture.csv"));
    configure_csv(capture);
    capture << "sequence,captured_at,source_pts_ms,gpu_ms,prepare_ms,published\n";
    std::vector<uint8_t> nv12(size_t(s.width) * s.height * 3 / 2);
    auto next = Clock::now();
    int timeouts = 0;
    int64_t sequence = 0;
    uint64_t published = 0;
    while (!stopped(o.run)) {
        std::this_thread::sleep_until(next);
        next = std::max(next + std::chrono::duration_cast<Clock::duration>(
                                   std::chrono::duration<double>(1 / c.prepare_fps)),
                        Clock::now());
        double pts = 0;
        FramePool::Writer writer;
        bool accepted = pool->reserve(sequence, writer);
        // The native decoder copies directly into its final shared NV12 slot.
        // If all slots are leased, drain into the bounded discard buffer.
        uint8_t *pixels = accepted ? writer.nv12 : nv12.data();
        int rc = api.read(handles.camera, pixels, nv12.size(), &pts, 1000);
        if (rc < 0)
            throw std::runtime_error(api.error());
        if (!rc) {
            if (++timeouts >= 10)
                throw std::runtime_error("camera timed out for 10 seconds");
            continue;
        }
        timeouts = 0;
        double captured = seconds();
        double gpu_ms = 0;
        if (accepted) {
            float scale = 1;
            int px = 0, py = 0;
            if (api.gpu_run(handles.gpu, pixels, s.width, s.height, writer.tensor, 3 * 640 * 640, &scale, &px,
                            &py, &gpu_ms))
                throw std::runtime_error(api.gpu_error());
            cv::Mat raw(s.height * 3 / 2, s.width, CV_8UC1, pixels),
                bgr(s.height, s.width, CV_8UC3, writer.bgr),
                preview(pool->preview_height(), pool->preview_width(), CV_8UC3, writer.preview);
            cv::cvtColor(raw, bgr, cv::COLOR_YUV2BGR_NV12);
            if (c.display)
                cv::resize(bgr, preview, preview.size(), 0, 0, cv::INTER_LINEAR);
            if (published == 0) {
                if (!cv::imwrite((o.run / (name + ".first.png")).string(), bgr))
                    throw std::runtime_error("cannot save first camera frame");
                cv::Scalar mean, sd;
                cv::meanStdDev(bgr.reshape(1), mean, sd);
                double low = 0, high = 0;
                cv::minMaxLoc(raw, &low, &high);
                Json payload = {{"source", s.source}, {"bgr_mean", mean[0]}, {"bgr_std", sd[0]},
                                {"nv12_min", low},    {"nv12_max", high},    {"frame_sequence", sequence}};
                write_json(o.run / (name + ".payload-check.json"), payload);
                if (name == c.streams[0].name)
                    write_json(o.run / "payload-check.json", payload);
            }
            FramePool::Meta meta{sequence, captured, pts, scale, gpu_ms, px, py};
            writer.commit(meta);
            ++published;
        }
        capture << sequence << ',' << captured << ',' << pts << ',' << gpu_ms << ','
                << (seconds() - captured) * 1000 << ',' << int(accepted) << '\n';
        capture.flush();
        ++sequence;
    }
    status = Json::parse(api.status(handles.camera));
    status["source"] = s.source;
    status["captured"] = sequence;
    status["published"] = published;
    write_json(o.run / (name + ".source.final.json"), status);
}
struct Result {
    int64_t sequence = -1;
    double captured = 0, started = 0, inferred = 0;
    int objects = 0;
    Json stages;
    cv::Mat preview;
    std::vector<HandResult> hands;
    std::vector<std::array<float, 6>> boxes;
};
static void model_worker(const AppConfig &c, const Options &o, const std::string &name) {
    auto &cfg = c.workers.at(name);
    auto &s = stream_for(c, c.routes.at(name));
    auto pool = open_pool(c, o, s.name, false);
    std::unique_ptr<HandPipeline> hand;
    std::unique_ptr<YoloApi> yolo_api;
    void *yolo = nullptr;
    struct YoloGuard {
        YoloApi *api = nullptr;
        void *handle = nullptr;
        ~YoloGuard() {
            if (handle)
                api->destroy(handle);
        }
    } yolo_guard;
    std::vector<float> warm(3 * 640 * 640, 0), boxes(300 * 6);
    auto warm_yolo = [&] {
        int rc =
            yolo_api->run(yolo, warm.data(), warm.size(), cfg.conf, 1, 0, 0, 640, 640, boxes.data(), 300);
        if (rc < 0)
            throw std::runtime_error(yolo_api->error());
    };
    if (cfg.hand())
        hand = std::make_unique<HandPipeline>(c.root, cfg);
    else {
        yolo_api = std::make_unique<YoloApi>(c.root / "build/liball_yolo.so");
        yolo = yolo_api->create(cfg.model.c_str(), cfg.threads, cfg.affinity.c_str());
        if (!yolo)
            throw std::runtime_error(yolo_api->error());
        yolo_guard.api = yolo_api.get();
        yolo_guard.handle = yolo;
    }
    bind_x100();
    if (hand)
        hand->warmup();
    else
        warm_yolo();
    auto before = thread_snapshot(getpid());
    if (hand)
        hand->warmup();
    else
        for (int i = 0; i < 5; ++i)
            warm_yolo();
    auto verified = ep_activity(before, thread_snapshot(getpid()), worker_cores.at(name));
    if (!verified["binding_verified"].get<bool>())
        throw std::runtime_error("actual EP CPU verification failed: " + verified.dump());
    Json memory = c.hugepages ? advise_large_pages() : Json::object();
    write_json(o.run / (name + ".memory.json"), memory);
    std::string title = (cfg.hand()                    ? "MediaPipe"
                         : name.starts_with("yolov8n") ? "YOLOv8n"
                                                       : "YOLOv8s") +
                        std::string(" [") + s.name + "] | EP" + cfg.affinity;
    if (c.display) {
        cv::namedWindow(title, cv::WINDOW_NORMAL | cv::WINDOW_GUI_NORMAL);
        cv::resizeWindow(title, pool->preview_width(), pool->preview_height());
        auto [x, y] = c.positions.at(name);
        cv::moveWindow(title, x, y);
    }
    write_json(o.run / ("ready-" + name + ".json"),
               {{"pid", getpid()}, {"binding", verified}, {"ready_at", seconds()}});
    std::mutex mutex;
    std::condition_variable changed;
    std::shared_ptr<Result> pending;
    std::exception_ptr error;
    std::atomic<bool> cancel{false}, finished{false};
    std::atomic<uint64_t> inferred{0};
    uint64_t displayed = 0, replaced = 0;
    auto infer = [&] {
        try {
            bind_x100();
            std::ofstream file(o.run / (name + ".inference.csv"));
            configure_csv(file);
            file << "sequence,captured_at,inference_started_at,inference_completed_at,infer_ms,objects,"
                    "skipped_input";
            for (const auto &k : stage_fields)
                file << ',' << k;
            file << '\n';
            int64_t last = -1;
            wait_for_start(o);
            while (!cancel.load() && !stopped(o.run)) {
                FramePool::Lease lease;
                double acquire = seconds();
                if (!pool->acquire(last, lease, 50))
                    continue;
                auto result = std::make_shared<Result>();
                result->sequence = lease.meta.sequence;
                result->captured = lease.meta.captured;
                if (result->sequence <= last)
                    throw std::runtime_error("input frame repeated");
                if (c.display)
                    result->preview = cv::Mat(pool->preview_height(), pool->preview_width(), CV_8UC3,
                                              const_cast<uint8_t *>(lease.preview))
                                          .clone();
                result->started = seconds();
                double cpu = thread_seconds();
                if (hand) {
                    HandStats stats;
                    cv::Mat bgr(s.height, s.width, CV_8UC3, const_cast<uint8_t *>(lease.bgr));
                    result->hands = hand->process(bgr, stats);
                    result->objects = result->hands.size();
                    result->stages = stats.json();
                } else {
                    int n = yolo_api->run(yolo, lease.tensor, 3 * 640 * 640, cfg.conf, lease.meta.scale,
                                          lease.meta.pad_x, lease.meta.pad_y, s.width, s.height, boxes.data(),
                                          300);
                    if (n < 0)
                        throw std::runtime_error(yolo_api->error());
                    result->objects = n;
                    result->boxes.resize(n);
                    std::memcpy(result->boxes.data(), boxes.data(), n * 6 * sizeof(float));
                }
                lease.release();
                result->inferred = seconds();
                result->stages["input_acquire_ms"] = (result->started - acquire) * 1000;
                result->stages["inference_cpu_ms"] = (thread_seconds() - cpu) * 1000;
                int64_t skipped = last >= 0 ? result->sequence - last - 1 : 0;
                last = result->sequence;
                file << last << ',' << result->captured << ',' << result->started << ',' << result->inferred
                     << ',' << (result->inferred - result->started) * 1000 << ',' << result->objects << ','
                     << skipped;
                for (const auto &k : stage_fields)
                    file << ',' << result->stages.value(k, 0.);
                file << '\n';
                file.flush();
                ++inferred;
                {
                    std::lock_guard lock(mutex);
                    if (pending)
                        ++replaced;
                    pending = std::move(result);
                }
                changed.notify_one();
            }
        } catch (...) {
            std::lock_guard lock(mutex);
            error = std::current_exception();
            cancel.store(true);
        }
        finished.store(true);
        changed.notify_one();
    };
    std::thread inference(infer);
    double begin = seconds();
    int64_t last = -1;
    try {
        std::ofstream file(o.run / (name + ".csv"));
        configure_csv(file);
        file << "sequence,captured_at,inference_started_at,inference_completed_at,display_submitted_at,"
                "completed_at,infer_ms,draw_ms,latency_ms,objects";
        for (const auto &k : stage_fields)
            file << ',' << k;
        file << '\n';
        double last_status = 0;
        while (!cancel.load() && !stopped(o.run)) {
            std::shared_ptr<Result> result;
            {
                std::unique_lock lock(mutex);
                changed.wait_for(lock, std::chrono::milliseconds(20),
                                 [&] { return pending || finished.load(); });
                result = std::move(pending);
            }
            double draw = seconds(), submitted = 0;
            if (result) {
                if (result->sequence <= last)
                    throw std::runtime_error("display frame repeated");
                last = result->sequence;
                if (c.display) {
                    auto &preview = result->preview;
                    if (hand)
                        draw_hands(preview, result->hands, double(pool->preview_width()) / s.width);
                    else
                        for (auto &b : result->boxes) {
                            double sx = double(pool->preview_width()) / s.width,
                                   sy = double(pool->preview_height()) / s.height;
                            cv::Point a(int(b[0] * sx), int(b[1] * sy)), z(int(b[2] * sx), int(b[3] * sy));
                            cv::rectangle(preview, a, z, {40, 190, 255}, 2);
                            int klass = int(b[5]);
                            if (klass < 0 || klass >= int(cfg.classes.size()))
                                throw std::runtime_error("YOLO output class outside configured labels");
                            cv::putText(preview, cfg.classes[klass] + cv::format(" %.2f", b[4]),
                                        {a.x, std::max(38, a.y - 4)}, cv::FONT_HERSHEY_SIMPLEX, .45,
                                        {40, 190, 255}, 1, cv::LINE_AA);
                        }
                    double elapsed = std::max(.001, seconds() - begin);
                    cv::rectangle(preview, {0, 0}, {preview.cols, 30}, {20, 20, 20}, -1);
                    cv::putText(preview,
                                name + cv::format(" D %.1f | I %.1f FPS | objects %d",
                                                  (displayed + 1) / elapsed, inferred.load() / elapsed,
                                                  result->objects),
                                {8, 22}, cv::FONT_HERSHEY_SIMPLEX, .48, {255, 255, 255}, 1, cv::LINE_AA);
                    cv::imshow(title, preview);
                    submitted = seconds();
                    ++displayed;
                }
                double done = seconds();
                file << result->sequence << ',' << result->captured << ',' << result->started << ','
                     << result->inferred << ',';
                if (c.display)
                    file << submitted;
                file << ',' << done << ',' << (result->inferred - result->started) * 1000 << ','
                     << (done - draw) * 1000 << ',' << (done - result->captured) * 1000 << ','
                     << result->objects;
                for (const auto &k : stage_fields)
                    file << ',' << result->stages.value(k, 0.);
                file << '\n';
                file.flush();
            }
            if (c.display) {
                int key = cv::waitKey(1) & 255;
                if (key == 'q' || key == 27 || cv::getWindowProperty(title, cv::WND_PROP_VISIBLE) < 1) {
                    request_stop(o.run, "window stop: " + name);
                    break;
                }
            }
            if (finished.load() && !result)
                break;
            if (seconds() - last_status >= 2) {
                write_json(o.run / (name + ".progress.json"), {{"inferred_frames", inferred.load()},
                                                               {"displayed_frames", displayed},
                                                               {"last_sequence", last},
                                                               {"time", seconds()}});
                last_status = seconds();
            }
        }
    } catch (...) {
        cancel.store(true);
        inference.join();
        if (c.display)
            cv::destroyWindow(title);
        throw;
    }
    cancel.store(true);
    inference.join();
    if (c.display)
        cv::destroyWindow(title);
    if (error)
        std::rethrow_exception(error);
    write_json(o.run / (name + ".final.json"), {{"frames", inferred.load()},
                                                {"displayed_frames", displayed},
                                                {"dropped_before_display", replaced},
                                                {"binding", verified}});
}
static std::vector<Json> csv_rows(const std::filesystem::path &path) {
    std::ifstream f(path);
    std::string header;
    std::getline(f, header);
    std::vector<std::string> keys;
    std::stringstream h(header);
    std::string part;
    while (std::getline(h, part, ','))
        keys.push_back(part);
    std::vector<Json> rows;
    std::string line;
    while (std::getline(f, line)) {
        std::stringstream s(line);
        Json row = Json::object();
        size_t i = 0;
        bool invalid = false;
        while (std::getline(s, part, ',')) {
            if (i >= keys.size()) {
                invalid = true;
                break;
            }
            try {
                row[keys[i]] = part.empty() ? Json(nullptr) : Json(std::stod(part));
            } catch (...) {
                invalid = true;
                break;
            }
            ++i;
        }
        if (!invalid && i == keys.size())
            rows.push_back(std::move(row));
    }
    return rows;
}
static Json summarize(const AppConfig &c, const Options &o, const std::map<std::string, pid_t> &pids,
                      double begin, double end, const Json &before, const Json &after) {
    Json summary = {{"started_monotonic", begin}, {"ended_monotonic", end},
                    {"seconds", end - begin},     {"display_enabled", c.display},
                    {"single_camera", false},     {"mode", "independent latest frame"},
                    {"routes", c.routes},         {"pids", pids},
                    {"results", Json::object()},  {"runtime_evidence", Json::object()},
                    {"all_processes_alive", true}};
    bool all = true;
    for (const auto &name : worker_names) {
        auto rows = csv_rows(o.run / (name + ".csv")),
             inferences = csv_rows(o.run / (name + ".inference.csv"));
        std::vector<Json> displayed, inferred;
        std::string time = c.display ? "display_submitted_at" : "completed_at";
        double total_infer = 0, total_draw = 0, total_latency = 0;
        Json distribution = {{"0", 0}, {"1", 0}, {"2", 0}}, stages = Json::object();
        int64_t last = -1;
        for (const auto &row : rows) {
            int64_t seq = row.at("sequence").get<double>();
            if (seq <= last)
                throw std::runtime_error("audit found repeated frame " + name);
            last = seq;
            if (row.at(time).is_null())
                continue;
            double t = row.at(time);
            if (t >= begin && t < end) {
                displayed.push_back(row);
                total_infer += row.at("infer_ms").get<double>();
                total_draw += row.at("draw_ms").get<double>();
                total_latency += row.at("latency_ms").get<double>();
                if (c.workers.at(name).hand()) {
                    std::string n = std::to_string(int(row.at("objects").get<double>()));
                    distribution[n] = distribution.value(n, 0) + 1;
                }
            }
        }
        for (const auto &row : inferences) {
            double t = row.at("inference_completed_at");
            if (t >= begin && t < end) {
                inferred.push_back(row);
                for (const auto &k : stage_fields)
                    stages[k] = stages.value(k, 0.) + row.value(k, 0.);
            }
        }
        for (auto &[k, v] : stages.items())
            v = v.get<double>() / std::max(size_t(1), inferred.size());
        auto binding = ep_activity(before.at(name), after.at(name), worker_cores.at(name));
        double fps = displayed.size() / (end - begin), infer_fps = inferred.size() / (end - begin);
        Json result = {{"source", c.routes.at(name)},
                       {"model_type", name.starts_with("mediapi")   ? "mediapi"
                                      : name.starts_with("yolov8n") ? "yolov8n"
                                                                    : "yolov8s"},
                       {"frames", displayed.size()},
                       {"inferred_frames", inferred.size()},
                       {"fps", fps},
                       {"inference_fps", infer_fps},
                       {"sequence_strictly_increasing", true},
                       {"requested_ep_cpus", worker_cores.at(name)},
                       {"mean_infer_ms", total_infer / std::max(size_t(1), displayed.size())},
                       {"mean_draw_ms", total_draw / std::max(size_t(1), displayed.size())},
                       {"mean_latency_ms", total_latency / std::max(size_t(1), displayed.size())},
                       {"hand_distribution", c.workers.at(name).hand() ? distribution : Json(nullptr)}};
        result.update(binding);
        if (!displayed.empty()) {
            result["first_sequence"] = displayed.front()["sequence"];
            result["last_sequence"] = displayed.back()["sequence"];
        }
        if (c.workers.at(name).hand())
            result["mean_stage_ms"] = stages;
        summary["results"][name] = result;
        all = all && fps >= c.target_fps && infer_fps >= c.target_fps &&
              binding.at("binding_verified").get<bool>();
    }
    Json owners = Json::object(), streams = Json::object(), payloads = Json::object();
    for (auto [name, pid] : pids) {
        summary["runtime_evidence"][name] = runtime_evidence(pid);
        if (kill(pid, 0))
            summary["all_processes_alive"] = false;
    }
    bool ownership = true;
    for (const auto &s : c.streams) {
        auto rows = csv_rows(o.run / (s.name + ".capture.csv"));
        int frames = 0;
        for (const auto &row : rows) {
            double t = row.at("captured_at");
            if (t >= begin && t < end)
                ++frames;
        }
        streams[s.name] = {{"type", "camera"},
                           {"source", s.source},
                           {"frames", frames},
                           {"fps", frames / (end - begin)},
                           {"status", read_json(o.run / (s.name + ".source.json"))}};
        std::vector<std::string> actual;
        for (const auto &[name, e] : summary["runtime_evidence"].items()) {
            bool owns = false;
            for (auto &[fd, value] : e["device_fds"].items())
                if (std::filesystem::weakly_canonical(value.get<std::string>()) ==
                    std::filesystem::weakly_canonical(s.source))
                    owns = true;
            if (owns)
                actual.push_back(name);
        }
        bool valid = actual == std::vector<std::string>{"source:" + s.name};
        ownership = ownership && valid;
        owners[s.name] = {{"device", s.source}, {"owners", actual}, {"verified", valid}};
        payloads[s.name] = read_json(o.run / (s.name + ".payload-check.json"));
    }
    summary["streams"] = streams;
    summary["camera_owners"] = owners;
    summary["camera_source_owner_verified"] = ownership;
    summary["single_camera_owner_verified"] = false;
    summary["payload_checks"] = payloads;
    summary["payload_check"] = payloads[c.streams[0].name];
    summary["camera"] = streams[c.streams[0].name]["status"];
    summary["all_20fps"] = all;
    return summary;
}
static pid_t spawn_child(const AppConfig &c, const Options &o, const std::string &role) {
    pid_t pid = fork();
    if (pid < 0)
        throw std::runtime_error("fork failed");
    if (pid)
        return pid;
    // No runtime/library is initialized in the parent. Exec gives each worker
    // one independent EP adapter and a private runtime core selection.
    if (role.starts_with("source:"))
        unsetenv("LD_PRELOAD");
    else {
        auto lib = c.root / "build" / (role.starts_with("mediapi") ? "libhand_ort.so" : "liball_yolo.so");
        setenv("LD_PRELOAD", lib.c_str(), 1);
    }
    std::vector<std::string> args = {std::filesystem::canonical("/proc/self/exe").string(),
                                     "--config",
                                     c.config_path.string(),
                                     "--role",
                                     role,
                                     "--run",
                                     o.run.string(),
                                     "--pool1",
                                     o.pool1,
                                     "--pool2",
                                     o.pool2};
    if (o.no_display)
        args.push_back("--no-display");
    std::vector<char *> argv;
    for (auto &arg : args)
        argv.push_back(arg.data());
    argv.push_back(nullptr);
    execv(argv[0], argv.data());
    _exit(127);
}
static int parent(AppConfig &c, Options &o) {
    o.run = c.output_dir / unique_run();
    std::filesystem::create_directories(o.run);
    o.pool1 = "/cpp_all_" + std::to_string(getpid()) + "_0";
    o.pool2 = "/cpp_all_" + std::to_string(getpid()) + "_1";
    write_json(o.run / "config.used.json", c.used);
    std::cout << "OUTPUT " << o.run.string() << std::endl;
    auto pool1 = open_pool(c, o, c.streams[0].name, true), pool2 = open_pool(c, o, c.streams[1].name, true);
    std::map<std::string, pid_t> pids;
    std::map<std::string, int> exits;
    Json error = nullptr;
    std::vector<std::string> stuck;
    std::optional<double> sources_started, begin;
    Json before;
    double boot = seconds(), last_status = 0;
    auto snapshot = [&] {
        Json j = Json::object();
        for (const auto &name : worker_names)
            j[name] = thread_snapshot(pids.at(name));
        return j;
    };
    try {
        for (const auto &name : worker_names)
            pids[name] = spawn_child(c, o, name);
        for (const auto &s : c.streams)
            pids["source:" + s.name] = spawn_child(c, o, "source:" + s.name);
        write_json(o.run / "run.json",
                   {{"parent_pid", getpid()}, {"pids", pids}, {"output_dir", o.run.string()}});
        while (!stopped(o.run)) {
            bool models_ready = true;
            for (const auto &name : worker_names)
                models_ready = models_ready && std::filesystem::exists(o.run / ("ready-" + name + ".json"));
            if (models_ready && !std::filesystem::exists(o.run / "start.json"))
                write_json(o.run / "start.json", {{"time", seconds()}});
            bool cameras_ready = true;
            for (const auto &s : c.streams)
                cameras_ready =
                    cameras_ready && std::filesystem::exists(o.run / ("ready-source-" + s.name + ".json"));
            if (cameras_ready && !sources_started)
                sources_started = seconds();
            if (models_ready && sources_started && !begin && seconds() - *sources_started >= c.warmup_s) {
                begin = seconds();
                before = snapshot();
                std::cout << "BENCHMARK_STARTED" << std::endl;
            }
            if (begin && seconds() - *begin >= c.sample_s) {
                double end = seconds();
                auto after = snapshot();
                Json s = summarize(c, o, pids, *begin, end, before, after);
                write_json(o.run / "summary.json", s);
                write_json(o.run / "thread-window.json", {{"before", before}, {"after", after}});
                std::ofstream history(o.run / "summary-history.jsonl", std::ios::app);
                history << s.dump() << '\n';
                history.close();
                std::cout << "BENCHMARK " << s.dump() << std::endl;
                begin = end;
                before = after;
            }
            for (auto [name, pid] : pids)
                if (!exits.count(name)) {
                    int status = 0;
                    auto done = waitpid(pid, &status, WNOHANG);
                    if (done == pid) {
                        int code = WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
                        exits[name] = code;
                        if (!std::filesystem::exists(o.run / "request-stop.json")) {
                            error = {{"name", name}, {"error", "unexpected child exit"}, {"exitcode", code}};
                            interrupted.store(true);
                        }
                    }
                }
            if (seconds() - boot > 90 && (!models_ready || !sources_started))
                throw std::runtime_error("startup exceeded 90 seconds");
            if (o.duration > 0 && sources_started && seconds() - *sources_started >= o.duration)
                break;
            if (seconds() - last_status >= 1) {
                Json progress = Json::object();
                for (const auto &name : worker_names)
                    progress[name] = read_json(o.run / (name + ".progress.json"));
                write_json(o.run / "status.json", {{"ready", models_ready},
                                                   {"sources_ready", cameras_ready},
                                                   {"pids", pids},
                                                   {"progress", progress}});
                last_status = seconds();
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(25));
        }
    } catch (const std::exception &e) {
        error = {{"error", e.what()}};
    }
    write_json(o.run / "request-stop.json",
               {{"reason", error.is_null() ? "normal shutdown" : "worker failure"}});
    pool1->wake_all();
    pool2->wake_all();
    for (auto [name, pid] : pids)
        if (!exits.count(name))
            kill(pid, SIGTERM);
    double deadline = seconds() + 15;
    while (exits.size() < pids.size() && seconds() < deadline) {
        for (auto [name, pid] : pids)
            if (!exits.count(name)) {
                int status = 0;
                if (waitpid(pid, &status, WNOHANG) == pid)
                    exits[name] = WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
            }
        std::this_thread::sleep_for(std::chrono::milliseconds(25));
    }
    for (auto [name, pid] : pids)
        if (!exits.count(name)) {
            stuck.push_back(name);
            kill(pid, SIGKILL);
            int status = 0;
            waitpid(pid, &status, 0);
            exits[name] = 137;
        }
    for (auto [name, code] : exits)
        if (code && error.is_null())
            error = {{"name", name}, {"error", "nonzero child exit"}, {"exitcode", code}};
    write_json(o.run / "exit.json", {{"error", error}, {"stuck_workers", stuck}, {"exitcodes", exits}});
    return error.is_null() && stuck.empty() ? 0 : 1;
}
static Options parse(int argc, char **argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto value = [&] {
            if (i + 1 >= argc)
                throw std::runtime_error("missing value for " + arg);
            return std::string(argv[++i]);
        };
        if (arg == "--config")
            o.config = value();
        else if (arg == "--duration")
            o.duration = std::stod(value());
        else if (arg == "--no-display")
            o.no_display = true;
        else if (arg == "--role")
            o.role = value();
        else if (arg == "--run")
            o.run = value();
        else if (arg == "--pool1")
            o.pool1 = value();
        else if (arg == "--pool2")
            o.pool2 = value();
        else if (arg == "--help") {
            std::cout << "Usage: run_cpp.sh [--config config.json] [--duration seconds] [--no-display]\n";
            std::exit(0);
        } else
            throw std::runtime_error("unknown option " + arg);
    }
    if (!std::isfinite(o.duration) || o.duration < 0)
        throw std::runtime_error("duration must be finite and nonnegative");
    return o;
}
} // namespace cppall
int main(int argc, char **argv) {
    using namespace cppall;
    Options o;
    try {
        o = parse(argc, argv);
        std::signal(SIGINT, signal_handler);
        std::signal(SIGTERM, signal_handler);
        setenv("OPENBLAS_NUM_THREADS", "1", 1);
        setenv("OMP_NUM_THREADS", "1", 1);
        setenv("ORC_CODE", "backup", 1);
        cv::setNumThreads(1);
        auto c = load_config(o.config);
        if (o.no_display)
            c.display = false;
        c.used["display"]["enabled"] = c.display;
        if (c.display && !getenv("DISPLAY") && !getenv("WAYLAND_DISPLAY"))
            throw std::runtime_error("desktop display unavailable; use board terminal or --no-display");
        if (o.role.empty())
            return parent(c, o);
        pid_t parent_pid = getppid();
        prctl(PR_SET_PDEATHSIG, SIGTERM);
        if (getppid() != parent_pid)
            return 1;
        if (o.role.starts_with("source:"))
            source_worker(c, o, o.role.substr(7));
        else
            model_worker(c, o, o.role);
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "CPP_ERROR " << e.what() << std::endl;
        if (!o.run.empty()) {
            try {
                write_json(o.run / ("error-" + std::to_string(getpid()) + ".json"),
                           {{"role", o.role}, {"error", e.what()}});
            } catch (...) {
            }
        }
        return 2;
    }
}
