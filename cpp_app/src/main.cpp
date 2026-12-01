#include "common.hpp"
#include "bridge.hpp"
#include "config.hpp"
#include "frame_pool.hpp"
#include "hand_pipeline.hpp"
#include "inspection.hpp"
#include "runtime_control.hpp"
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <atomic>
#include <cerrno>
#include <cstring>
#include <cmath>
#include <csignal>
#include <condition_variable>
#include <iostream>
#include <iomanip>
#include <map>
#include <mutex>
#include <optional>
#include <sstream>
#include <sys/prctl.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
namespace cppall {
static std::atomic<bool> interrupted{false};
static_assert(std::atomic<bool>::is_always_lock_free);
static void signal_handler(int) { interrupted.store(true, std::memory_order_relaxed); }
struct Options {
    std::filesystem::path config = "config.json";
    std::string role, control, pool1, pool2;
    double duration = 0;
    bool no_display = false;
};
static bool stopped(const RuntimeControl &control) {
    return interrupted.load(std::memory_order_relaxed) || control.stopped();
}
static unsigned model_index(const std::string &name) {
    for (unsigned i = 0; i < worker_names.size(); ++i)
        if (worker_names[i] == name)
            return i;
    throw std::runtime_error("unknown model worker " + name);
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
static void wait_for_start(const RuntimeControl &control) {
    while (!stopped(control) && !control.models_ready())
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
}
static std::unique_ptr<FramePool> open_pool(const AppConfig &c, const Options &o, const std::string &stream,
                                            bool owner) {
    auto &s = stream_for(c, stream);
    return std::make_unique<FramePool>(pool_name(c, o, stream), s.width, s.height, c.preview_width,
                                       c.shared_slots, owner);
}
static void source_worker(const AppConfig &c, const Options &o, RuntimeControl &control,
                          const std::string &name) {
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
    wait_for_start(control);
    if (stopped(control))
        return;
    handles.camera = api.open(s.source.c_str(), s.width, s.height, s.fps, s.decoder.c_str());
    if (!handles.camera)
        throw std::runtime_error(api.error());
    handles.gpu = api.gpu_create(640, 640);
    if (!handles.gpu)
        throw std::runtime_error(api.gpu_error());
    const unsigned source_id = name == c.streams[0].name ? 0 : 1;
    control.source_ready(source_id);
    std::vector<uint8_t> nv12(size_t(s.width) * s.height * 3 / 2);
    auto next = Clock::now();
    int timeouts = 0;
    int64_t sequence = 0;
    while (!stopped(control)) {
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
            FramePool::Meta meta{sequence, captured, pts, scale, gpu_ms, px, py};
            writer.commit(meta);
            control.completed(ProgressStage::source, source_id, sequence);
        }
        ++sequence;
    }
}
struct Result {
    int64_t sequence = -1;
    int objects = 0;
    cv::Mat preview;
    std::vector<HandResult> hands;
    std::vector<std::array<float, 6>> boxes;
};
static void model_worker(const AppConfig &c, const Options &o, RuntimeControl &control,
                         const std::string &name) {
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
    if (c.hugepages)
        (void)advise_large_pages();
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
    const unsigned worker_id = model_index(name);
    control.model_ready(worker_id);
    std::mutex mutex;
    std::condition_variable changed;
    std::shared_ptr<Result> pending;
    std::exception_ptr error;
    std::atomic<bool> cancel{false}, finished{false};
    std::atomic<uint64_t> inferred{0};
    uint64_t displayed = 0;
    auto infer = [&] {
        try {
            bind_x100();
            int64_t last = -1;
            wait_for_start(control);
            while (!cancel.load() && !stopped(control)) {
                FramePool::Lease lease;
                if (!pool->acquire(last, lease, 50))
                    continue;
                auto result = std::make_shared<Result>();
                result->sequence = lease.meta.sequence;
                if (result->sequence <= last)
                    throw std::runtime_error("input frame repeated");
                if (c.display)
                    result->preview = cv::Mat(pool->preview_height(), pool->preview_width(), CV_8UC3,
                                              const_cast<uint8_t *>(lease.preview))
                                          .clone();
                if (hand) {
                    HandStats stats;
                    cv::Mat bgr(s.height, s.width, CV_8UC3, const_cast<uint8_t *>(lease.bgr));
                    result->hands = hand->process(bgr, stats, false);
                    result->objects = result->hands.size();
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
                last = result->sequence;
                ++inferred;
                control.completed(ProgressStage::inference, worker_id, last);
                {
                    std::lock_guard lock(mutex);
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
        while (!cancel.load() && !stopped(control)) {
            std::shared_ptr<Result> result;
            {
                std::unique_lock lock(mutex);
                changed.wait_for(lock, std::chrono::milliseconds(20),
                                 [&] { return pending || finished.load(); });
                result = std::move(pending);
            }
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
                    ++displayed;
                }
            }
            if (c.display) {
                int key = cv::waitKey(1) & 255;
                if (key == 'q' || key == 27 || cv::getWindowProperty(title, cv::WND_PROP_VISIBLE) < 1) {
                    control.request_stop();
                    break;
                }
                if (result) control.completed(ProgressStage::display, worker_id, last);
            }
            if (finished.load() && !result)
                break;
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
                                     "--control",
                                     o.control,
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
using FpsCounts = std::array<uint64_t, 6>;
static FpsCounts fps_counts(const RuntimeControl &control, ProgressStage stage) {
    FpsCounts counts{};
    for (unsigned i = 0; i < counts.size(); ++i)
        counts[i] = control.completed_count(stage, i);
    return counts;
}
static void print_fps_table(const AppConfig &c, const FpsCounts &previous_inference,
                            const FpsCounts &previous_display, const FpsCounts &inference,
                            const FpsCounts &display, double elapsed, bool terminal) {
    std::ostringstream out;
    if (terminal)
        out << "\033[2J\033[H";
    out << std::fixed << std::setprecision(2)
        << "Live FPS (last " << elapsed << " s)\n"
        << "+--------------+----------+-----------+-------------+\n"
        << "| MODEL        | CAMERA   | INFER FPS | DISPLAY FPS |\n"
        << "+--------------+----------+-----------+-------------+\n";
    for (unsigned i = 0; i < worker_names.size(); ++i) {
        const double infer_fps = double(inference[i] - previous_inference[i]) / elapsed;
        out << "| " << std::left << std::setw(12) << worker_names[i] << " | "
            << std::setw(8) << c.routes.at(worker_names[i]) << " | " << std::right << std::setw(9)
            << std::setprecision(1) << infer_fps << " | ";
        if (c.display) {
            const double display_fps = double(display[i] - previous_display[i]) / elapsed;
            out << std::setw(11) << display_fps;
        } else {
            out << std::setw(11) << "--";
        }
        out << " |\n" << std::setprecision(2);
    }
    out << "+--------------+----------+-----------+-------------+\n\n";
    const std::string text = out.str();
    size_t offset = 0;
    while (offset < text.size()) {
        const ssize_t written = ::write(STDOUT_FILENO, text.data() + offset, text.size() - offset);
        if (written < 0 && errno == EINTR)
            continue;
        if (written <= 0)
            break;
        offset += static_cast<size_t>(written);
    }
}
static int parent(AppConfig &c, Options &o) {
    const auto prefix = "/cpp_all_" + std::to_string(getpid());
    o.control = prefix + "_control";
    o.pool1 = prefix + "_0";
    o.pool2 = prefix + "_1";
    RuntimeControl control(o.control, true);
    auto pool1 = open_pool(c, o, c.streams[0].name, true), pool2 = open_pool(c, o, c.streams[1].name, true);
    std::map<std::string, pid_t> pids;
    std::map<std::string, int> exits;
    bool failed = false;
    std::optional<double> sources_started;
    double boot = seconds();
    std::array<unsigned, 6> routes{};
    for (unsigned i=0; i<routes.size(); ++i)
        routes[i] = c.routes.at(worker_names[i]) == c.streams[0].name ? 0 : 1;
    ProgressWatchdog watchdog(routes);
    double next_check = boot;
    FpsCounts previous_inference{}, previous_display{};
    std::optional<double> fps_window_started;
    double next_fps_report = 0.;
    const bool terminal_output = isatty(STDOUT_FILENO);
    auto collect_exits = [&](bool shutting_down) {
        for (const auto &[name, pid] : pids) {
            if (exits.count(name))
                continue;
            int status = 0;
            if (waitpid(pid, &status, WNOHANG) != pid)
                continue;
            int code = WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
            exits[name] = code;
            if (code || (!shutting_down && !stopped(control))) {
                std::cerr << "CPP_ERROR worker " << name << " exited with code " << code << '\n';
                failed = true;
                control.request_stop();
            }
        }
    };
    try {
        for (const auto &name : worker_names)
            pids[name] = spawn_child(c, o, name);
        for (const auto &s : c.streams)
            pids["source:" + s.name] = spawn_child(c, o, "source:" + s.name);
        while (!stopped(control)) {
            collect_exits(false);
            if (control.sources_ready() && !sources_started)
                sources_started = seconds();
            if (seconds() - boot > 90 && (!control.models_ready() || !sources_started))
                throw std::runtime_error("startup exceeded 90 seconds");
            if (o.duration > 0 && sources_started && seconds() - *sources_started >= o.duration)
                break;
            const double now = seconds();
            if (sources_started && now >= next_check) {
                next_check = now + 1.;
                if (auto stall = watchdog.poll(control, now, c.display)) {
                    const bool source = stall->stage == ProgressStage::source;
                    const char *stage = source ? "capture" :
                        stall->stage == ProgressStage::inference ? "inference" : "display";
                    throw std::runtime_error(std::string("STALL stage=") + stage + " route=" +
                        (source ? c.streams.at(stall->index).name : worker_names.at(stall->index)) +
                        " last_sequence=" + std::to_string(stall->sequence));
                }
            }
            if (sources_started && !fps_window_started) {
                previous_inference = fps_counts(control, ProgressStage::inference);
                previous_display = fps_counts(control, ProgressStage::display);
                fps_window_started = now;
                next_fps_report = now + 1.;
            } else if (fps_window_started && now >= next_fps_report) {
                const double elapsed = now - *fps_window_started;
                const auto inference = fps_counts(control, ProgressStage::inference);
                const auto display = fps_counts(control, ProgressStage::display);
                print_fps_table(c, previous_inference, previous_display, inference, display, elapsed,
                                terminal_output);
                previous_inference = inference;
                previous_display = display;
                fps_window_started = now;
                next_fps_report = now + 1.;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(25));
        }
    } catch (const std::exception &e) {
        std::cerr << "CPP_ERROR " << e.what() << '\n';
        failed = true;
    }
    control.request_stop();
    pool1->wake_all();
    pool2->wake_all();
    for (const auto &[name, pid] : pids)
        if (!exits.count(name))
            kill(pid, SIGTERM);
    const double deadline = seconds() + 15;
    while (exits.size() < pids.size() && seconds() < deadline) {
        collect_exits(true);
        std::this_thread::sleep_for(std::chrono::milliseconds(25));
    }
    for (const auto &[name, pid] : pids)
        if (!exits.count(name)) {
            std::cerr << "CPP_ERROR worker " << name << " did not stop; terminating it\n";
            failed = true;
            kill(pid, SIGKILL);
            int status = 0;
            while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
        }
    return failed ? 1 : 0;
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
        else if (arg == "--control")
            o.control = value();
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
        unsetenv("MEDIAPI_PROFILE_PREFIX");
        unsetenv("MEDIAPI_EP_PROFILE");
        unsetenv("ALL_YOLO_TIMING");
        cv::setNumThreads(1);
        auto c = load_config(o.config);
        if (o.no_display)
            c.display = false;
        if (c.display && !getenv("DISPLAY") && !getenv("WAYLAND_DISPLAY"))
            throw std::runtime_error("desktop display unavailable; use board terminal or --no-display");
        if (o.role.empty())
            return parent(c, o);
        pid_t parent_pid = getppid();
        prctl(PR_SET_PDEATHSIG, SIGTERM);
        if (getppid() != parent_pid)
            return 1;
        RuntimeControl control(o.control, false);
        if (o.role.starts_with("source:"))
            source_worker(c, o, control, o.role.substr(7));
        else
            model_worker(c, o, control, o.role);
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "CPP_ERROR " << e.what() << std::endl;
        return 2;
    }
}
