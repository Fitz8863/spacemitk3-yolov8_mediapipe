#include "bridge.hpp"
#include "config.hpp"
#include "hand_pipeline.hpp"
#include "inspection.hpp"
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <iostream>
#include <sys/wait.h>
#include <unistd.h>
using namespace cppall;
int main(int argc, char **argv) {
    try {
        std::string worker;
        std::filesystem::path output = "outputs/acceptance/fixed";
        double duration = 8;
        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if (i + 1 >= argc)
                throw std::runtime_error("missing argument");
            if (a == "--worker")
                worker = argv[++i];
            else if (a == "--output")
                output = argv[++i];
            else if (a == "--seconds")
                duration = std::stod(argv[++i]);
            else
                throw std::runtime_error("unknown probe option");
        }
        auto cfg = load_config("config.json");
        std::filesystem::create_directories(output);
        auto exe = std::filesystem::canonical("/proc/self/exe").string();
        if (worker.empty()) {
            std::map<std::string, pid_t> pids;
            for (const auto &name : worker_names) {
                pid_t p = fork();
                if (p < 0)
                    throw std::runtime_error("fork failed");
                if (p == 0) {
                    auto lib = cfg.root / "build" /
                               (name.starts_with("mediapi") ? "libhand_ort.so" : "liball_yolo.so");
                    setenv("LD_PRELOAD", lib.c_str(), 1);
                    std::string sec = std::to_string(duration);
                    execl(exe.c_str(), exe.c_str(), "--worker", name.c_str(), "--output", output.c_str(),
                          "--seconds", sec.c_str(), nullptr);
                    _exit(127);
                }
                pids[name] = p;
            }
            double deadline = seconds() + 90;
            while (true) {
                bool ready = true;
                for (const auto &name : worker_names)
                    ready = ready && std::filesystem::exists(output / (name + ".ready.json"));
                if (ready)
                    break;
                for (auto [name, p] : pids) {
                    int status;
                    if (waitpid(p, &status, WNOHANG) == p) {
                        for (auto [other, q] : pids)
                            kill(q, SIGTERM);
                        throw std::runtime_error("fixed worker died: " + name);
                    }
                }
                if (seconds() > deadline)
                    throw std::runtime_error("fixed startup timeout");
                usleep(10000);
            }
            write_json(output / "start.json", {{"time", seconds()}});
            Json exits = Json::object(), results = Json::object();
            bool passed = true;
            for (auto [name, p] : pids) {
                int status;
                waitpid(p, &status, 0);
                exits[name] = WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
                passed = passed && exits[name] == 0;
                results[name] = read_json(output / (name + ".result.json"));
            }
            write_json(output / "result.json",
                       {{"results", results},
                        {"exitcodes", exits},
                        {"scope", "fixed real frames, four YOLO models paced at 21fps, full MediaPipe "
                                  "pipelines; no camera/GPU/display"}});
            std::cout << results.dump() << std::endl;
            return passed ? 0 : 1;
        }
        const auto &spec = cfg.workers.at(worker);
        auto file =
            cfg.root / "testdata" / (worker.ends_with("_2") ? "mediapi_2.dual.png" : "mediapi.dual.png");
        auto frame = cv::imread(file.string());
        if (frame.empty())
            throw std::runtime_error("fixture unavailable");
        cv::setNumThreads(1);
        std::unique_ptr<HandPipeline> hand;
        std::unique_ptr<YoloApi> api;
        void *handle = nullptr;
        std::vector<float> tensor(3 * 640 * 640), boxes(300 * 6);
        if (spec.hand())
            hand = std::make_unique<HandPipeline>(cfg.root, spec);
        else {
            api = std::make_unique<YoloApi>(cfg.root / "build/liball_yolo.so");
            handle = api->create(spec.model.c_str(), spec.threads, spec.affinity.c_str());
            if (!handle)
                throw std::runtime_error(api->error());
            cv::Mat rgb;
            cv::resize(frame, rgb, {640, 640});
            cv::cvtColor(rgb, rgb, cv::COLOR_BGR2RGB);
            for (size_t i = 0; i < 640 * 640; ++i)
                for (int c = 0; c < 3; ++c)
                    tensor[c * 640 * 640 + i] = float(rgb.data[3 * i + c]) * (1.f / 255.f);
        }
        bind_x100();
        HandStats stats;
        auto run = [&] {
            if (hand)
                return int(hand->process(frame, stats).size());
            int n = api->run(handle, tensor.data(), tensor.size(), spec.conf, 1, 0, 0, 640, 640, boxes.data(),
                             300);
            if (n < 0)
                throw std::runtime_error(api->error());
            return n;
        };
        for (int i = 0; i < 12; ++i)
            run();
        if (cfg.hugepages)
            advise_large_pages();
        auto before = thread_snapshot(getpid());
        for (int i = 0; i < 5; ++i)
            run();
        auto binding = ep_activity(before, thread_snapshot(getpid()), worker_cores.at(worker));
        if (!binding["binding_verified"].get<bool>())
            throw std::runtime_error("fixed EP binding failed");
        write_json(output / (worker + ".ready.json"), {{"binding", binding}});
        double timeout = seconds() + 90;
        while (!std::filesystem::exists(output / "start.json")) {
            if (seconds() > timeout)
                throw std::runtime_error("fixed start timeout");
            usleep(10000);
        }
        before = thread_snapshot(getpid());
        double begin = seconds(), next = begin;
        int frames = 0, two_hands = 0;
        double total = 0, ep = 0;
        while (seconds() - begin < duration) {
            if (!hand) {
                next += 1. / 21;
                auto delay = next - seconds();
                if (delay > 0)
                    usleep(delay * 1e6);
            }
            double t = seconds();
            int objects = run();
            total += (seconds() - t) * 1000;
            if (hand) {
                ep += stats.palm_ms + stats.landmark_ms;
                if (objects == 2)
                    ++two_hands;
            }
            ++frames;
        }
        double elapsed = seconds() - begin;
        binding = ep_activity(before, thread_snapshot(getpid()), worker_cores.at(worker));
        Json report = {{"name", worker},
                       {"fps", frames / elapsed},
                       {"frames", frames},
                       {"seconds", elapsed},
                       {"mean_ms", total / frames},
                       {"mean_ep_ms", ep / frames},
                       {"two_hand_frames", two_hands},
                       {"binding", binding}};
        write_json(output / (worker + ".result.json"), report);
        if (handle)
            api->destroy(handle);
        return binding["binding_verified"].get<bool>() ? 0 : 1;
    } catch (const std::exception &e) {
        std::cerr << e.what() << std::endl;
        return 2;
    }
}
