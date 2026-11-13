#include "hand_pipeline.hpp"
#include "inspection.hpp"
#include <opencv2/imgcodecs.hpp>
#include <iostream>
int main(int argc, char **argv) {
    using namespace cppall;
    try {
        std::filesystem::path config = "config.json", image, output = "hand-probe.json";
        int frames = 26, warmup = 0;
        bool sequence = false;
        double duration = 0;
        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            auto value = [&] {
                if (i + 1 >= argc)
                    throw std::runtime_error("missing arg");
                return std::string(argv[++i]);
            };
            if (a == "--config")
                config = value();
            else if (a == "--image")
                image = value();
            else if (a == "--output")
                output = value();
            else if (a == "--frames")
                frames = std::stoi(value());
            else if (a == "--warmup")
                warmup = std::stoi(value());
            else if (a == "--seconds")
                duration = std::stod(value());
            else if (a == "--sequence")
                sequence = true;
            else
                throw std::runtime_error("unknown probe option " + a);
        }
        auto c = load_config(config);
        auto cfg = c.workers.at("mediapi");
        HandPipeline pipeline(c.root, cfg);
        bind_x100();
        pipeline.warmup();
        auto before = thread_snapshot(getpid());
        pipeline.warmup();
        auto binding = ep_activity(before, thread_snapshot(getpid()), {11});
        if (!binding.at("binding_verified").get<bool>())
            throw std::runtime_error("probe EP binding failed");
        auto original = cv::imread(image.string());
        if (original.empty())
            throw std::runtime_error("image not readable");
        std::filesystem::create_directories(output.parent_path());
        Json results = Json::array();
        int frame = 0, call = 0;
        std::string scenario;
        bool recording = false;
        pipeline.observe_tensor = [&](const std::string &kind, const std::vector<float> &tensor) {
            if (!recording)
                return;
            std::string file = output.stem().string() + ".frame" + std::to_string(frame) + "." +
                               std::to_string(call++) + "." + kind + ".f32";
            std::ofstream out(output.parent_path() / file, std::ios::binary);
            out.write(reinterpret_cast<const char *>(tensor.data()), tensor.size() * sizeof(float));
        };
        pipeline.observe_output = [&](const std::string &kind, const std::vector<float> &tensor) {
            if (!recording)
                return;
            std::string file = output.stem().string() + ".frame" + std::to_string(frame) + "." +
                               std::to_string(call - 1) + "." + kind + ".f32";
            std::ofstream out(output.parent_path() / file, std::ios::binary);
            out.write(reinterpret_cast<const char *>(tensor.data()), tensor.size() * sizeof(float));
        };
        for (int i = 0; i < warmup; ++i) {
            HandStats s;
            pipeline.process(original, s);
        }
        if (c.hugepages)
            advise_large_pages();
        double begin = seconds();
        int measured = 0;
        do {
            scenario = sequence ? (frame < 3 || (frame >= 17 && frame < 21) ? "blank"
                                   : frame < 9                              ? "single"
                                                                            : "dual")
                                : "dual";
            cv::Mat picture = original.clone();
            if (scenario == "blank")
                picture.setTo(cv::Scalar::all(80));
            else if (scenario == "single")
                picture(cv::Rect(picture.cols / 2, 0, picture.cols - picture.cols / 2, picture.rows))
                    .setTo(cv::Scalar::all(80));
            call = 0;
            recording = duration == 0;
            HandStats stats;
            double t = seconds();
            auto hands = pipeline.process(picture, stats);
            double wall = (seconds() - t) * 1000;
            Json values = Json::array();
            for (const auto &hand : hands)
                values.push_back(hand_json(hand));
            results.push_back({{"frame", frame},
                               {"scenario", scenario},
                               {"hands", values},
                               {"stats", stats.json()},
                               {"wall_ms", wall},
                               {"tensor_calls", call}});
            ++frame;
            ++measured;
        } while (duration > 0 ? seconds() - begin < duration : frame < frames);
        double elapsed = seconds() - begin;
        auto after = thread_snapshot(getpid());
        write_json(output, {{"results", results},
                            {"fps", measured / elapsed},
                            {"seconds", elapsed},
                            {"binding", ep_activity(before, after, {11})}});
        std::cout << "PROBE " << output << " frames=" << measured << " fps=" << measured / elapsed
                  << std::endl;
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << std::endl;
        return 2;
    }
}
