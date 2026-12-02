#include "bridge.hpp"
#include "config.hpp"
#include <cstdlib>
#include <iostream>
#include <string_view>

using namespace cppall;
namespace fs = std::filesystem;

static void require(bool condition, const std::string &message) {
    if (!condition)
        throw std::runtime_error(message);
}

template <class F> static void expect_error(F action, std::string_view message) {
    try {
        action();
    } catch (const std::exception &error) {
        if (std::string_view(error.what()).find(message) != std::string_view::npos)
            return;
        throw;
    }
    throw std::runtime_error("expected error containing " + std::string(message));
}

static void test_sources(const fs::path &tmp) {
    const auto root = fs::canonical("/proc/self/exe").parent_path().parent_path().parent_path();
    const auto demo = root / "demo/customer-demo.mp4", config_path = tmp / "config.json";
    auto json = read_json(root / "config.json");
    auto &streams = json.at("streams");
    auto load = [&] { write_json(config_path, json); return load_config(config_path); };
    for (auto &stream : streams)
        stream.update(Json{{"type", "file"}, {"source", "demo/customer-demo.mp4"},
                           {"width", 1280}, {"height", 720}, {"fps", 30}});

    const auto cfg = load();
    require(cfg.streams[0].source == demo && cfg.streams[1].source == demo, "same project-relative MP4");
    fs::create_symlink(demo, tmp / "relative.mp4");
    streams[0]["source"] = "relative.mp4";
    streams[1]["source"] = demo.string();
    streams[0]["loop"] = false;
    const auto relative = load();
    require(fs::equivalent(relative.streams[0].source, demo) && !relative.streams[0].loop &&
            relative.streams[1].source == demo, "config-relative and absolute file paths");
    streams[0]["source"] = "missing.mp4";
    expect_error(load, "missing MP4 file");

    streams[0].update(Json{{"type", "camera"}, {"source", "/dev/video1"}});
    require(load().streams[1].type == "file", "camera and file together");
    streams[1].update(Json{{"type", "camera"}, {"source", "/dev/video3"}});
    require(load().streams[1].source == "/dev/video3", "two distinct cameras");
    streams[1]["source"] = "/dev/video1";
    expect_error(load, "duplicate camera device");

    const auto library = root / "build/liball_camera.so";
    auto stream = cfg.streams.front();
    // The packaged file must open using the selected decoder before the frame pool is written.
    {
        SourceApi input(library, stream);
        std::vector<uint8_t> frame(std::size_t(stream.width) * stream.height * 3 / 2);
        double first_pts = -1., next_pts = -1.;
        require(input.read(frame.data(), frame.size(), &first_pts, 2000) == 1, "first MP4 frame");
        require(input.read(frame.data(), frame.size(), &next_pts, 2000) == 1 && next_pts > first_pts,
                "second MP4 frame advances PTS");
    }
    auto open = [&] { SourceApi input(library, stream); };
    stream.width /= 2;
    expect_error(open, "MP4 format mismatch");
    stream.width *= 2;
    stream.fps = 25;
    expect_error(open, "MP4 format mismatch");
    stream.source = (tmp / "broken.mp4").string();
    std::ofstream(stream.source) << "invalid MP4";
    expect_error(open, "broken.mp4");
}

int main() {
    char tmp[] = "/tmp/k3-input-test-XXXXXX";
    if (!mkdtemp(tmp))
        return 1;
    int rc = 0;
    try {
        test_sources(tmp);
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        rc = 1;
    }
    fs::remove_all(tmp);
    return rc;
}
