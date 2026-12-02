#include "config.hpp"
#include <cmath>
#include <set>
namespace cppall {
std::filesystem::path resolve_asset(const AppConfig &c, const std::string &value) {
    std::filesystem::path p = value;
    if (p.is_absolute())
        return p;
    auto beside = c.config_path.parent_path() / p;
    return std::filesystem::exists(beside) ? std::filesystem::absolute(beside) : c.root / p;
}
static double positive(const Json &obj, const char *key, double fallback) {
    double v = obj.value(key, fallback);
    if (!std::isfinite(v) || v <= 0)
        throw std::runtime_error(std::string(key) + " must be positive and finite");
    return v;
}
AppConfig load_config(const std::filesystem::path &path) {
    AppConfig c;
    c.config_path = std::filesystem::absolute(path);
    // Runtime installs below <project>/cpp_app/build. Config may live elsewhere.
    c.root = std::filesystem::canonical("/proc/self/exe").parent_path().parent_path().parent_path();
    std::ifstream file(c.config_path);
    if (!file)
        throw std::runtime_error("cannot open config " + c.config_path.string());
    Json j;
    file >> j;
    c.used = j;
    const auto &d = j.at("display");
    c.display = d.at("enabled");
    c.preview_width = d.at("preview_width");
    if (c.preview_width < 160 || c.preview_width > 1280)
        throw std::runtime_error("invalid preview width");
    for (const auto &name : worker_names)
        c.positions[name] = {d.at("positions").at(name).at(0), d.at("positions").at(name).at(1)};
    const auto &p = j.at("pipeline");
    if (p.at("mode") != "latest")
        throw std::runtime_error("only latest mode is supported");
    c.shared_slots = p.at("shared_slots");
    if (c.shared_slots < 2 || c.shared_slots > 8)
        throw std::runtime_error("shared_slots must be 2..8");
    c.prepare_fps = positive(p, "prepare_fps", 21);
    c.target_fps = positive(p, "target_fps", 20);
    c.hugepages = p.value("hugepages", true);
    std::set<std::string> names, devices;
    for (auto &s : j.at("streams")) {
        StreamConfig v;
        v.name = s.at("name");
        v.type = s.value("type", "camera");
        v.source = s.at("source");
        v.decoder = s.value("decoder", "vpu");
        v.width = s.at("width");
        v.height = s.at("height");
        v.fps = s.at("fps");
        if (v.width <= 0 || v.height <= 0 || v.width % 2 || v.height % 2 ||
            v.width != s.at("width").get<double>() || v.height != s.at("height").get<double>() ||
            !std::isfinite(v.fps) || v.fps <= 0)
            throw std::runtime_error(v.name + ": invalid input dimensions or FPS");
        if (v.decoder != "vpu" && v.decoder != "cpu" && v.decoder != "auto")
            throw std::runtime_error(v.name + ": invalid input decoder");
        if (c.prepare_fps > v.fps || c.prepare_fps < c.target_fps)
            throw std::runtime_error(v.name + ": prepare_fps outside target/input bounds");
        if (v.name.empty() || !names.insert(v.name).second)
            throw std::runtime_error("empty or duplicate stream name: " + v.name);
        if (v.type == "camera") {
            if (!v.source.starts_with("/dev/") || v.fps != std::trunc(v.fps) || v.fps > 240)
                throw std::runtime_error(v.name + ": invalid camera configuration");
            if (!devices.insert(std::filesystem::weakly_canonical(v.source).string()).second)
                throw std::runtime_error("duplicate camera device: " + v.source);
        } else if (v.type == "file") {
            v.source = resolve_asset(c, v.source).string();
            if (!std::filesystem::is_regular_file(v.source))
                throw std::runtime_error(v.name + ": missing MP4 file: " + v.source);
            v.loop = s.value("loop", true);
        } else {
            throw std::runtime_error(v.name + ": input type must be camera or file");
        }
        c.streams.push_back(v);
    }
    if (c.streams.size() != 2 || j.at("routes").size() != 6)
        throw std::runtime_error("requires two input streams and six model routes");
    for (const auto &name : worker_names) {
        const auto &v = j.at(name);
        WorkerConfig w;
        w.name = name;
        w.affinity = v.at("ep_affinity");
        w.threads = v.at("intra_threads");
        std::string expected;
        for (int cpu : worker_cores.at(name)) {
            if (!expected.empty())
                expected += ';';
            expected += std::to_string(cpu);
        }
        if (w.affinity != expected || w.threads != int(worker_cores.at(name).size()))
            throw std::runtime_error("fixed EP binding changed: " + name);
        c.routes[name] = j.at("routes").at(name);
        const auto &route = c.streams[name.ends_with("_2") ? 1 : 0].name;
        if (c.routes[name] != route)
            throw std::runtime_error("cross-camera route: " + name);
        if (w.hand()) {
            w.models = resolve_asset(c, v.at("models").get<std::string>()).string();
            w.max_hands = v.at("max_hands");
            if (w.max_hands != 2)
                throw std::runtime_error("dual hand recognition must stay enabled");
            w.tracking = v.at("tracking");
            w.recheck_interval = v.at("recheck_interval");
            w.landmark_batch = v.at("landmark_batch");
            w.landmark_overlap = v.at("landmark_overlap");
            w.cpu_optimization = v.at("cpu_optimization");
            w.detection_confidence = v.at("detection_confidence");
            w.presence_confidence = v.at("presence_confidence");
            w.nms_iou = v.at("nms_iou");
            w.association_iou = v.at("association_iou");
            for (double x : {w.detection_confidence, w.presence_confidence, w.nms_iou, w.association_iou})
                if (!std::isfinite(x) || x < 0 || x > 1)
                    throw std::runtime_error("invalid MediaPipe threshold");
            if (w.nms_iou >= 1 || w.recheck_interval < 1)
                throw std::runtime_error("invalid NMS/recheck interval");
            for (const std::string f : {"hand_detector.onnx", "hand_landmarks_detector.onnx",
                                        "hand_landmarks_detector_batch2.onnx"})
                if (!std::filesystem::is_regular_file(std::filesystem::path(w.models) / f))
                    throw std::runtime_error("missing hand model " + f);
        } else {
            w.model = resolve_asset(c, v.at("model").get<std::string>()).string();
            w.conf = v.at("conf");
            w.classes = v.at("classes").get<std::vector<std::string>>();
            if (!std::filesystem::is_regular_file(w.model) || !std::isfinite(w.conf) || w.conf < 0 ||
                w.conf > 1 || w.classes.empty())
                throw std::runtime_error("invalid YOLO config " + name);
        }
        c.workers[name] = w;
    }
    return c;
}
} // namespace cppall
