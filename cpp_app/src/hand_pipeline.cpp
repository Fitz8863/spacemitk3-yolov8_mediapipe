#include "hand_pipeline.hpp"
#include "hand_tracking.hpp"
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <cstdlib>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <numeric>
#include <thread>
namespace cppall {
struct SerialExecutor::State {
    std::mutex mutex;
    std::condition_variable changed;
    bool stop = false;
    std::deque<std::packaged_task<void()>> jobs;
    std::thread thread;
};
SerialExecutor::SerialExecutor() : state_(std::make_unique<State>()) {
    auto *s = state_.get();
    s->thread = std::thread([s] {
        bind_x100();
        while (true) {
            std::packaged_task<void()> job;
            {
                std::unique_lock lock(s->mutex);
                s->changed.wait(lock, [&] { return s->stop || !s->jobs.empty(); });
                if (s->stop && s->jobs.empty())
                    return;
                job = std::move(s->jobs.front());
                s->jobs.pop_front();
            }
            job();
        }
    });
}
SerialExecutor::~SerialExecutor() {
    {
        std::lock_guard lock(state_->mutex);
        state_->stop = true;
    }
    state_->changed.notify_all();
    state_->thread.join();
}
std::future<void> SerialExecutor::submit(std::function<void()> fn) {
    std::packaged_task<void()> job(std::move(fn));
    auto f = job.get_future();
    {
        std::lock_guard lock(state_->mutex);
        if (state_->stop)
            throw std::runtime_error("executor closed");
        state_->jobs.push_back(std::move(job));
    }
    state_->changed.notify_one();
    return f;
}
static double normalize(double angle) { return angle - 2 * M_PI * std::floor((angle + M_PI) / (2 * M_PI)); }
static std::array<double, 4> roi_box(const Roi &r) {
    return {r.cx - r.side / 2, r.cy - r.side / 2, r.cx + r.side / 2, r.cy + r.side / 2};
}
template <class T> static double overlap(const std::array<T, 4> &a, const std::array<T, 4> &b) {
    double area = std::max(0., double(std::min(a[2], b[2]) - std::max(a[0], b[0]))) *
                  std::max(0., double(std::min(a[3], b[3]) - std::max(a[1], b[1])));
    double aa = std::max(0., double(a[2] - a[0])) * std::max(0., double(a[3] - a[1]));
    double bb = std::max(0., double(b[2] - b[0])) * std::max(0., double(b[3] - b[1]));
    return area / std::max(1e-9, aa + bb - area);
}
HandPipeline::Crop::Crop(int s) : size(s), crop(s * s * 3), rgb(s * s * 3), tensor(s * s * 3) {}
HandPipeline::HandPipeline(const std::filesystem::path &root, const WorkerConfig &cfg)
    : api_(root / "build/libhand_ort.so"), config_(cfg), batch_tensor_(2 * 224 * 224 * 3),
      last_detection_(-cfg.recheck_interval), palm_raw_(2016 * 18), palm_scores_(2016) {
    for (auto [grid, repeats] : {std::pair{24, 2}, std::pair{12, 6}})
        for (int y = 0; y < grid; ++y)
            for (int x = 0; x < grid; ++x)
                for (int i = 0; i < repeats; ++i)
                    anchors_.push_back({float((x + .5) / grid), float((y + .5) / grid)});
    for (int i = 0; i < 4; ++i) {
        single_out_[i].resize(i == 0 || i == 3 ? 63 : 1);
        batch_out_[i].resize(i == 0 || i == 3 ? 126 : 2);
    }
    try {
        auto create = [&](const char *file) {
            auto p = std::filesystem::path(cfg.models) / file;
            void *h = api_.create(p.c_str(), cfg.threads, 1, cfg.affinity.c_str());
            if (!h)
                throw std::runtime_error(api_.error());
            return h;
        };
        palm_ = create("hand_detector.onnx");
        landmark_ = create("hand_landmarks_detector.onnx");
        if (cfg.landmark_batch && cfg.landmark_overlap)
            batch_ = create("hand_landmarks_detector_batch2.onnx");
    } catch (...) {
        if (batch_)
            api_.destroy(batch_);
        if (landmark_)
            api_.destroy(landmark_);
        if (palm_)
            api_.destroy(palm_);
        throw;
    }
}
HandPipeline::~HandPipeline() {
    if (batch_)
        api_.destroy(batch_);
    if (landmark_)
        api_.destroy(landmark_);
    if (palm_)
        api_.destroy(palm_);
}
Json HandPipeline::binding() const { return Json::parse(api_.affinity(palm_)); }
void HandPipeline::warmup() {
    std::vector<float *> palm_outputs{palm_raw_.data(), palm_scores_.data()}, single, batch;
    for (auto &v : single_out_)
        single.push_back(v.data());
    for (auto &v : batch_out_)
        batch.push_back(v.data());
    for (int i = 0; i < 6; ++i) {
        run(palm_, palm_crop_.tensor, palm_outputs, {2016 * 18, 2016});
        run(landmark_, left_crop_.tensor, single, {63, 1, 1, 63});
        if (batch_)
            run(batch_, batch_tensor_, batch, {126, 2, 2, 126});
    }
}
void HandPipeline::crop(const cv::Mat &frame, const Roi &r, Crop &scratch, int border) {
    double co = std::cos(r.angle), si = std::sin(r.angle), scale = r.side / scratch.size;
    float inverse[] = {float(co * scale), float(-si * scale), float(r.cx - (co - si) * r.side / 2),
                       float(si * scale), float(co * scale),  float(r.cy - (si + co) * r.side / 2)};
    if (api_.crop(frame.data, frame.cols, frame.rows, frame.step, inverse, scratch.size, border,
                  scratch.crop.data(), scratch.rgb.data(), scratch.tensor.data()))
        throw std::runtime_error(api_.crop_error());
}
void HandPipeline::run(void *h, std::vector<float> &input, std::vector<float *> &out,
                       const std::vector<size_t> &sizes) {
    if (api_.run_copy(h, input.data(), input.size(), out.data(), sizes.data(), out.size()))
        throw std::runtime_error(api_.error());
    if (observe_output) {
        std::string kind = h == palm_ ? "palm" : h == batch_ ? "batch" : "landmark";
        for (size_t i = 0; i < out.size(); ++i)
            observe_output(kind + "-out" + std::to_string(i), std::vector<float>(out[i], out[i] + sizes[i]));
    }
}
static float pairwise_sum(const std::vector<float> &values, size_t first, size_t n) {
    if (n < 8) {
        float sum = -0.f;
        for (size_t i = 0; i < n; ++i)
            sum += values[first + i];
        return sum;
    }
    if (n <= 128) {
        float r[8];
        for (int j = 0; j < 8; ++j)
            r[j] = values[first + j];
        size_t i = 8;
        for (; i + 7 < n; i += 8)
            for (int j = 0; j < 8; ++j)
                r[j] += values[first + i + j];
        float sum = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; ++i)
            sum += values[first + i];
        return sum;
    }
    size_t half = n / 2;
    half -= half % 8;
    return pairwise_sum(values, first, half) + pairwise_sum(values, first + half, n - half);
}
std::vector<Roi> HandPipeline::decode_palms(const cv::Mat &frame) const {
    struct Candidate {
        float score;
        int anchor;
        std::array<float, 18> decoded;
    };
    std::vector<Candidate> candidates;
    float side = std::max(frame.cols, frame.rows);
    for (int i = 0; i < 2016; ++i) {
        float score = 1.f / (1.f + std::exp(-std::clamp(palm_scores_[i], -80.f, 80.f)));
        if (score < config_.detection_confidence)
            continue;
        const auto *raw = palm_raw_.data() + i * 18;
        const auto a = anchors_[i];
        float cx = (raw[0] / 192.f + a[0]) * side;
        float cy = (raw[1] / 192.f + a[1]) * side;
        cx = float(cx + double((frame.cols - side) / 2));
        cy = float(cy + double((frame.rows - side) / 2));
        float w = raw[2] * (side / 192.f), h = raw[3] * (side / 192.f);
        Candidate c{score, i, {}};
        c.decoded[0] = cx - w * .5f;
        c.decoded[1] = cy - h * .5f;
        c.decoded[2] = cx + w * .5f;
        c.decoded[3] = cy + h * .5f;
        for (int k = 0; k < 7; ++k) {
            c.decoded[4 + 2 * k] =
                float((raw[4 + 2 * k] / 192.f + a[0]) * side + double((frame.cols - side) / 2));
            c.decoded[5 + 2 * k] =
                float((raw[5 + 2 * k] / 192.f + a[1]) * side + double((frame.rows - side) / 2));
        }
        candidates.push_back(c);
    }
    std::stable_sort(candidates.begin(), candidates.end(),
                     [](const auto &a, const auto &b) { return a.score > b.score; });
    std::vector<Roi> result;
    const size_t candidate_limit = size_t(config_.max_hands * 2);
    while (!candidates.empty() && result.size() < candidate_limit) {
        const auto seed = candidates.front();
        std::array<float, 4> sb{seed.decoded[0], seed.decoded[1], seed.decoded[2], seed.decoded[3]};
        std::array<float, 18> merged{};
        float sum = 0;
        std::vector<float> weights;
        std::vector<Candidate> keep;
        for (size_t i = 0; i < candidates.size(); ++i) {
            auto &c = candidates[i];
            std::array<float, 4> box{c.decoded[0], c.decoded[1], c.decoded[2], c.decoded[3]};
            if (i == 0 || overlap(sb, box) > config_.nms_iou) {
                weights.push_back(c.score);
                for (int k = 0; k < 18; ++k)
                    merged[k] += c.decoded[k] * c.score;
            } else
                keep.push_back(c);
        }
        sum = pairwise_sum(weights, 0, weights.size());
        for (float &x : merged)
            x /= sum;
        float width = merged[2] - merged[0], height = merged[3] - merged[1];
        float cx = (merged[0] + merged[2]) * .5f, cy = (merged[1] + merged[3]) * .5f;
        float dx = merged[8] - merged[4], dy = merged[9] - merged[5];
        double angle = normalize(M_PI / 2 - std::atan2(-double(dy), double(dx)));
        cx += (height * .5f) * float(std::sin(angle));
        cy -= (height * .5f) * float(std::cos(angle));
        result.push_back({cx, cy, float(std::max(width, height) * 2.6f), angle});
        candidates.swap(keep);
    }
    return result;
}
Roi HandPipeline::next_roi(const std::array<cv::Point3f, 21> &p) {
    float fx = (p[5].x + p[13].x) * .25f + p[9].x * .5f, fy = (p[5].y + p[13].y) * .25f + p[9].y * .5f;
    float vx = fx - p[0].x, vy = fy - p[0].y;
    double angle = normalize(M_PI / 2 - std::atan2(-double(vy), double(vx)));
    float co = std::cos(angle), si = std::sin(angle);
    constexpr int partial[] = {0, 1, 2, 3, 5, 6, 9, 10, 13, 14, 17, 18};
    float minx = INFINITY, miny = INFINITY, maxx = -INFINITY, maxy = -INFINITY;
    for (int i : partial) {
        minx = std::min(minx, p[i].x);
        miny = std::min(miny, p[i].y);
        maxx = std::max(maxx, p[i].x);
        maxy = std::max(maxy, p[i].y);
    }
    float ox = (minx + maxx) * .5f, oy = (miny + maxy) * .5f;
    minx = miny = INFINITY;
    maxx = maxy = -INFINITY;
    for (int i : partial) {
        float x = p[i].x - ox, y = p[i].y - oy;
        float rx = std::fma(y, si, x * co), ry = std::fma(y, co, -x * si);
        minx = std::min(minx, rx);
        miny = std::min(miny, ry);
        maxx = std::max(maxx, rx);
        maxy = std::max(maxy, ry);
    }
    float mx = (minx + maxx) * .5f, my = (miny + maxy) * .5f;
    float cx = (mx * co - my * si) + ox, cy = (mx * si + my * co) + oy;
    float w = maxx - minx, h = maxy - miny;
    cx += (h * .1f) * float(std::sin(angle));
    cy -= (h * .1f) * float(std::cos(angle));
    return {cx, cy, float(std::max(w, h) * 2.f), angle};
}
bool HandPipeline::decode_landmark(const Roi &r, const std::array<std::vector<float>, 4> &out, size_t index,
                                   HandResult &hand) const {
    hand.presence = out[1][index];
    if (!std::isfinite(hand.presence) || hand.presence < config_.presence_confidence)
        return false;
    float co = std::cos(r.angle), si = std::sin(r.angle);
    float side = float(r.side), zscale = float(r.side / (224 * .4));
    for (int i = 0; i < 21; ++i) {
        size_t offset = index * 63 + i * 3;
        float x = out[0][offset] / 224.f - .5f, y = out[0][offset + 1] / 224.f - .5f;
        // A float32 store is intentional: NumPy materializes the projected array
        // before promoting it for the float64 ROI-center addition.
        volatile float px = (x * co - y * si) * side, py = (x * si + y * co) * side;
        hand.points[i] = {float(double(px) + r.cx), float(double(py) + r.cy), out[0][offset + 2] * zscale};
        if (!std::isfinite(hand.points[i].x) || !std::isfinite(hand.points[i].y) ||
            !std::isfinite(hand.points[i].z))
            return false;
        float wx = out[3][offset], wy = out[3][offset + 1];
        hand.world[i] = {wx * co - wy * si, wx * si + wy * co, out[3][offset + 2]};
    }
    hand.handedness = out[2][index];
    if (!std::isfinite(hand.handedness))
        return false;
    hand.label = hand.handedness >= .5f ? "Right" : "Left";
    hand.handedness_score = std::max(hand.handedness, 1.f - hand.handedness);
    hand.roi = r;
    return true;
}
std::vector<HandResult> HandPipeline::process(const cv::Mat &frame, HandStats &stats, bool collect_timing) {
    const auto wall_now = [collect_timing] { return collect_timing ? seconds() : 0.; };
    const auto cpu_now = [collect_timing] { return collect_timing ? thread_seconds() : 0.; };
    stats = {};
    double begin = wall_now();
    auto rois = config_.tracking ? rois_ : std::vector<Roi>{};
    const bool had_two_tracks = rois.size() >= size_t(config_.max_hands);
    const bool palm = rois.size() < size_t(config_.max_hands) &&
                      frame_index_ - last_detection_ >= config_.recheck_interval;
    auto run_timed = [&](void *model, std::vector<float> &input, std::vector<float *> &out,
                         const std::vector<size_t> &sizes) {
        double cpu = cpu_now(), t = wall_now();
        run(model, input, out, sizes);
        stats.ep_caller_cpu_ms += (cpu_now() - cpu) * 1000;
        return (wall_now() - t) * 1000;
    };
    std::vector<Roi> detected;
    bool palm_ran = false;
    auto run_palm = [&] {
        palm_ran = true;
        last_detection_ = frame_index_;
        double t = wall_now();
        crop(frame, {frame.cols / 2., frame.rows / 2., double(std::max(frame.cols, frame.rows)), 0},
             palm_crop_, cv::BORDER_CONSTANT);
        stats.preprocess_ms += (wall_now() - t) * 1000;
        if (observe_tensor)
            observe_tensor("palm", palm_crop_.tensor);
        std::vector<float *> outputs{palm_raw_.data(), palm_scores_.data()};
        stats.palm_ms += run_timed(palm_, palm_crop_.tensor, outputs, {2016 * 18, 2016});
        t = wall_now();
        detected = decode_palms(frame);
        for (const auto &r : detected) {
            if (rois.size() >= size_t(config_.max_hands))
                break;
            double maximum = 0;
            for (const auto &tracked : rois)
                maximum = std::max(maximum, overlap(roi_box(r), roi_box(tracked)));
            if (rois.empty() || maximum <= config_.association_iou)
                rois.push_back(r);
        }
        stats.postprocess_ms += (wall_now() - t) * 1000;
    };
    if (palm)
        run_palm();
    std::vector<Roi> selected;
    for (auto r : rois)
        if (r.side >= 2 && std::isfinite(r.cx) && std::isfinite(r.cy) && std::isfinite(r.side) &&
            std::isfinite(r.angle))
            selected.push_back(r);
    if (selected.size() > size_t(config_.max_hands))
        selected.resize(config_.max_hands);
    stats.landmark_runs = selected.size();
    std::vector<HandResult> hands;
    std::vector<Roi> next;
    auto accept = [&](const Roi &r, const auto &outputs, size_t index) {
        double t = wall_now();
        HandResult h;
        if (decode_landmark(r, outputs, index, h)) {
            hand_tracking::merge_hand(h, next_roi(h.points), config_.max_hands, hands, next);
        }
        stats.postprocess_ms += (wall_now() - t) * 1000;
    };
    if (selected.size() == 2 && batch_) {
        double t = wall_now();
        double cpu0 = 0, cpu1 = 0, wall0 = 0, wall1 = 0;
        auto future = crop_executor_.submit([&] {
            double cpu = cpu_now(), t0 = wall_now();
            crop(frame, selected[1], right_crop_, cv::BORDER_REPLICATE);
            wall1 = (wall_now() - t0) * 1000;
            cpu1 = (cpu_now() - cpu) * 1000;
        });
        std::exception_ptr error;
        try {
            double cpu = cpu_now(), t0 = wall_now();
            crop(frame, selected[0], left_crop_, cv::BORDER_REPLICATE);
            wall0 = (wall_now() - t0) * 1000;
            cpu0 = (cpu_now() - cpu) * 1000;
        } catch (...) {
            error = std::current_exception();
        }
        try {
            future.get();
        } catch (...) {
            if (!error)
                error = std::current_exception();
        }
        if (error)
            std::rethrow_exception(error);
        stats.landmark_prepare_ms = wall0 + wall1;
        stats.landmark_prepare_cpu_ms = cpu0 + cpu1;
        stats.landmark_prepare_wait_ms = (wall_now() - t) * 1000;
        stats.preprocess_ms += wall0 + wall1;
        std::copy(left_crop_.tensor.begin(), left_crop_.tensor.end(), batch_tensor_.begin());
        std::copy(right_crop_.tensor.begin(), right_crop_.tensor.end(),
                  batch_tensor_.begin() + left_crop_.tensor.size());
        if (observe_tensor)
            observe_tensor("batch", batch_tensor_);
        std::vector<float *> outputs;
        for (auto &v : batch_out_)
            outputs.push_back(v.data());
        stats.landmark_ms = run_timed(batch_, batch_tensor_, outputs, {126, 2, 2, 126});
        accept(selected[0], batch_out_, 0);
        accept(selected[1], batch_out_, 1);
    } else
        for (size_t i = 0; i < selected.size(); ++i) {
            double cpu = cpu_now(), t = wall_now();
            crop(frame, selected[i], left_crop_, cv::BORDER_REPLICATE);
            stats.landmark_prepare_ms += (wall_now() - t) * 1000;
            stats.landmark_prepare_cpu_ms += (cpu_now() - cpu) * 1000;
            stats.preprocess_ms += (wall_now() - t) * 1000;
            if (observe_tensor)
                observe_tensor("landmark", left_crop_.tensor);
            std::vector<float *> outputs;
            for (auto &v : single_out_)
                outputs.push_back(v.data());
            stats.landmark_ms += run_timed(landmark_, left_crop_.tensor, outputs, {63, 1, 1, 63});
            accept(selected[i], single_out_, 0);
        }
    if (hands.size() < size_t(config_.max_hands) && (palm_ran || had_two_tracks)) {
        if (!palm_ran)
            run_palm();

        for (const auto &candidate : detected) {
            if (hands.size() >= size_t(config_.max_hands))
                break;
            const bool already_processed =
                std::any_of(selected.begin(), selected.end(), [&](const Roi &used) {
                    return candidate.cx == used.cx && candidate.cy == used.cy && candidate.side == used.side &&
                           candidate.angle == used.angle;
                });
            if (already_processed || candidate.side < 2 || !std::isfinite(candidate.cx) ||
                !std::isfinite(candidate.cy) || !std::isfinite(candidate.side) ||
                !std::isfinite(candidate.angle))
                continue;

            double cpu = cpu_now(), t = wall_now();
            crop(frame, candidate, left_crop_, cv::BORDER_REPLICATE);
            const double prepare_ms = (wall_now() - t) * 1000;
            stats.landmark_prepare_ms += prepare_ms;
            stats.landmark_prepare_cpu_ms += (cpu_now() - cpu) * 1000;
            stats.preprocess_ms += prepare_ms;
            if (observe_tensor)
                observe_tensor("landmark", left_crop_.tensor);
            std::vector<float *> outputs;
            for (auto &v : single_out_)
                outputs.push_back(v.data());
            stats.landmark_ms += run_timed(landmark_, left_crop_.tensor, outputs, {63, 1, 1, 63});
            ++stats.landmark_runs;

            const double postprocess_start = wall_now();
            HandResult hand;
            if (decode_landmark(candidate, single_out_, 0, hand))
                hand_tracking::merge_hand(hand, next_roi(hand.points), config_.max_hands, hands, next);
            stats.postprocess_ms += (wall_now() - postprocess_start) * 1000;
        }
    }
    stats.palm_runs = palm_ran;
    rois_ = std::move(next);
    ++frame_index_;
    stats.pipeline_ms = (wall_now() - begin) * 1000;
    return hands;
}
Json HandStats::json() const {
    return {{"pipeline_ms", pipeline_ms},
            {"palm_ms", palm_ms},
            {"landmark_ms", landmark_ms},
            {"palm_runs", palm_runs},
            {"landmark_runs", landmark_runs},
            {"preprocess_ms", preprocess_ms},
            {"postprocess_ms", postprocess_ms},
            {"ep_wall_ms", palm_ms + landmark_ms},
            {"landmark_prepare_ms", landmark_prepare_ms},
            {"landmark_prepare_cpu_ms", landmark_prepare_cpu_ms},
            {"landmark_prepare_wait_ms", landmark_prepare_wait_ms},
            {"landmark_ep_ms", landmark_ms},
            {"ep_caller_cpu_ms", ep_caller_cpu_ms},
            {"ep_queue_wait_ms", ep_queue_wait_ms},
            {"ep_result_wait_ms", ep_result_wait_ms},
            {"ep_handoff_ms", ep_handoff_ms},
            {"cpu_ep_overlap_ms", cpu_ep_overlap_ms}};
}
Json hand_json(const HandResult &h) {
    Json points = Json::array(), world = Json::array();
    for (int i = 0; i < 21; ++i) {
        points.push_back({h.points[i].x, h.points[i].y, h.points[i].z});
        world.push_back({h.world[i].x, h.world[i].y, h.world[i].z});
    }
    return {{"points", points},
            {"world", world},
            {"presence", h.presence},
            {"label", h.label},
            {"handedness_score", h.handedness_score},
            {"roi", {h.roi.cx, h.roi.cy, h.roi.side, h.roi.angle}}};
}
void draw_hands(cv::Mat &image, const std::vector<HandResult> &hands, double scale) {
    constexpr std::pair<int, int> edges[] = {{0, 1},   {1, 2},   {2, 3},   {3, 4},   {0, 5},   {5, 6},
                                             {6, 7},   {7, 8},   {5, 9},   {9, 10},  {10, 11}, {11, 12},
                                             {9, 13},  {13, 14}, {14, 15}, {15, 16}, {13, 17}, {17, 18},
                                             {18, 19}, {19, 20}, {0, 17}};
    for (const auto &h : hands) {
        cv::Point p[21];
        for (int i = 0; i < 21; ++i)
            p[i] = {int(std::nearbyint(float(h.points[i].x * float(scale)))),
                    int(std::nearbyint(float(h.points[i].y * float(scale))))};
        for (auto [a, b] : edges)
            cv::line(image, p[a], p[b], {0, 220, 255}, 2, cv::LINE_AA);
        for (int i = 0; i < 21; ++i)
            cv::circle(image, p[i], 4,
                       (i == 4 || i == 8 || i == 12 || i == 16 || i == 20) ? cv::Scalar(30, 30, 255)
                                                                           : cv::Scalar(40, 240, 40),
                       -1);
        int x = image.cols, y = image.rows;
        for (const auto &q : p) {
            x = std::min(x, q.x);
            y = std::min(y, q.y);
        }
        cv::putText(image, h.label + " " + cv::format("%.2f", h.presence),
                    {std::max(0, x), std::max(30, y - 10)}, cv::FONT_HERSHEY_SIMPLEX, .8, {20, 240, 20}, 2);
    }
}
} // namespace cppall
