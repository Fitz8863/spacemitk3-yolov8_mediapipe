#pragma once

#include "hand_pipeline.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <utility>
#include <vector>

namespace cppall::hand_tracking {

inline bool duplicate_hands(const HandResult &a, const HandResult &b) {
    float min_ax = INFINITY, min_ay = INFINITY, max_ax = -INFINITY, max_ay = -INFINITY;
    float min_bx = INFINITY, min_by = INFINITY, max_bx = -INFINITY, max_by = -INFINITY;
    for (int i = 0; i < 21; ++i) {
        const auto &point_a = a.points[i];
        const auto &point_b = b.points[i];
        if (!std::isfinite(point_a.x) || !std::isfinite(point_a.y) ||
            !std::isfinite(point_b.x) || !std::isfinite(point_b.y))
            return false;
        min_ax = std::min(min_ax, point_a.x);
        min_ay = std::min(min_ay, point_a.y);
        max_ax = std::max(max_ax, point_a.x);
        max_ay = std::max(max_ay, point_a.y);
        min_bx = std::min(min_bx, point_b.x);
        min_by = std::min(min_by, point_b.y);
        max_bx = std::max(max_bx, point_b.x);
        max_by = std::max(max_by, point_b.y);
    }

    const float intersection_width = std::max(0.f, std::min(max_ax, max_bx) - std::max(min_ax, min_bx));
    const float intersection_height = std::max(0.f, std::min(max_ay, max_by) - std::max(min_ay, min_by));
    const float intersection = intersection_width * intersection_height;
    const float area_a = (max_ax - min_ax) * (max_ay - min_ay);
    const float area_b = (max_bx - min_bx) * (max_by - min_by);
    const float union_area = area_a + area_b - intersection;
    if (union_area <= 0 || intersection / union_area <= .2f)
        return false;

    constexpr std::array<std::pair<int, int>, 3> palm_edges = {{{0, 5}, {5, 17}, {17, 0}}};
    auto palm_span = [&](const HandResult &hand) {
        float span = 0;
        for (const auto &[first, second] : palm_edges) {
            const float dx = hand.points[first].x - hand.points[second].x;
            const float dy = hand.points[first].y - hand.points[second].y;
            span = std::max(span, std::hypot(dx, dy));
        }
        return span;
    };
    const float tolerance = .2f * std::max(palm_span(a), palm_span(b));
    if (!std::isfinite(tolerance) || tolerance <= 0)
        return false;

    int matching_points = 0;
    for (int i = 0; i < 21; ++i) {
        const float dx = a.points[i].x - b.points[i].x;
        const float dy = a.points[i].y - b.points[i].y;
        matching_points += std::hypot(dx, dy) <= tolerance;
    }
    return matching_points >= 10;
}

inline void merge_hand(const HandResult &candidate, const Roi &next_roi, std::size_t maximum,
                       std::vector<HandResult> &hands, std::vector<Roi> &next_rois) {
    for (std::size_t i = 0; i < hands.size(); ++i) {
        if (!duplicate_hands(candidate, hands[i]))
            continue;
        if (candidate.presence > hands[i].presence) {
            hands[i] = candidate;
            next_rois[i] = next_roi;
        }
        return;
    }
    if (hands.size() >= maximum)
        return;
    hands.push_back(candidate);
    next_rois.push_back(next_roi);
}

} // namespace cppall::hand_tracking
