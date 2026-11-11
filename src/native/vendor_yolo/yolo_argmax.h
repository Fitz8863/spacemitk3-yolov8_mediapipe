#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#if defined(__riscv_vector)
#include <riscv_vector.h>
#endif

namespace yolo_detail {
// Input layout is [1,4+classes,predictions]. Ascending class order and a strict
// greater-than comparison retain the first class when scores tie. Keep the
// maxima in vector registers across classes instead of round-tripping the two
// work arrays for every class. The scalar path has identical output semantics.
inline void channel_major_argmax(const float* values, std::size_t predictions,
                                  int classes, float* best_scores, int* best_classes) {
#if defined(__riscv_vector)
    for (std::size_t base = 0; base < predictions;) {
        const std::size_t vl = __riscv_vsetvl_e32m8(predictions - base);
        vfloat32m8_t maximum = __riscv_vfmv_v_f_f32m8(
            -std::numeric_limits<float>::infinity(), vl);
        vint32m8_t index = __riscv_vmv_v_x_i32m8(-1, vl);
        for (int c = 0; c < classes; ++c) {
            const vfloat32m8_t scores = __riscv_vle32_v_f32m8(
                values + (4 + c) * predictions + base, vl);
            vbool4_t update = __riscv_vmfgt_vv_f32m8_b4(scores, maximum, vl);
#if !defined(__FINITE_MATH_ONLY__) || !__FINITE_MATH_ONLY__
            // Match std::isfinite when finite-math assumptions are disabled.
            // Under the existing product fast-math flags that check is elided
            // by the original compiler too; preserve its existing behavior.
            const vbool4_t finite = __riscv_vmfle_vf_f32m8_b4(
                __riscv_vfabs_v_f32m8(scores, vl), std::numeric_limits<float>::max(), vl);
            update = __riscv_vmand_mm_b4(update, finite, vl);
#endif
            maximum = __riscv_vmerge_vvm_f32m8(maximum, scores, update, vl);
            index = __riscv_vmerge_vxm_i32m8(index, c, update, vl);
        }
        __riscv_vse32_v_f32m8(best_scores + base, maximum, vl);
        __riscv_vse32_v_i32m8(best_classes + base, index, vl);
        base += vl;
    }
#else
    std::fill(best_scores, best_scores + predictions,
              -std::numeric_limits<float>::infinity());
    std::fill(best_classes, best_classes + predictions, -1);
    constexpr std::size_t block_size = 256;
    for (std::size_t base = 0; base < predictions; base += block_size) {
        const std::size_t end = std::min(base + block_size, predictions);
        for (int c = 0; c < classes; ++c) {
            const float* scores = values + (4 + c) * predictions;
            for (std::size_t p = base; p < end; ++p) {
                const float score = scores[p];
                if (std::isfinite(score) && score > best_scores[p]) {
                    best_scores[p] = score;
                    best_classes[p] = c;
                }
            }
        }
    }
#endif
}
}
