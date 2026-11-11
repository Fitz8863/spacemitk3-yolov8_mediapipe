// Keep the same OpenCV sampling and float32 rounding as CropBuffer.sample.
// One ctypes call releases Python's GIL for the entire preprocessing sequence.
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <string>

namespace {
thread_local std::string crop_error;
}

extern "C" {
const char* hm_crop_error() { return crop_error.c_str(); }

int hm_crop(const uint8_t* frame, int width, int height, size_t row_stride,
            const float* inverse, int size, int border,
            uint8_t* crop, uint8_t* rgb, float* tensor) {
    try {
        if (!frame || !inverse || !crop || !rgb || !tensor ||
            width <= 0 || height <= 0 || size <= 0 ||
            row_stride < static_cast<size_t>(width) * 3) {
            crop_error = "Invalid crop input or output buffer";
            return -1;
        }
        cv::Mat source(height, width, CV_8UC3, const_cast<uint8_t*>(frame), row_stride);
        cv::Mat transform(2, 3, CV_32F, const_cast<float*>(inverse));
        cv::Mat cropped(size, size, CV_8UC3, crop);
        cv::Mat colored(size, size, CV_8UC3, rgb);
        cv::warpAffine(source, cropped, transform, cv::Size(size, size),
                       cv::INTER_LINEAR | cv::WARP_INVERSE_MAP, border);
        cv::cvtColor(cropped, colored, cv::COLOR_BGR2RGB);
        // Converting uint8 to float32 is exact. Multiplication is performed
        // once with the same float32 scale used by NumPy, without fast-math.
        constexpr float scale = 1.0f / 255.0f;
        const size_t values = static_cast<size_t>(size) * size * 3;
        for (size_t i = 0; i < values; ++i)
            tensor[i] = static_cast<float>(rgb[i]) * scale;
        return 0;
    } catch (const std::exception& error) {
        crop_error = error.what();
        return -1;
    }
}
}
