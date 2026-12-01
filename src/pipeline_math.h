// Copyright 2026 The CUDA Batch Image Pipeline Authors.
//
// Per-pixel math shared by the CUDA kernels and the CPU reference.
//
// Every formula that decides an output pixel value lives here, compiled once
// for the host and once for the device. Because both sides run the same code
// (and the build disables fused multiply-add on both compilers), the GPU
// results can be checked bit-for-bit against the CPU reference.

#ifndef SRC_PIPELINE_MATH_H_
#define SRC_PIPELINE_MATH_H_

#include <cmath>
#include <cstdint>

#ifdef __CUDACC__
#define CAPSTONE_HOST_DEVICE __host__ __device__
#else
#define CAPSTONE_HOST_DEVICE
#endif

namespace capstone {

// Number of intensity levels in an 8-bit image (and histogram bins).
constexpr int kHistogramBins = 256;

// Largest Gaussian radius the tiled kernels can hold in shared memory.
// radius = ceil(3 * sigma), so sigma may be at most 5.33.
constexpr int kMaxBlurRadius = 16;

// Integer ITU-R BT.601 luma: (0.299 R + 0.587 G + 0.114 B), scaled by 256 and
// rounded. The weights 77 + 150 + 29 sum to 256, so the result is in [0, 255].
CAPSTONE_HOST_DEVICE inline uint8_t LumaFromRgb(uint8_t r, uint8_t g,
                                                uint8_t b) {
  const uint32_t weighted = 77u * r + 150u * g + 29u * b + 128u;
  return static_cast<uint8_t>(weighted >> 8);
}

// Classic histogram-equalization mapping for one bin.
//   cdf      inclusive cumulative histogram at this bin
//   cdf_min  smallest non-zero cdf value (count of the darkest used level)
//   total    number of pixels in the image
// Integer arithmetic keeps the CPU and GPU answers identical.
CAPSTONE_HOST_DEVICE inline uint8_t EqualizedLevel(uint32_t cdf,
                                                   uint32_t cdf_min,
                                                   uint32_t total, int bin) {
  if (total == cdf_min) {
    // Every pixel has the same level: equalization is undefined, keep it.
    return static_cast<uint8_t>(bin);
  }
  if (cdf < cdf_min) {
    // Unused levels darker than the darkest pixel.
    return 0;
  }
  const uint64_t numerator = static_cast<uint64_t>(cdf - cdf_min) * 255u;
  const uint64_t denominator = total - cdf_min;
  return static_cast<uint8_t>((numerator + denominator / 2) / denominator);
}

// Rounds a filtered value to the nearest 8-bit level, saturating at 0 / 255.
CAPSTONE_HOST_DEVICE inline uint8_t RoundToByte(float value) {
  float rounded = value + 0.5f;
  if (rounded < 0.0f) rounded = 0.0f;
  if (rounded > 255.0f) rounded = 255.0f;
  return static_cast<uint8_t>(rounded);
}

// Sobel gradient magnitude from a 3x3 neighbourhood (pXY = row X, column Y).
// The centre pixel p11 has zero weight in both Sobel masks, so it is omitted.
// gx * gx + gy * gy <= 2,080,800 < 2^24, so the float conversion is exact and
// sqrtf (correctly rounded on host and device) gives identical results.
CAPSTONE_HOST_DEVICE inline uint8_t SobelMagnitude(int p00, int p01, int p02,
                                                   int p10, int p12, int p20,
                                                   int p21, int p22) {
  const int gx = (p02 + 2 * p12 + p22) - (p00 + 2 * p10 + p20);
  const int gy = (p20 + 2 * p21 + p22) - (p00 + 2 * p01 + p02);
  float magnitude = sqrtf(static_cast<float>(gx * gx + gy * gy));
  if (magnitude > 255.0f) magnitude = 255.0f;
  return static_cast<uint8_t>(magnitude);
}

// Clamp-to-edge border handling used by every neighbourhood operation.
CAPSTONE_HOST_DEVICE inline int ClampIndex(int value, int low, int high) {
  return value < low ? low : (value > high ? high : value);
}

}  // namespace capstone

#endif  // SRC_PIPELINE_MATH_H_
