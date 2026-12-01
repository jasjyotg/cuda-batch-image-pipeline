// Copyright 2026 The CUDA Batch Image Pipeline Authors.

#include "cpu_pipeline.h"

#include <cmath>
#include <cstdint>
#include <vector>

#include "pipeline_math.h"

namespace capstone {

std::vector<float> BuildGaussianWeights(float sigma) {
  int radius = static_cast<int>(std::ceil(3.0f * sigma));
  if (radius < 1) radius = 1;
  if (radius > kMaxBlurRadius) radius = kMaxBlurRadius;
  std::vector<double> taps(2 * radius + 1);
  double sum = 0.0;
  for (int i = -radius; i <= radius; ++i) {
    const double tap = std::exp(-(i * i) / (2.0 * sigma * sigma));
    taps[i + radius] = tap;
    sum += tap;
  }
  std::vector<float> weights(taps.size());
  for (size_t i = 0; i < taps.size(); ++i) {
    weights[i] = static_cast<float>(taps[i] / sum);
  }
  return weights;
}

void RunCpuPipeline(const RgbImage& input, const std::vector<float>& weights,
                    StageImages* result) {
  const int width = input.width;
  const int height = input.height;
  const int64_t count = input.PixelCount();
  const int radius = static_cast<int>(weights.size() / 2);

  // Stage 1: grayscale + histogram.
  std::vector<uint8_t> gray(count);
  uint32_t histogram[kHistogramBins] = {0};
  for (int64_t i = 0; i < count; ++i) {
    const uint8_t* rgb = &input.pixels[3 * i];
    gray[i] = LumaFromRgb(rgb[0], rgb[1], rgb[2]);
    ++histogram[gray[i]];
  }

  // Stage 2: cumulative histogram -> lookup table -> equalized image.
  uint32_t cdf[kHistogramBins];
  uint32_t running = 0;
  uint32_t cdf_min = 0;
  for (int bin = 0; bin < kHistogramBins; ++bin) {
    running += histogram[bin];
    cdf[bin] = running;
    if (cdf_min == 0 && running > 0) cdf_min = running;
  }
  const uint32_t total = running;
  uint8_t lut[kHistogramBins];
  for (int bin = 0; bin < kHistogramBins; ++bin) {
    lut[bin] = EqualizedLevel(cdf[bin], cdf_min, total, bin);
  }
  result->equalized.Resize(width, height);
  std::vector<uint8_t>& equalized = result->equalized.pixels;
  for (int64_t i = 0; i < count; ++i) equalized[i] = lut[gray[i]];

  // Stage 3: separable Gaussian blur, rows into a float buffer, then columns.
  std::vector<float> row_pass(count);
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      float sum = 0.0f;
      for (int k = -radius; k <= radius; ++k) {
        const int sx = ClampIndex(x + k, 0, width - 1);
        sum += weights[k + radius] *
               static_cast<float>(equalized[static_cast<int64_t>(y) * width +
                                            sx]);
      }
      row_pass[static_cast<int64_t>(y) * width + x] = sum;
    }
  }
  result->blurred.Resize(width, height);
  std::vector<uint8_t>& blurred = result->blurred.pixels;
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      float sum = 0.0f;
      for (int k = -radius; k <= radius; ++k) {
        const int sy = ClampIndex(y + k, 0, height - 1);
        sum += weights[k + radius] *
               row_pass[static_cast<int64_t>(sy) * width + x];
      }
      blurred[static_cast<int64_t>(y) * width + x] = RoundToByte(sum);
    }
  }

  // Stage 4: Sobel gradient magnitude.
  result->edges.Resize(width, height);
  std::vector<uint8_t>& edges = result->edges.pixels;
  auto at = [&](int x, int y) -> int {
    x = ClampIndex(x, 0, width - 1);
    y = ClampIndex(y, 0, height - 1);
    return blurred[static_cast<int64_t>(y) * width + x];
  };
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      edges[static_cast<int64_t>(y) * width + x] = SobelMagnitude(
          at(x - 1, y - 1), at(x, y - 1), at(x + 1, y - 1), at(x - 1, y),
          at(x + 1, y), at(x - 1, y + 1), at(x, y + 1), at(x + 1, y + 1));
    }
  }
}

}  // namespace capstone
