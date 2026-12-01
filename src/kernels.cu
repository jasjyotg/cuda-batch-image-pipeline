// Copyright 2026 The CUDA Batch Image Pipeline Authors.
//
// CUDA kernels for the four pipeline stages.
//
// GPU techniques used here:
//   * shared-memory privatized histogram with atomics (Stage 1)
//   * single-block Hillis-Steele inclusive scan in shared memory (Stage 2)
//   * Gaussian taps in __constant__ memory, broadcast to every thread
//   * shared-memory tiles with halos (apron) for the blur and Sobel stencils,
//     plus naive global-memory versions for comparison

#include "kernels.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "cuda_check.h"
#include "pipeline_math.h"

namespace capstone {
namespace {

// 2-D kernels use kTile x kTile thread blocks (one thread per output pixel).
constexpr int kTile = 16;
static_assert(kTile * kTile == kHistogramBins,
              "Stage 1 maps one thread per histogram bin");

// Threads per block for 1-D kernels.
constexpr int kThreads1d = 256;

__constant__ float gaussian_weights[2 * kMaxBlurRadius + 1];

dim3 TileGrid(int width, int height) {
  return dim3((width + kTile - 1) / kTile, (height + kTile - 1) / kTile);
}

// ---------------------------------------------------------------------------
// Stage 1: grayscale + histogram.
// Each block builds a private histogram in shared memory, so the 256
// contended global atomics happen once per block instead of once per pixel.
// ---------------------------------------------------------------------------
__global__ void RgbToGrayHistogramKernel(const uint8_t* __restrict__ rgb,
                                         int width, int height,
                                         uint8_t* __restrict__ gray,
                                         unsigned int* __restrict__ histogram) {
  __shared__ unsigned int block_histogram[kHistogramBins];
  const int thread_id = threadIdx.y * blockDim.x + threadIdx.x;
  block_histogram[thread_id] = 0;
  __syncthreads();

  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x < width && y < height) {
    const int64_t index = static_cast<int64_t>(y) * width + x;
    const uint8_t* pixel = rgb + 3 * index;
    const uint8_t level = LumaFromRgb(pixel[0], pixel[1], pixel[2]);
    gray[index] = level;
    atomicAdd(&block_histogram[level], 1u);
  }
  __syncthreads();

  const unsigned int count = block_histogram[thread_id];
  if (count > 0) atomicAdd(&histogram[thread_id], count);
}

// ---------------------------------------------------------------------------
// Stage 2a: histogram -> CDF (parallel inclusive scan) -> lookup table.
// Launched with a single block of kHistogramBins threads.
// ---------------------------------------------------------------------------
__global__ void BuildEqualizationLutKernel(
    const unsigned int* __restrict__ histogram, uint8_t* __restrict__ lut) {
  __shared__ unsigned int cdf[kHistogramBins];
  __shared__ unsigned int cdf_min;
  const int bin = threadIdx.x;
  cdf[bin] = histogram[bin];
  if (bin == 0) cdf_min = UINT_MAX;
  __syncthreads();

  // Hillis-Steele scan: log2(256) = 8 steps. Read, barrier, then write, so no
  // thread overwrites a value another thread still needs in this step.
  for (int offset = 1; offset < kHistogramBins; offset <<= 1) {
    const unsigned int addend = (bin >= offset) ? cdf[bin - offset] : 0u;
    __syncthreads();
    cdf[bin] += addend;
    __syncthreads();
  }

  // The smallest non-zero CDF value belongs to the darkest occupied level.
  if (cdf[bin] > 0) atomicMin(&cdf_min, cdf[bin]);
  __syncthreads();

  const unsigned int total = cdf[kHistogramBins - 1];
  lut[bin] = EqualizedLevel(cdf[bin], cdf_min, total, bin);
}

// Stage 2b: the 256-byte table is staged in shared memory; grid-stride loop.
__global__ void ApplyLutKernel(const uint8_t* __restrict__ gray,
                               int64_t pixel_count,
                               const uint8_t* __restrict__ lut,
                               uint8_t* __restrict__ equalized) {
  __shared__ uint8_t table[kHistogramBins];
  for (int i = threadIdx.x; i < kHistogramBins; i += blockDim.x) {
    table[i] = lut[i];
  }
  __syncthreads();
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < pixel_count; i += stride) {
    equalized[i] = table[gray[i]];
  }
}

// ---------------------------------------------------------------------------
// Stage 3: separable Gaussian blur, shared-memory tiled.
// Row pass: each block loads its 16 rows x (16 + 2 * radius) columns once;
// every input pixel is then reused by up to 2 * radius + 1 threads.
// ---------------------------------------------------------------------------
__global__ void GaussianBlurRowsTiledKernel(const uint8_t* __restrict__ input,
                                            int width, int height, int radius,
                                            float* __restrict__ output) {
  __shared__ float tile[kTile][kTile + 2 * kMaxBlurRadius];
  const int tile_x0 = blockIdx.x * kTile;
  const int y = blockIdx.y * kTile + threadIdx.y;
  // Rows past the bottom edge load a valid row; their results are discarded.
  const int64_t row_offset =
      static_cast<int64_t>(min(y, height - 1)) * width;
  const int span = kTile + 2 * radius;
  for (int i = threadIdx.x; i < span; i += kTile) {
    const int source_x = ClampIndex(tile_x0 - radius + i, 0, width - 1);
    tile[threadIdx.y][i] = static_cast<float>(input[row_offset + source_x]);
  }
  __syncthreads();

  const int x = tile_x0 + threadIdx.x;
  if (x >= width || y >= height) return;
  float sum = 0.0f;
  for (int k = -radius; k <= radius; ++k) {
    sum += gaussian_weights[k + radius] *
           tile[threadIdx.y][threadIdx.x + radius + k];
  }
  output[static_cast<int64_t>(y) * width + x] = sum;
}

// Column pass: (16 + 2 * radius) rows x 16 columns per block.
__global__ void GaussianBlurColsTiledKernel(const float* __restrict__ input,
                                            int width, int height, int radius,
                                            uint8_t* __restrict__ output) {
  __shared__ float tile[kTile + 2 * kMaxBlurRadius][kTile];
  const int x = blockIdx.x * kTile + threadIdx.x;
  const int tile_y0 = blockIdx.y * kTile;
  const int column = min(x, width - 1);
  const int span = kTile + 2 * radius;
  for (int i = threadIdx.y; i < span; i += kTile) {
    const int source_y = ClampIndex(tile_y0 - radius + i, 0, height - 1);
    tile[i][threadIdx.x] =
        input[static_cast<int64_t>(source_y) * width + column];
  }
  __syncthreads();

  const int y = tile_y0 + threadIdx.y;
  if (x >= width || y >= height) return;
  float sum = 0.0f;
  for (int k = -radius; k <= radius; ++k) {
    sum += gaussian_weights[k + radius] *
           tile[threadIdx.y + radius + k][threadIdx.x];
  }
  output[static_cast<int64_t>(y) * width + x] = RoundToByte(sum);
}

// Naive versions: identical math, every tap read from global memory.
__global__ void GaussianBlurRowsNaiveKernel(const uint8_t* __restrict__ input,
                                            int width, int height, int radius,
                                            float* __restrict__ output) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) return;
  const int64_t row_offset = static_cast<int64_t>(y) * width;
  float sum = 0.0f;
  for (int k = -radius; k <= radius; ++k) {
    const int source_x = ClampIndex(x + k, 0, width - 1);
    sum += gaussian_weights[k + radius] *
           static_cast<float>(input[row_offset + source_x]);
  }
  output[row_offset + x] = sum;
}

__global__ void GaussianBlurColsNaiveKernel(const float* __restrict__ input,
                                            int width, int height, int radius,
                                            uint8_t* __restrict__ output) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) return;
  float sum = 0.0f;
  for (int k = -radius; k <= radius; ++k) {
    const int source_y = ClampIndex(y + k, 0, height - 1);
    sum += gaussian_weights[k + radius] *
           input[static_cast<int64_t>(source_y) * width + x];
  }
  output[static_cast<int64_t>(y) * width + x] = RoundToByte(sum);
}

// ---------------------------------------------------------------------------
// Stage 4: Sobel gradient magnitude.
// Tiled version loads an 18 x 18 tile (16 x 16 + 1-pixel halo) cooperatively:
// 324 values with 256 threads, so some threads load two.
// ---------------------------------------------------------------------------
__global__ void SobelTiledKernel(const uint8_t* __restrict__ input, int width,
                                 int height, uint8_t* __restrict__ output) {
  constexpr int kSpan = kTile + 2;
  __shared__ uint8_t tile[kSpan][kSpan];
  const int origin_x = blockIdx.x * kTile - 1;
  const int origin_y = blockIdx.y * kTile - 1;
  const int thread_id = threadIdx.y * kTile + threadIdx.x;
  for (int i = thread_id; i < kSpan * kSpan; i += kTile * kTile) {
    const int tile_y = i / kSpan;
    const int tile_x = i % kSpan;
    const int source_x = ClampIndex(origin_x + tile_x, 0, width - 1);
    const int source_y = ClampIndex(origin_y + tile_y, 0, height - 1);
    tile[tile_y][tile_x] =
        input[static_cast<int64_t>(source_y) * width + source_x];
  }
  __syncthreads();

  const int x = blockIdx.x * kTile + threadIdx.x;
  const int y = blockIdx.y * kTile + threadIdx.y;
  if (x >= width || y >= height) return;
  const int cx = threadIdx.x + 1;
  const int cy = threadIdx.y + 1;
  output[static_cast<int64_t>(y) * width + x] = SobelMagnitude(
      tile[cy - 1][cx - 1], tile[cy - 1][cx], tile[cy - 1][cx + 1],
      tile[cy][cx - 1], tile[cy][cx + 1], tile[cy + 1][cx - 1],
      tile[cy + 1][cx], tile[cy + 1][cx + 1]);
}

__global__ void SobelNaiveKernel(const uint8_t* __restrict__ input, int width,
                                 int height, uint8_t* __restrict__ output) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) return;
  const int left = ClampIndex(x - 1, 0, width - 1);
  const int right = ClampIndex(x + 1, 0, width - 1);
  const int64_t up = static_cast<int64_t>(ClampIndex(y - 1, 0, height - 1)) *
                     width;
  const int64_t mid = static_cast<int64_t>(y) * width;
  const int64_t down =
      static_cast<int64_t>(ClampIndex(y + 1, 0, height - 1)) * width;
  output[mid + x] = SobelMagnitude(
      input[up + left], input[up + x], input[up + right], input[mid + left],
      input[mid + right], input[down + left], input[down + x],
      input[down + right]);
}

}  // namespace

void UploadGaussianWeights(const std::vector<float>& weights) {
  if (weights.empty() || weights.size() % 2 == 0 ||
      weights.size() > 2 * kMaxBlurRadius + 1) {
    std::fprintf(stderr, "Invalid Gaussian kernel size %zu\n",
                 weights.size());
    std::exit(EXIT_FAILURE);
  }
  CUDA_CHECK(cudaMemcpyToSymbol(gaussian_weights, weights.data(),
                                weights.size() * sizeof(float)));
}

void LaunchRgbToGrayHistogram(const uint8_t* rgb, int width, int height,
                              uint8_t* gray, unsigned int* histogram,
                              cudaStream_t stream) {
  RgbToGrayHistogramKernel<<<TileGrid(width, height), dim3(kTile, kTile), 0,
                             stream>>>(rgb, width, height, gray, histogram);
  CUDA_CHECK_LAUNCH();
}

void LaunchBuildEqualizationLut(const unsigned int* histogram, uint8_t* lut,
                                cudaStream_t stream) {
  BuildEqualizationLutKernel<<<1, kHistogramBins, 0, stream>>>(histogram,
                                                               lut);
  CUDA_CHECK_LAUNCH();
}

void LaunchApplyLut(const uint8_t* gray, int64_t pixel_count,
                    const uint8_t* lut, uint8_t* equalized,
                    cudaStream_t stream) {
  const int64_t needed = (pixel_count + kThreads1d - 1) / kThreads1d;
  const int blocks = static_cast<int>(std::min<int64_t>(needed, 4096));
  ApplyLutKernel<<<blocks, kThreads1d, 0, stream>>>(gray, pixel_count, lut,
                                                    equalized);
  CUDA_CHECK_LAUNCH();
}

void LaunchGaussianBlurRows(const uint8_t* input, int width, int height,
                            int radius, bool use_tiled, float* output,
                            cudaStream_t stream) {
  const dim3 grid = TileGrid(width, height);
  const dim3 block(kTile, kTile);
  if (use_tiled) {
    GaussianBlurRowsTiledKernel<<<grid, block, 0, stream>>>(input, width,
                                                            height, radius,
                                                            output);
  } else {
    GaussianBlurRowsNaiveKernel<<<grid, block, 0, stream>>>(input, width,
                                                            height, radius,
                                                            output);
  }
  CUDA_CHECK_LAUNCH();
}

void LaunchGaussianBlurCols(const float* input, int width, int height,
                            int radius, bool use_tiled, uint8_t* output,
                            cudaStream_t stream) {
  const dim3 grid = TileGrid(width, height);
  const dim3 block(kTile, kTile);
  if (use_tiled) {
    GaussianBlurColsTiledKernel<<<grid, block, 0, stream>>>(input, width,
                                                            height, radius,
                                                            output);
  } else {
    GaussianBlurColsNaiveKernel<<<grid, block, 0, stream>>>(input, width,
                                                            height, radius,
                                                            output);
  }
  CUDA_CHECK_LAUNCH();
}

void LaunchSobel(const uint8_t* input, int width, int height, bool use_tiled,
                 uint8_t* output, cudaStream_t stream) {
  const dim3 grid = TileGrid(width, height);
  const dim3 block(kTile, kTile);
  if (use_tiled) {
    SobelTiledKernel<<<grid, block, 0, stream>>>(input, width, height, output);
  } else {
    SobelNaiveKernel<<<grid, block, 0, stream>>>(input, width, height, output);
  }
  CUDA_CHECK_LAUNCH();
}

}  // namespace capstone
