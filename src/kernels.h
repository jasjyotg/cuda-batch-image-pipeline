// Copyright 2026 The CUDA Batch Image Pipeline Authors.
//
// Host-side launch wrappers for the CUDA kernels in kernels.cu. Every wrapper
// enqueues work on the given stream and returns immediately.

#ifndef SRC_KERNELS_H_
#define SRC_KERNELS_H_

#include <cuda_runtime.h>

#include <cstdint>
#include <vector>

namespace capstone {

// Copies the Gaussian taps into __constant__ memory. Must be called before
// any blur launch; weights.size() must be odd and <= 2 * kMaxBlurRadius + 1.
void UploadGaussianWeights(const std::vector<float>& weights);

// Stage 1: RGB -> 8-bit luma, fused with a 256-bin histogram. The histogram
// must be zeroed beforehand (cudaMemsetAsync).
void LaunchRgbToGrayHistogram(const uint8_t* rgb, int width, int height,
                              uint8_t* gray, unsigned int* histogram,
                              cudaStream_t stream);

// Stage 2a: one block scans the histogram and writes the 256-entry
// equalization lookup table.
void LaunchBuildEqualizationLut(const unsigned int* histogram, uint8_t* lut,
                                cudaStream_t stream);

// Stage 2b: applies the lookup table to every pixel.
void LaunchApplyLut(const uint8_t* gray, int64_t pixel_count,
                    const uint8_t* lut, uint8_t* equalized,
                    cudaStream_t stream);

// Stage 3: separable Gaussian blur (row pass to float, column pass to 8-bit).
// use_tiled selects the shared-memory kernels; otherwise the naive kernels
// that read every tap straight from global memory.
void LaunchGaussianBlurRows(const uint8_t* input, int width, int height,
                            int radius, bool use_tiled, float* output,
                            cudaStream_t stream);
void LaunchGaussianBlurCols(const float* input, int width, int height,
                            int radius, bool use_tiled, uint8_t* output,
                            cudaStream_t stream);

// Stage 4: Sobel gradient magnitude.
void LaunchSobel(const uint8_t* input, int width, int height, bool use_tiled,
                 uint8_t* output, cudaStream_t stream);

}  // namespace capstone

#endif  // SRC_KERNELS_H_
