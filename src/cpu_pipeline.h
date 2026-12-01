// Copyright 2026 The CUDA Batch Image Pipeline Authors.
//
// Single-threaded CPU reference implementation of the pipeline. It is the
// ground truth for correctness checks and the baseline for speedup numbers.

#ifndef SRC_CPU_PIPELINE_H_
#define SRC_CPU_PIPELINE_H_

#include <vector>

#include "image.h"

namespace capstone {

// Returns the normalized 1-D Gaussian taps for the given sigma. The radius is
// ceil(3 * sigma), capped at kMaxBlurRadius; the vector has 2 * radius + 1
// entries. The GPU uploads exactly these values to constant memory.
std::vector<float> BuildGaussianWeights(float sigma);

// Runs grayscale -> histogram equalization -> Gaussian blur -> Sobel on one
// image, filling all three stages of *result.
void RunCpuPipeline(const RgbImage& input, const std::vector<float>& weights,
                    StageImages* result);

}  // namespace capstone

#endif  // SRC_CPU_PIPELINE_H_
