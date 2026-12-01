// Copyright 2026 The CUDA Batch Image Pipeline Authors.
//
// Batch GPU pipeline that keeps several images in flight at once with CUDA
// streams. This header has no CUDA types, so main.cc builds with a plain C++
// compiler; all CUDA state is hidden behind a pointer to an implementation.

#ifndef SRC_GPU_PIPELINE_H_
#define SRC_GPU_PIPELINE_H_

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "image.h"

namespace capstone {

struct GpuPipelineOptions {
  int num_streams = 4;           // Images processed concurrently.
  bool use_tiled_kernels = true;  // Shared-memory kernels vs naive kernels.
  bool keep_intermediates = false;  // Copy equalized/blurred images back too.
};

// Time spent in one stage, summed over all images in a profiling pass.
struct StageTiming {
  std::string stage;
  double total_ms = 0.0;
};

// Description of the CUDA device used, for logs and CSV files.
struct DeviceInfo {
  std::string name;
  int compute_major = 0;
  int compute_minor = 0;
  int multiprocessors = 0;
  double global_memory_gib = 0.0;
};

class GpuPipeline {
 public:
  // Allocates device buffers and pinned host buffers large enough for images
  // up to max_pixels, one set per stream. weights are the Gaussian taps from
  // BuildGaussianWeights().
  GpuPipeline(const GpuPipelineOptions& options,
              const std::vector<float>& weights, int64_t max_pixels);
  ~GpuPipeline();

  GpuPipeline(const GpuPipeline&) = delete;
  GpuPipeline& operator=(const GpuPipeline&) = delete;

  // Processes every image, filling (*outputs)[i] for images[i]. The edges
  // stage is always filled; equalized and blurred only if keep_intermediates.
  // Returns the end-to-end wall-clock time in milliseconds, including
  // host<->device transfers but excluding output buffer allocation.
  double ProcessBatch(const std::vector<RgbImage>& images,
                      std::vector<StageImages>* outputs);

  // Runs the batch on a single stream with CUDA events between stages and
  // returns the time spent in each stage (transfers included).
  std::vector<StageTiming> ProfileStages(const std::vector<RgbImage>& images);

  static DeviceInfo QueryDevice();

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace capstone

#endif  // SRC_GPU_PIPELINE_H_
