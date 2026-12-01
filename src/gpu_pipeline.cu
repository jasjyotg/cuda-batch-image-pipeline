// Copyright 2026 The CUDA Batch Image Pipeline Authors.
//
// Multi-stream batch scheduler.
//
// Each stream owns a "slot": pinned host staging buffers plus a full set of
// device buffers. Images are dealt round-robin to the slots. While the GPU
// works on image i in one stream, the CPU is copying image i+1 into another
// slot's pinned buffer, and the copy engines move data for other streams, so
// transfers overlap with kernels. A slot is only reused after its stream has
// been synchronized and its previous results collected.

#include "gpu_pipeline.h"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "cuda_check.h"
#include "kernels.h"
#include "pipeline_math.h"

namespace capstone {
namespace {

// Stage boundaries recorded with CUDA events when profiling.
constexpr int kNumStages = 8;
const char* const kStageNames[kNumStages] = {
    "H2D copy (pinned)", "Grayscale + histogram", "Equalization LUT (scan)",
    "Apply LUT",         "Gaussian blur rows",    "Gaussian blur cols",
    "Sobel magnitude",   "D2H copy (pinned)"};

struct StreamSlot {
  cudaStream_t stream = nullptr;
  // Pinned (page-locked) host staging buffers: required for truly
  // asynchronous cudaMemcpyAsync.
  uint8_t* host_rgb = nullptr;
  uint8_t* host_equalized = nullptr;
  uint8_t* host_blurred = nullptr;
  uint8_t* host_edges = nullptr;
  // Device buffers.
  uint8_t* device_rgb = nullptr;
  uint8_t* device_gray = nullptr;
  uint8_t* device_equalized = nullptr;
  float* device_row_pass = nullptr;
  uint8_t* device_blurred = nullptr;
  uint8_t* device_edges = nullptr;
  unsigned int* device_histogram = nullptr;
  uint8_t* device_lut = nullptr;
  // Index of the image whose results are still in flight, or -1.
  int pending_image = -1;
};

}  // namespace

struct GpuPipeline::Impl {
  GpuPipelineOptions options;
  int radius = 0;
  int64_t max_pixels = 0;
  std::vector<StreamSlot> slots;

  void AllocateSlot(StreamSlot* slot) {
    const size_t pixels = static_cast<size_t>(max_pixels);
    CUDA_CHECK(cudaStreamCreateWithFlags(&slot->stream,
                                         cudaStreamNonBlocking));
    CUDA_CHECK(cudaMallocHost(&slot->host_rgb, 3 * pixels));
    CUDA_CHECK(cudaMallocHost(&slot->host_edges, pixels));
    if (options.keep_intermediates) {
      CUDA_CHECK(cudaMallocHost(&slot->host_equalized, pixels));
      CUDA_CHECK(cudaMallocHost(&slot->host_blurred, pixels));
    }
    CUDA_CHECK(cudaMalloc(&slot->device_rgb, 3 * pixels));
    CUDA_CHECK(cudaMalloc(&slot->device_gray, pixels));
    CUDA_CHECK(cudaMalloc(&slot->device_equalized, pixels));
    CUDA_CHECK(cudaMalloc(&slot->device_row_pass, pixels * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&slot->device_blurred, pixels));
    CUDA_CHECK(cudaMalloc(&slot->device_edges, pixels));
    CUDA_CHECK(cudaMalloc(&slot->device_histogram,
                          kHistogramBins * sizeof(unsigned int)));
    CUDA_CHECK(cudaMalloc(&slot->device_lut, kHistogramBins));
  }

  static void FreeSlot(StreamSlot* slot) {
    CUDA_CHECK(cudaStreamSynchronize(slot->stream));
    CUDA_CHECK(cudaFreeHost(slot->host_rgb));
    CUDA_CHECK(cudaFreeHost(slot->host_edges));
    if (slot->host_equalized != nullptr) {
      CUDA_CHECK(cudaFreeHost(slot->host_equalized));
    }
    if (slot->host_blurred != nullptr) {
      CUDA_CHECK(cudaFreeHost(slot->host_blurred));
    }
    CUDA_CHECK(cudaFree(slot->device_rgb));
    CUDA_CHECK(cudaFree(slot->device_gray));
    CUDA_CHECK(cudaFree(slot->device_equalized));
    CUDA_CHECK(cudaFree(slot->device_row_pass));
    CUDA_CHECK(cudaFree(slot->device_blurred));
    CUDA_CHECK(cudaFree(slot->device_edges));
    CUDA_CHECK(cudaFree(slot->device_histogram));
    CUDA_CHECK(cudaFree(slot->device_lut));
    CUDA_CHECK(cudaStreamDestroy(slot->stream));
  }

  // Enqueues the whole pipeline for one image whose RGB data is already in
  // slot->host_rgb. If events is non-null, kNumStages + 1 events are recorded
  // around the stages.
  void Enqueue(StreamSlot* slot, const RgbImage& image, cudaEvent_t* events) {
    const int width = image.width;
    const int height = image.height;
    const int64_t pixels = image.PixelCount();
    const bool tiled = options.use_tiled_kernels;
    cudaStream_t stream = slot->stream;
    int stage = 0;
    auto mark = [&]() {
      if (events != nullptr) CUDA_CHECK(cudaEventRecord(events[stage], stream));
      ++stage;
    };

    mark();
    CUDA_CHECK(cudaMemcpyAsync(slot->device_rgb, slot->host_rgb, 3 * pixels,
                               cudaMemcpyHostToDevice, stream));
    mark();
    CUDA_CHECK(cudaMemsetAsync(slot->device_histogram, 0,
                               kHistogramBins * sizeof(unsigned int), stream));
    LaunchRgbToGrayHistogram(slot->device_rgb, width, height,
                             slot->device_gray, slot->device_histogram,
                             stream);
    mark();
    LaunchBuildEqualizationLut(slot->device_histogram, slot->device_lut,
                               stream);
    mark();
    LaunchApplyLut(slot->device_gray, pixels, slot->device_lut,
                   slot->device_equalized, stream);
    mark();
    LaunchGaussianBlurRows(slot->device_equalized, width, height, radius,
                           tiled, slot->device_row_pass, stream);
    mark();
    LaunchGaussianBlurCols(slot->device_row_pass, width, height, radius,
                           tiled, slot->device_blurred, stream);
    mark();
    LaunchSobel(slot->device_blurred, width, height, tiled,
                slot->device_edges, stream);
    mark();
    CUDA_CHECK(cudaMemcpyAsync(slot->host_edges, slot->device_edges, pixels,
                               cudaMemcpyDeviceToHost, stream));
    if (options.keep_intermediates) {
      CUDA_CHECK(cudaMemcpyAsync(slot->host_equalized, slot->device_equalized,
                                 pixels, cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaMemcpyAsync(slot->host_blurred, slot->device_blurred,
                                 pixels, cudaMemcpyDeviceToHost, stream));
    }
    mark();
  }

  // Waits for the slot's stream and copies its results out of pinned memory.
  void Collect(StreamSlot* slot, std::vector<StageImages>* outputs) {
    CUDA_CHECK(cudaStreamSynchronize(slot->stream));
    StageImages& result = (*outputs)[slot->pending_image];
    const size_t pixels = result.edges.pixels.size();
    std::memcpy(result.edges.pixels.data(), slot->host_edges, pixels);
    if (options.keep_intermediates) {
      std::memcpy(result.equalized.pixels.data(), slot->host_equalized,
                  pixels);
      std::memcpy(result.blurred.pixels.data(), slot->host_blurred, pixels);
    }
    slot->pending_image = -1;
  }

  void CheckFits(const RgbImage& image) const {
    if (image.PixelCount() > max_pixels) {
      std::fprintf(stderr, "Image %s (%dx%d) exceeds allocated buffers\n",
                   image.name.c_str(), image.width, image.height);
      std::exit(EXIT_FAILURE);
    }
  }
};

GpuPipeline::GpuPipeline(const GpuPipelineOptions& options,
                         const std::vector<float>& weights,
                         int64_t max_pixels)
    : impl_(new Impl) {
  impl_->options = options;
  impl_->radius = static_cast<int>(weights.size() / 2);
  impl_->max_pixels = max_pixels;
  UploadGaussianWeights(weights);
  impl_->slots.resize(options.num_streams);
  for (StreamSlot& slot : impl_->slots) impl_->AllocateSlot(&slot);
}

GpuPipeline::~GpuPipeline() {
  for (StreamSlot& slot : impl_->slots) Impl::FreeSlot(&slot);
}

double GpuPipeline::ProcessBatch(const std::vector<RgbImage>& images,
                                 std::vector<StageImages>* outputs) {
  outputs->assign(images.size(), StageImages());
  for (size_t i = 0; i < images.size(); ++i) {
    impl_->CheckFits(images[i]);
    StageImages& result = (*outputs)[i];
    result.edges.Resize(images[i].width, images[i].height);
    if (impl_->options.keep_intermediates) {
      result.equalized.Resize(images[i].width, images[i].height);
      result.blurred.Resize(images[i].width, images[i].height);
    }
  }

  const auto start = std::chrono::steady_clock::now();
  const size_t num_slots = impl_->slots.size();
  for (size_t i = 0; i < images.size(); ++i) {
    StreamSlot& slot = impl_->slots[i % num_slots];
    if (slot.pending_image >= 0) impl_->Collect(&slot, outputs);
    std::memcpy(slot.host_rgb, images[i].pixels.data(),
                images[i].pixels.size());
    impl_->Enqueue(&slot, images[i], nullptr);
    slot.pending_image = static_cast<int>(i);
  }
  for (StreamSlot& slot : impl_->slots) {
    if (slot.pending_image >= 0) impl_->Collect(&slot, outputs);
  }
  const auto stop = std::chrono::steady_clock::now();
  return std::chrono::duration<double, std::milli>(stop - start).count();
}

std::vector<StageTiming> GpuPipeline::ProfileStages(
    const std::vector<RgbImage>& images) {
  cudaEvent_t events[kNumStages + 1];
  for (cudaEvent_t& event : events) CUDA_CHECK(cudaEventCreate(&event));

  std::vector<StageTiming> timings(kNumStages);
  for (int s = 0; s < kNumStages; ++s) timings[s].stage = kStageNames[s];

  StreamSlot& slot = impl_->slots[0];
  for (const RgbImage& image : images) {
    impl_->CheckFits(image);
    std::memcpy(slot.host_rgb, image.pixels.data(), image.pixels.size());
    impl_->Enqueue(&slot, image, events);
    CUDA_CHECK(cudaEventSynchronize(events[kNumStages]));
    for (int s = 0; s < kNumStages; ++s) {
      float elapsed_ms = 0.0f;
      CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, events[s], events[s + 1]));
      timings[s].total_ms += elapsed_ms;
    }
  }
  for (cudaEvent_t& event : events) CUDA_CHECK(cudaEventDestroy(event));
  return timings;
}

DeviceInfo GpuPipeline::QueryDevice() {
  int device = 0;
  CUDA_CHECK(cudaGetDevice(&device));
  cudaDeviceProp properties;
  CUDA_CHECK(cudaGetDeviceProperties(&properties, device));
  DeviceInfo info;
  info.name = properties.name;
  info.compute_major = properties.major;
  info.compute_minor = properties.minor;
  info.multiprocessors = properties.multiProcessorCount;
  info.global_memory_gib =
      static_cast<double>(properties.totalGlobalMem) / (1024.0 * 1024 * 1024);
  return info;
}

}  // namespace capstone
