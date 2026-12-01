// Copyright 2026 The CUDA Batch Image Pipeline Authors.
//
// bin/image_pipeline.exe: loads a directory of images, runs the GPU batch
// pipeline (optionally several times for stable timing), optionally verifies
// against the CPU reference and profiles each stage, then writes result
// images and CSV/log artifacts.

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

#include "cli_options.h"
#include "cpu_pipeline.h"
#include "gpu_pipeline.h"
#include "image.h"

namespace capstone {
namespace {

namespace fs = std::filesystem;

struct ImageReport {
  double cpu_ms = 0.0;
  double mean_edge = 0.0;
  double edge_density = 0.0;  // Fraction of pixels >= edge threshold.
  int64_t mismatched_pixels = 0;
};

std::string Lowercase(std::string text) {
  std::transform(text.begin(), text.end(), text.begin(),
                 [](unsigned char c) { return std::tolower(c); });
  return text;
}

std::string Timestamp() {
  const std::time_t now = std::time(nullptr);
  std::tm local_time;
  localtime_r(&now, &local_time);
  char buffer[32];
  std::strftime(buffer, sizeof(buffer), "%Y-%m-%dT%H:%M:%S", &local_time);
  return buffer;
}

// Loads every .ppm/.pgm file in the input directory, sorted by name.
bool LoadImages(const CliOptions& options, std::vector<RgbImage>* images) {
  std::error_code status;
  if (!fs::is_directory(options.input_dir, status)) {
    std::fprintf(stderr, "Input directory not found: %s\n",
                 options.input_dir.c_str());
    return false;
  }
  std::vector<fs::path> paths;
  for (const fs::directory_entry& entry :
       fs::directory_iterator(options.input_dir)) {
    const std::string extension = Lowercase(entry.path().extension().string());
    if (entry.is_regular_file() &&
        (extension == ".ppm" || extension == ".pgm")) {
      paths.push_back(entry.path());
    }
  }
  std::sort(paths.begin(), paths.end());
  if (options.max_images > 0 &&
      paths.size() > static_cast<size_t>(options.max_images)) {
    paths.resize(options.max_images);
  }
  if (paths.empty()) {
    std::fprintf(stderr,
                 "No .ppm/.pgm images in %s. Run scripts/prepare_data.py "
                 "first.\n",
                 options.input_dir.c_str());
    return false;
  }
  for (const fs::path& path : paths) {
    RgbImage image;
    std::string error;
    if (!ReadNetpbm(path.string(), &image, &error)) {
      std::fprintf(stderr, "Skipping %s\n", error.c_str());
      continue;
    }
    image.name = path.stem().string();
    images->push_back(std::move(image));
  }
  return !images->empty();
}

int64_t CountMismatches(const GrayImage& a, const GrayImage& b) {
  if (a.pixels.size() != b.pixels.size()) {
    return static_cast<int64_t>(std::max(a.pixels.size(), b.pixels.size()));
  }
  int64_t mismatches = 0;
  for (size_t i = 0; i < a.pixels.size(); ++i) {
    if (a.pixels[i] != b.pixels[i]) ++mismatches;
  }
  return mismatches;
}

void ComputeEdgeStats(const GrayImage& edges, int threshold,
                      ImageReport* report) {
  int64_t sum = 0;
  int64_t strong = 0;
  for (uint8_t value : edges.pixels) {
    sum += value;
    if (value >= threshold) ++strong;
  }
  const double count = static_cast<double>(edges.pixels.size());
  report->mean_edge = sum / count;
  report->edge_density = strong / count;
}

bool SaveImages(const CliOptions& options,
                const std::vector<RgbImage>& images,
                const std::vector<StageImages>& outputs) {
  std::error_code status;
  fs::create_directories(options.output_dir, status);
  for (size_t i = 0; i < images.size(); ++i) {
    const std::string base =
        (fs::path(options.output_dir) / images[i].name).string();
    std::string error;
    bool ok = WritePgm(base + "_edges.pgm", outputs[i].edges, &error);
    if (ok && options.save_stages) {
      ok = WritePgm(base + "_equalized.pgm", outputs[i].equalized, &error) &&
           WritePgm(base + "_blurred.pgm", outputs[i].blurred, &error);
    }
    if (!ok) {
      std::fprintf(stderr, "Write failed: %s\n", error.c_str());
      return false;
    }
  }
  return true;
}

// Opens a CSV file, creating parent directories. In append mode the header is
// written only if the file is new or empty; otherwise the file is truncated
// and the header always written.
bool OpenCsv(const std::string& path, const std::string& header, bool append,
             std::ofstream* out) {
  const fs::path file(path);
  std::error_code status;
  if (file.has_parent_path()) {
    fs::create_directories(file.parent_path(), status);
  }
  const bool needs_header = !append || !fs::exists(file, status) ||
                            fs::file_size(file, status) == 0;
  out->open(path, append ? std::ios::app : std::ios::trunc);
  if (!*out) {
    std::fprintf(stderr, "Cannot open %s for writing\n", path.c_str());
    return false;
  }
  if (needs_header) *out << header << "\n";
  return true;
}

}  // namespace

int Run(int argc, char* argv[]) {
  CliOptions options;
  std::string error;
  if (!ParseCommandLine(argc, argv, &options, &error)) {
    std::fprintf(stderr, "Error: %s\n\n%s", error.c_str(),
                 UsageText(argv[0]).c_str());
    return 1;
  }
  if (options.show_help) {
    std::printf("%s", UsageText(argv[0]).c_str());
    return 0;
  }

  // ---- Load the batch -----------------------------------------------------
  std::vector<RgbImage> images;
  if (!LoadImages(options, &images)) return 1;
  int64_t total_pixels = 0;
  int64_t max_pixels = 0;
  for (const RgbImage& image : images) {
    total_pixels += image.PixelCount();
    max_pixels = std::max(max_pixels, image.PixelCount());
  }
  const double megapixels = total_pixels / 1.0e6;

  const DeviceInfo device = GpuPipeline::QueryDevice();
  const std::vector<float> weights = BuildGaussianWeights(options.sigma);
  const int radius = static_cast<int>(weights.size() / 2);
  const char* kernel_kind = options.use_naive_kernels ? "naive" : "tiled";

  std::printf("=== CUDA batch image pipeline ===\n");
  std::printf("Device      : %s (sm_%d%d, %d SMs, %.1f GiB)\n",
              device.name.c_str(), device.compute_major, device.compute_minor,
              device.multiprocessors, device.global_memory_gib);
  std::printf("Input       : %s -> %zu images, %.2f megapixels total\n",
              options.input_dir.c_str(), images.size(), megapixels);
  std::printf("Settings    : kernels=%s streams=%d sigma=%.2f (radius %d) "
              "repeat=%d\n",
              kernel_kind, options.num_streams, options.sigma, radius,
              options.repeat);

  // ---- GPU batch ------------------------------------------------------------
  GpuPipelineOptions gpu_options;
  gpu_options.num_streams = options.num_streams;
  gpu_options.use_tiled_kernels = !options.use_naive_kernels;
  gpu_options.keep_intermediates = options.save_stages || options.cpu_check;
  GpuPipeline pipeline(gpu_options, weights, max_pixels);

  // Warm-up: the first launch pays for context setup and PTX JIT.
  {
    std::vector<RgbImage> warmup(images.begin(), images.begin() + 1);
    std::vector<StageImages> unused;
    pipeline.ProcessBatch(warmup, &unused);
  }

  std::vector<StageImages> gpu_outputs;
  std::vector<double> run_ms;
  for (int r = 0; r < options.repeat; ++r) {
    run_ms.push_back(pipeline.ProcessBatch(images, &gpu_outputs));
    std::printf("GPU run %d/%d: %9.3f ms\n", r + 1, options.repeat,
                run_ms.back());
  }
  const double best_ms = *std::min_element(run_ms.begin(), run_ms.end());
  const double mean_ms =
      std::accumulate(run_ms.begin(), run_ms.end(), 0.0) / run_ms.size();
  const double throughput = megapixels / (best_ms / 1000.0);
  std::printf("GPU batch   : best %.3f ms, mean %.3f ms -> %.1f MPix/s, "
              "%.1f images/s\n",
              best_ms, mean_ms, throughput,
              images.size() / (best_ms / 1000.0));

  // ---- Per-stage profile ------------------------------------------------
  if (options.profile) {
    const std::vector<StageTiming> stages = pipeline.ProfileStages(images);
    double total = 0.0;
    for (const StageTiming& stage : stages) total += stage.total_ms;
    std::printf("\nStage profile (single stream, CUDA events, %zu images):\n",
                images.size());
    std::printf("  %-26s %12s %12s %7s\n", "stage", "total ms", "ms/image",
                "share");
    for (const StageTiming& stage : stages) {
      std::printf("  %-26s %12.3f %12.4f %6.1f%%\n", stage.stage.c_str(),
                  stage.total_ms, stage.total_ms / images.size(),
                  100.0 * stage.total_ms / total);
    }
    std::printf("  %-26s %12.3f\n", "sum (serialized)", total);
    if (!options.stage_csv.empty()) {
      std::ofstream csv;
      if (!OpenCsv(options.stage_csv,
                   "stage,kernels,total_ms,ms_per_image,share_percent",
                   /*append=*/false, &csv)) {
        return 1;
      }
      for (const StageTiming& stage : stages) {
        csv << "\"" << stage.stage << "\"," << kernel_kind << ","
            << stage.total_ms << "," << stage.total_ms / images.size() << ","
            << 100.0 * stage.total_ms / total << "\n";
      }
      std::printf("  wrote %s\n", options.stage_csv.c_str());
    }
  }

  // ---- CPU reference + verification --------------------------------------
  std::vector<ImageReport> reports(images.size());
  double cpu_total_ms = 0.0;
  int64_t total_mismatches = 0;
  if (options.cpu_check) {
    std::printf("\nCPU reference (single thread)...\n");
    for (size_t i = 0; i < images.size(); ++i) {
      StageImages cpu_result;
      const auto start = std::chrono::steady_clock::now();
      RunCpuPipeline(images[i], weights, &cpu_result);
      const auto stop = std::chrono::steady_clock::now();
      reports[i].cpu_ms =
          std::chrono::duration<double, std::milli>(stop - start).count();
      cpu_total_ms += reports[i].cpu_ms;
      reports[i].mismatched_pixels =
          CountMismatches(cpu_result.equalized, gpu_outputs[i].equalized) +
          CountMismatches(cpu_result.blurred, gpu_outputs[i].blurred) +
          CountMismatches(cpu_result.edges, gpu_outputs[i].edges);
      total_mismatches += reports[i].mismatched_pixels;
    }
    std::printf("CPU batch   : %.3f ms -> GPU speedup %.1fx (best GPU run)\n",
                cpu_total_ms, cpu_total_ms / best_ms);
    std::printf("Verification: %s (%lld mismatched pixels across equalized, "
                "blurred and edge outputs of %zu images)\n",
                total_mismatches == 0 ? "PASSED, bit-exact" : "FAILED",
                static_cast<long long>(total_mismatches),  // NOLINT
                images.size());
  }

  // ---- Outputs ------------------------------------------------------------
  for (size_t i = 0; i < images.size(); ++i) {
    ComputeEdgeStats(gpu_outputs[i].edges, options.edge_threshold,
                     &reports[i]);
  }
  if (options.save_outputs) {
    if (!SaveImages(options, images, gpu_outputs)) return 1;
    std::printf("\nWrote %zu result sets to %s\n", images.size(),
                options.output_dir.c_str());
  }

  if (!options.per_image_csv.empty()) {
    std::ofstream csv;
    if (!OpenCsv(options.per_image_csv,
                 "image,width,height,megapixels,mean_edge,edge_density,"
                 "cpu_ms,mismatched_pixels",
                 /*append=*/false, &csv)) {
      return 1;
    }
    for (size_t i = 0; i < images.size(); ++i) {
      csv << images[i].name << "," << images[i].width << ","
          << images[i].height << "," << images[i].PixelCount() / 1.0e6 << ","
          << reports[i].mean_edge << "," << reports[i].edge_density << ",";
      if (options.cpu_check) {
        csv << reports[i].cpu_ms << "," << reports[i].mismatched_pixels;
      } else {
        csv << ",";
      }
      csv << "\n";
    }
    std::printf("Wrote %s\n", options.per_image_csv.c_str());
  }

  if (!options.benchmark_csv.empty()) {
    std::ofstream csv;
    if (OpenCsv(options.benchmark_csv,
                "timestamp,device,kernels,streams,sigma,radius,images,"
                "megapixels,gpu_best_ms,gpu_mean_ms,gpu_mpix_per_s,"
                "images_per_s,cpu_ms,speedup,mismatched_pixels",
                /*append=*/true, &csv)) {
      csv << Timestamp() << ",\"" << device.name << "\"," << kernel_kind
          << "," << options.num_streams << "," << options.sigma << ","
          << radius << "," << images.size() << "," << megapixels << ","
          << best_ms << "," << mean_ms << "," << throughput << ","
          << images.size() / (best_ms / 1000.0) << ",";
      if (options.cpu_check) {
        csv << cpu_total_ms << "," << cpu_total_ms / best_ms << ","
            << total_mismatches;
      } else {
        csv << ",,";
      }
      csv << "\n";
      std::printf("Appended to %s\n", options.benchmark_csv.c_str());
    }
  }

  return (options.cpu_check && total_mismatches != 0) ? 2 : 0;
}

}  // namespace capstone

int main(int argc, char* argv[]) { return capstone::Run(argc, argv); }
