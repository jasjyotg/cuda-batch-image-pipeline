// Copyright 2026 The CUDA Batch Image Pipeline Authors.

#include "cli_options.h"

#include <cerrno>
#include <cstdlib>
#include <string>

namespace capstone {
namespace {

bool ParseInt(const std::string& text, int low, int high, int* value) {
  if (text.empty()) return false;
  char* end = nullptr;
  errno = 0;
  const long parsed = std::strtol(text.c_str(), &end, 10);  // NOLINT
  if (errno != 0 || *end != '\0' || parsed < low || parsed > high) {
    return false;
  }
  *value = static_cast<int>(parsed);
  return true;
}

bool ParseFloat(const std::string& text, float low, float high,
                float* value) {
  if (text.empty()) return false;
  char* end = nullptr;
  errno = 0;
  const float parsed = std::strtof(text.c_str(), &end);
  if (errno != 0 || *end != '\0' || !(parsed >= low && parsed <= high)) {
    return false;
  }
  *value = parsed;
  return true;
}

}  // namespace

std::string UsageText(const std::string& program) {
  return "Usage: " + program +
         " --input DIR [options]\n"
         "\n"
         "Batch GPU image pipeline: grayscale -> histogram equalization ->\n"
         "Gaussian blur -> Sobel edges, for every .ppm/.pgm file in DIR.\n"
         "\n"
         "Options:\n"
         "  -i, --input DIR          directory of binary .ppm/.pgm images "
         "(required)\n"
         "  -o, --output DIR         where result images go "
         "(default data/output)\n"
         "  -s, --streams N          CUDA streams / images in flight, 1-32 "
         "(default 4)\n"
         "  -g, --sigma F            Gaussian sigma, 0.3-5.0 (default 2.0)\n"
         "  -r, --repeat N           timed repetitions of the batch, 1-100 "
         "(default 3)\n"
         "  -n, --max-images N       process at most N images (default: "
         "all)\n"
         "  -t, --edge-threshold N   edge-density threshold, 0-255 "
         "(default 64)\n"
         "      --naive              use naive global-memory kernels instead "
         "of\n"
         "                           shared-memory tiled kernels\n"
         "      --save-stages        also write equalized and blurred images\n"
         "      --no-save            do not write any images (benchmark "
         "only)\n"
         "      --cpu-check          run the CPU reference, report speedup "
         "and\n"
         "                           verify every output pixel\n"
         "      --profile            per-stage GPU timing with CUDA events\n"
         "      --benchmark-csv F    append a summary row to CSV file F\n"
         "      --per-image-csv F    write per-image statistics to CSV file "
         "F\n"
         "      --stage-csv F        write the --profile table to CSV file F\n"
         "  -h, --help               show this help\n";
}

bool ParseCommandLine(int argc, char* argv[], CliOptions* options,
                      std::string* error) {
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    // Fetches the value that follows a flag such as "--streams 4".
    auto next_value = [&](std::string* value) {
      if (i + 1 >= argc) {
        *error = "missing value after " + arg;
        return false;
      }
      *value = argv[++i];
      return true;
    };
    std::string value;
    if (arg == "-h" || arg == "--help") {
      options->show_help = true;
      return true;
    } else if (arg == "-i" || arg == "--input") {
      if (!next_value(&options->input_dir)) return false;
    } else if (arg == "-o" || arg == "--output") {
      if (!next_value(&options->output_dir)) return false;
    } else if (arg == "-s" || arg == "--streams") {
      if (!next_value(&value)) return false;
      if (!ParseInt(value, 1, 32, &options->num_streams)) {
        *error = "--streams must be an integer from 1 to 32";
        return false;
      }
    } else if (arg == "-g" || arg == "--sigma") {
      if (!next_value(&value)) return false;
      if (!ParseFloat(value, 0.3f, 5.0f, &options->sigma)) {
        *error = "--sigma must be a number from 0.3 to 5.0";
        return false;
      }
    } else if (arg == "-r" || arg == "--repeat") {
      if (!next_value(&value)) return false;
      if (!ParseInt(value, 1, 100, &options->repeat)) {
        *error = "--repeat must be an integer from 1 to 100";
        return false;
      }
    } else if (arg == "-n" || arg == "--max-images") {
      if (!next_value(&value)) return false;
      if (!ParseInt(value, 1, 1000000, &options->max_images)) {
        *error = "--max-images must be a positive integer";
        return false;
      }
    } else if (arg == "-t" || arg == "--edge-threshold") {
      if (!next_value(&value)) return false;
      if (!ParseInt(value, 0, 255, &options->edge_threshold)) {
        *error = "--edge-threshold must be an integer from 0 to 255";
        return false;
      }
    } else if (arg == "--naive") {
      options->use_naive_kernels = true;
    } else if (arg == "--save-stages") {
      options->save_stages = true;
    } else if (arg == "--no-save") {
      options->save_outputs = false;
    } else if (arg == "--cpu-check") {
      options->cpu_check = true;
    } else if (arg == "--profile") {
      options->profile = true;
    } else if (arg == "--benchmark-csv") {
      if (!next_value(&options->benchmark_csv)) return false;
    } else if (arg == "--per-image-csv") {
      if (!next_value(&options->per_image_csv)) return false;
    } else if (arg == "--stage-csv") {
      if (!next_value(&options->stage_csv)) return false;
    } else {
      *error = "unknown argument: " + arg;
      return false;
    }
  }
  if (options->input_dir.empty()) {
    *error = "--input DIR is required";
    return false;
  }
  if (!options->save_outputs) options->save_stages = false;
  return true;
}

}  // namespace capstone
