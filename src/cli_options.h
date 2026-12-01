// Copyright 2026 The CUDA Batch Image Pipeline Authors.
//
// Command-line parsing for bin/image_pipeline.exe.

#ifndef SRC_CLI_OPTIONS_H_
#define SRC_CLI_OPTIONS_H_

#include <string>

namespace capstone {

struct CliOptions {
  std::string input_dir;
  std::string output_dir = "data/output";
  int num_streams = 4;
  float sigma = 2.0f;
  int repeat = 3;
  int max_images = 0;  // 0 means all images.
  int edge_threshold = 64;
  bool use_naive_kernels = false;
  bool save_stages = false;
  bool save_outputs = true;
  bool cpu_check = false;
  bool profile = false;
  std::string benchmark_csv;
  std::string per_image_csv;
  std::string stage_csv;
  bool show_help = false;
};

// Parses argv into *options. Returns false and fills *error for invalid
// input; returns true with options->show_help set for -h / --help.
bool ParseCommandLine(int argc, char* argv[], CliOptions* options,
                      std::string* error);

// Usage text, with the program name substituted in.
std::string UsageText(const std::string& program);

}  // namespace capstone

#endif  // SRC_CLI_OPTIONS_H_
