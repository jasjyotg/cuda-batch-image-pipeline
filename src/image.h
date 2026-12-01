// Copyright 2026 The CUDA Batch Image Pipeline Authors.
//
// Plain image containers and binary PPM/PGM (Netpbm) file I/O.
//
// Netpbm keeps the C++ side free of third-party image libraries; the Python
// helper scripts convert to and from PNG/TIFF/JPEG.

#ifndef SRC_IMAGE_H_
#define SRC_IMAGE_H_

#include <cstdint>
#include <string>
#include <vector>

namespace capstone {

// 8-bit RGB image, pixels stored interleaved (R, G, B) in row-major order.
struct RgbImage {
  std::string name;  // File stem, used to name the outputs.
  int width = 0;
  int height = 0;
  std::vector<uint8_t> pixels;

  int64_t PixelCount() const { return static_cast<int64_t>(width) * height; }
};

// 8-bit single-channel image in row-major order.
struct GrayImage {
  int width = 0;
  int height = 0;
  std::vector<uint8_t> pixels;

  void Resize(int new_width, int new_height) {
    width = new_width;
    height = new_height;
    pixels.assign(static_cast<size_t>(new_width) * new_height, 0);
  }
};

// The three images the pipeline produces for every input.
struct StageImages {
  GrayImage equalized;  // Grayscale after histogram equalization.
  GrayImage blurred;    // Equalized image after Gaussian smoothing.
  GrayImage edges;      // Sobel gradient magnitude of the blurred image.
};

// Reads a binary PPM (P6) or PGM (P5) file with maxval 255. Grayscale files
// are expanded to RGB. Returns false and fills *error on failure.
bool ReadNetpbm(const std::string& path, RgbImage* image, std::string* error);

// Writes a binary PGM (P5) file. Returns false and fills *error on failure.
bool WritePgm(const std::string& path, const GrayImage& image,
              std::string* error);

}  // namespace capstone

#endif  // SRC_IMAGE_H_
