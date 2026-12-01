// Copyright 2026 The CUDA Batch Image Pipeline Authors.

#include "image.h"

#include <cctype>
#include <cstdint>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

namespace capstone {
namespace {

// Reads the next whitespace-separated header token, skipping '#' comments.
bool ReadHeaderToken(std::istream* in, std::string* token) {
  token->clear();
  int c = in->get();
  while (c != EOF) {
    if (c == '#') {
      while (c != EOF && c != '\n') c = in->get();
    } else if (std::isspace(c)) {
      c = in->get();
    } else {
      break;
    }
  }
  while (c != EOF && !std::isspace(c)) {
    token->push_back(static_cast<char>(c));
    c = in->get();
  }
  // The single whitespace character after maxval is consumed here, which is
  // exactly what the Netpbm format requires before the binary raster.
  return !token->empty();
}

bool ParsePositiveInt(const std::string& text, int* value) {
  if (text.empty() || text.size() > 9) return false;
  int result = 0;
  for (char c : text) {
    if (!std::isdigit(static_cast<unsigned char>(c))) return false;
    result = result * 10 + (c - '0');
  }
  if (result <= 0) return false;
  *value = result;
  return true;
}

}  // namespace

bool ReadNetpbm(const std::string& path, RgbImage* image, std::string* error) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    *error = "cannot open " + path;
    return false;
  }
  std::string magic, width_text, height_text, maxval_text;
  if (!ReadHeaderToken(&in, &magic) || !ReadHeaderToken(&in, &width_text) ||
      !ReadHeaderToken(&in, &height_text) ||
      !ReadHeaderToken(&in, &maxval_text)) {
    *error = "truncated Netpbm header in " + path;
    return false;
  }
  if (magic != "P6" && magic != "P5") {
    *error = path + ": only binary PPM (P6) and PGM (P5) are supported";
    return false;
  }
  int width = 0;
  int height = 0;
  int maxval = 0;
  if (!ParsePositiveInt(width_text, &width) ||
      !ParsePositiveInt(height_text, &height) ||
      !ParsePositiveInt(maxval_text, &maxval) || maxval != 255) {
    *error = path + ": bad dimensions or maxval (must be 255)";
    return false;
  }
  const int channels = (magic == "P6") ? 3 : 1;
  const size_t pixel_count = static_cast<size_t>(width) * height;
  std::vector<uint8_t> raster(pixel_count * channels);
  in.read(reinterpret_cast<char*>(raster.data()),
          static_cast<std::streamsize>(raster.size()));
  if (in.gcount() != static_cast<std::streamsize>(raster.size())) {
    *error = path + ": raster data is truncated";
    return false;
  }

  image->width = width;
  image->height = height;
  if (channels == 3) {
    image->pixels = std::move(raster);
  } else {
    image->pixels.resize(pixel_count * 3);
    for (size_t i = 0; i < pixel_count; ++i) {
      image->pixels[3 * i + 0] = raster[i];
      image->pixels[3 * i + 1] = raster[i];
      image->pixels[3 * i + 2] = raster[i];
    }
  }
  return true;
}

bool WritePgm(const std::string& path, const GrayImage& image,
              std::string* error) {
  std::ofstream out(path, std::ios::binary);
  if (!out) {
    *error = "cannot create " + path;
    return false;
  }
  out << "P5\n" << image.width << " " << image.height << "\n255\n";
  out.write(reinterpret_cast<const char*>(image.pixels.data()),
            static_cast<std::streamsize>(image.pixels.size()));
  if (!out) {
    *error = "failed while writing " + path;
    return false;
  }
  return true;
}

}  // namespace capstone
