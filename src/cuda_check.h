// Copyright 2026 The CUDA Batch Image Pipeline Authors.
//
// Fail-fast CUDA error checking. The project does not use C++ exceptions
// (per the Google C++ Style Guide), so a failed CUDA call prints where it
// happened and terminates the program.

#ifndef SRC_CUDA_CHECK_H_
#define SRC_CUDA_CHECK_H_

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

namespace capstone {

inline void CheckCuda(cudaError_t status, const char* expression,
                      const char* file, int line) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "CUDA error at %s:%d: %s\n  -> %s (%s)\n", file,
                 line, expression, cudaGetErrorString(status),
                 cudaGetErrorName(status));
    std::exit(EXIT_FAILURE);
  }
}

}  // namespace capstone

// Wraps a CUDA runtime call: CUDA_CHECK(cudaMalloc(&ptr, bytes));
#define CUDA_CHECK(expression) \
  ::capstone::CheckCuda((expression), #expression, __FILE__, __LINE__)

// Checks for an error from the most recent kernel launch.
#define CUDA_CHECK_LAUNCH() CUDA_CHECK(cudaGetLastError())

#endif  // SRC_CUDA_CHECK_H_
