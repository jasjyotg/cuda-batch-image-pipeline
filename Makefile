# Build for the CUDA batch image pipeline.
#
#   make                  build bin/image_pipeline.exe (default GPU arch sm_75)
#   make ARCH=sm_80       build for a different GPU (sm_75 = T4 on Colab,
#                         sm_80 = A100, sm_86 = RTX 30xx, sm_89 = L4 / RTX 40xx)
#   make run              build, then run ./run.sh (full benchmark + report)
#   make smoke            quick run on whatever is in data/input
#   make clean            remove build output
#   make clean && make FMAD=true
#                         allow fused multiply-add on the GPU (shows why the
#                         CPU check then reports mismatches)
#
# The .cu files are compiled by nvcc; the plain C++ files by the host compiler.
# Fused multiply-add is disabled on both sides (-fmad=false, -ffp-contract=off)
# so the GPU results match the CPU reference bit-for-bit.

NVCC      ?= nvcc
ARCH      ?= sm_75
FMAD      ?= false
BIN_DIR   := bin
BUILD_DIR := build
SRC_DIR   := src
TARGET    := $(BIN_DIR)/image_pipeline.exe

CXXFLAGS  := -std=c++17 -O3 -Wall -Wextra -ffp-contract=off
NVCCFLAGS := -std=c++17 -O3 -arch=$(ARCH) -fmad=$(FMAD) -lineinfo \
             -Xcompiler -Wall

CXX_SRCS := $(SRC_DIR)/main.cc $(SRC_DIR)/cli_options.cc \
            $(SRC_DIR)/image.cc $(SRC_DIR)/cpu_pipeline.cc
CU_SRCS  := $(SRC_DIR)/kernels.cu $(SRC_DIR)/gpu_pipeline.cu
OBJS     := $(patsubst $(SRC_DIR)/%.cc,$(BUILD_DIR)/%.o,$(CXX_SRCS)) \
            $(patsubst $(SRC_DIR)/%.cu,$(BUILD_DIR)/%.cu.o,$(CU_SRCS))
HEADERS  := $(wildcard $(SRC_DIR)/*.h)

.PHONY: all clean run smoke help

all: $(TARGET)

$(TARGET): $(OBJS) | $(BIN_DIR)
	$(NVCC) -arch=$(ARCH) -o $@ $(OBJS)

$(BUILD_DIR)/%.o: $(SRC_DIR)/%.cc $(HEADERS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/%.cu.o: $(SRC_DIR)/%.cu $(HEADERS) | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(BIN_DIR) $(BUILD_DIR):
	mkdir -p $@

run: $(TARGET)
	./run.sh

smoke: $(TARGET)
	./$(TARGET) --input data/input --output data/output --streams 2 \
	  --repeat 1 --cpu-check --max-images 4

clean:
	rm -rf $(BUILD_DIR) $(TARGET)

help:
	@sed -n '3,13p' Makefile
