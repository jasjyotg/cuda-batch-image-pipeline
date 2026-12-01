# Text for the Coursera submission form

Replace the `<…>` values with the numbers in `results/RESULTS.md`.

**Repository:** https://github.com/<YOUR_GITHUB_USER>/cuda-batch-image-pipeline

**Proof of execution:** `results/` in the repository: the full run log
(`results/logs/`), CSV files, charts, `RESULTS.md`, and a PNG edge map for every
processed image.

**Short description:**

I built a CUDA C++ command-line program that processes a whole directory of
images in one execution: RGB → grayscale with a shared-memory privatized
histogram → histogram equalization (single-block parallel scan building a lookup
table) → separable Gaussian blur (shared-memory tiles with halos, taps in
constant memory) → Sobel edge magnitude (tiled stencil). Images are processed
concurrently on multiple CUDA streams with pinned host buffers so transfers
overlap with kernels, and CUDA events give a per-stage timing profile. A CPU
reference implementation verifies every pixel of every stage, and the GPU output
is bit-exact because fused multiply-add is disabled on both compilers (building
with FMA enabled produces <count> mismatched pixels, which I discuss). On a Tesla T4 (Google Colab), <N> USC-SIPI images
(<M> megapixels) are processed in <T> ms (<X> MPix/s), <S>× faster than the
single-threaded CPU. The repository includes experiments on stream count, tiled
vs naive kernels across blur radii, and a discussion of lessons learned and next
steps (kernel fusion, CUB/NPP/cuFFT comparisons, CUDA Graphs).

**Presentation:** <YouTube link>
