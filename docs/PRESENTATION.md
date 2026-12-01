# Presentation / demo plan (target: 7–8 minutes)

The rubric's top score (20/20) needs: **at least 5 minutes**, clear coverage of
goals, techniques, code and results, plus **an interesting demonstration or
concrete next steps**. This plan does both. Record your screen (OBS, Zoom or
Loom) with the Colab notebook and this repo open, and upload the video to
YouTube as *unlisted*.

Fill in the `<…>` values from `results/RESULTS.md` after your run.

---

### 1. Goal (0:00–0:45)
*Show: README top + gallery.png*

- "My capstone is a CUDA batch image pipeline. It takes a whole folder of images
  and, in one run, turns each into an equalized, smoothed image and an edge map."
- "The aim was to combine what the four courses covered (kernels, shared and
  constant memory, atomics, streams, events) in one program, and to *measure*
  each technique, not just use it."
- "Inputs: <N> images from the USC-SIPI misc and aerial volumes, <M> megapixels."

### 2. Pipeline and kernels (0:45–3:00)
*Show: README kernel table, then src/kernels.cu*

- Stage 1: open `RgbToGrayHistogramKernel`. Point at `__shared__ block_histogram`
  and explain privatization: 256 global atomics per block instead of one per pixel.
- Stage 2: `BuildEqualizationLutKernel`. Explain the Hillis–Steele scan (read,
  barrier, write, barrier) and `atomicMin` for the first non-zero CDF value.
- Stage 3: `GaussianBlurRowsTiledKernel`. Explain the tile + halo diagram: 16
  pixels plus r on each side, and taps in `__constant__` memory. Mention that
  the blur is separable.
- Stage 4: Sobel with an 18×18 tile.
- Point at `pipeline_math.h`: "one header of formulas compiled for both CPU and GPU."

### 3. Scaling with streams (3:00–4:00)
*Show: src/gpu_pipeline.cu `ProcessBatch` + streams_sweep.png*

- Slots, pinned memory, round-robin, sync before reuse.
- "With 1 stream: <x> MPix/s; with <best> streams: <y> MPix/s." Explain why it
  levels off.

### 4. Live demo (4:00–5:30)
*Show: Colab*

```bash
!nvidia-smi
!./bin/image_pipeline.exe --help
!./bin/image_pipeline.exe -i data/input -o data/output -s 4 --cpu-check --profile
```
- Walk through the output: device, image count, timed runs, stage table,
  **"Verification: PASSED, bit-exact"**, speedup <z>×.
- Show 2–3 images from `results/images/` or the gallery.

### 5. Challenges and lessons (5:30–6:45)
*Show: stage_profile.png and sigma_sweep.png*

- **Fused multiply-add and exact verification**: run this live:
  `!make clean && make FMAD=true && ./bin/image_pipeline.exe -i data/input --no-save --cpu-check`
  and show the mismatched-pixel count it reports (<count>). Explain that nvcc
  fuses `sum += w * x` into one rounding while the CPU rounds twice, and Sobel
  amplifies the 1-level blur differences. Then rebuild with the default
  (`make clean && make`) and verification is exact again.
- **Tiled vs naive**: "<what your chart shows>". Discuss halo overhead at large
  radius and the effect of L1/L2 caching.
- Biggest stage in the profile: <stage>, <share>%. What that suggests (memory bound, …).

### 6. Next steps (6:45–7:30)
- Kernel fusion (LUT into row blur; column blur + Sobel).
- CUB / NPP / cuFFT comparison (Course 4 libraries).
- CUDA Graphs for launch overhead; multi-GPU; full Canny edge detector.

### 7. Wrap-up (7:30–8:00)
- Repo URL, where the proof of execution is (`results/`), thanks.
