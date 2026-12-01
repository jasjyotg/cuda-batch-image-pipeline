#!/usr/bin/env python3
"""Turns the CSV/PGM output of run.sh into proof-of-execution artifacts.

Produces, under results/:
  RESULTS.md              auto-generated summary tables (device, speedup, ...)
  gallery.png             input | equalized | blurred | edges for sample images
  images/*_edges.png      a PNG of the edge map for EVERY processed image
  plots/*.png             stream sweep, kernel comparison, stage profile charts

Requires: numpy, Pillow, matplotlib (all preinstalled on Google Colab).
"""

import argparse
import csv
import pathlib
import sys

import numpy as np
from PIL import Image

try:
  import matplotlib
  matplotlib.use("Agg")
  import matplotlib.pyplot as plt
except ImportError:  # Report still works without charts.
  plt = None

TILED_COLOR = "#257de0"  # Categorical slot 1 (blue).
NAIVE_COLOR = "#f47230"  # Categorical slot 2 (orange).
TEXT = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e5e5e5"


def read_csv(path: pathlib.Path):
  if not path.exists():
    return []
  with open(path, newline="") as handle:
    return list(csv.DictReader(handle))


def to_float(value, default=float("nan")):
  try:
    return float(value)
  except (TypeError, ValueError):
    return default


def style_axes(ax, title, xlabel, ylabel):
  ax.set_title(title, loc="left", fontsize=12, color=TEXT, pad=12)
  ax.set_xlabel(xlabel, color=TEXT_SECONDARY)
  ax.set_ylabel(ylabel, color=TEXT_SECONDARY)
  ax.grid(axis="y", color=GRID, linewidth=0.8)
  ax.set_axisbelow(True)
  for side in ("top", "right"):
    ax.spines[side].set_visible(False)
  for side in ("left", "bottom"):
    ax.spines[side].set_color("#bbbbbb")
  ax.tick_params(colors=TEXT_SECONDARY)


def plot_stream_sweep(rows, out: pathlib.Path):
  rows = sorted(rows, key=lambda r: int(r["streams"]))
  streams = [int(r["streams"]) for r in rows]
  throughput = [to_float(r["gpu_mpix_per_s"]) for r in rows]
  fig, ax = plt.subplots(figsize=(7, 4))
  positions = range(len(streams))
  bars = ax.bar(positions, throughput, color=TILED_COLOR, width=0.6)
  ax.set_xticks(list(positions), [str(s) for s in streams])
  for bar, value in zip(bars, throughput):
    ax.annotate(f"{value:,.0f}", (bar.get_x() + bar.get_width() / 2,
                                  bar.get_height()),
                ha="center", va="bottom", fontsize=9, color=TEXT,
                xytext=(0, 3), textcoords="offset points")
  style_axes(ax, "End-to-end throughput vs number of CUDA streams",
             "CUDA streams (images in flight)", "Megapixels per second")
  fig.tight_layout()
  fig.savefig(out, dpi=150)
  plt.close(fig)


def plot_sigma_sweep(rows, out: pathlib.Path):
  fig, ax = plt.subplots(figsize=(7, 4))
  for kind, color, marker in (("tiled", TILED_COLOR, "o"),
                              ("naive", NAIVE_COLOR, "s")):
    series = sorted((to_float(r["sigma"]), to_float(r["gpu_best_ms"]))
                    for r in rows if r["kernels"] == kind)
    if not series:
      continue
    xs, ys = zip(*series)
    ax.plot(xs, ys, color=color, linewidth=2, marker=marker, markersize=8,
            label=f"{kind} kernels")
    ax.annotate(f"{kind}", (xs[-1], ys[-1]), xytext=(8, 0),
                textcoords="offset points", va="center", color=TEXT,
                fontsize=9)
  style_axes(ax, "Batch time vs Gaussian sigma (blur radius = ceil(3 sigma))",
             "sigma", "Best batch time (ms)")
  ax.legend(frameon=False, ncol=2, loc="upper center",
            bbox_to_anchor=(0.5, -0.18))
  ax.set_ylim(bottom=0)
  fig.tight_layout()
  fig.savefig(out, dpi=150)
  plt.close(fig)


def plot_stage_profile(tiled, naive, out: pathlib.Path):
  stages = [r["stage"] for r in tiled]
  tiled_ms = [to_float(r["ms_per_image"]) for r in tiled]
  naive_lookup = {r["stage"]: to_float(r["ms_per_image"]) for r in naive}
  y = np.arange(len(stages))
  height = 0.38 if naive else 0.6
  fig, ax = plt.subplots(figsize=(8, 4.5))
  ax.barh(y - (height / 2 if naive else 0), tiled_ms, height=height,
          color=TILED_COLOR, label="tiled (shared memory)")
  if naive:
    ax.barh(y + height / 2, [naive_lookup.get(s, 0.0) for s in stages],
            height=height, color=NAIVE_COLOR, label="naive (global memory)")
    ax.legend(frameon=False, loc="lower right")
  ax.set_yticks(y, stages)
  ax.invert_yaxis()
  ax.grid(axis="x", color=GRID, linewidth=0.8)
  style_axes(ax, "Average GPU time per image, per stage (CUDA events)",
             "milliseconds per image", "")
  ax.grid(axis="y", visible=False)
  fig.tight_layout()
  fig.savefig(out, dpi=150)
  plt.close(fig)


def load_gray(path: pathlib.Path):
  return Image.open(path).convert("L") if path.exists() else None


def thumbnail(image: Image.Image, side: int) -> Image.Image:
  copy = image.copy()
  copy.thumbnail((side, side))
  return copy


def make_gallery(input_dir, output_dir, names, out: pathlib.Path, side=256):
  rows = []
  for name in names:
    source = input_dir / f"{name}.ppm"
    if not source.exists():
      source = input_dir / f"{name}.pgm"
    stages = [Image.open(source).convert("RGB") if source.exists() else None]
    for suffix in ("equalized", "blurred", "edges"):
      stage = load_gray(output_dir / f"{name}_{suffix}.pgm")
      stages.append(stage.convert("RGB") if stage else None)
    if any(stage is None for stage in stages):
      continue
    rows.append([thumbnail(stage, side) for stage in stages])
  if not rows:
    return False
  gap, header = 6, 24
  sheet = Image.new("RGB", (4 * side + 5 * gap,
                            header + len(rows) * (side + gap) + gap), "white")
  try:
    from PIL import ImageDraw
    from PIL import ImageFont
    draw = ImageDraw.Draw(sheet)
    try:
      font = ImageFont.load_default(size=16)
    except TypeError:  # Pillow < 10.1
      font = ImageFont.load_default()
    for column, label in enumerate(("input", "equalized", "blurred",
                                    "Sobel edges")):
      draw.text((gap + column * (side + gap) + 4, 4), label, fill=TEXT,
                font=font)
  except ImportError:
    pass
  for row_index, row in enumerate(rows):
    for column, image in enumerate(row):
      x = gap + column * (side + gap) + (side - image.width) // 2
      y = header + row_index * (side + gap) + (side - image.height) // 2
      sheet.paste(image, (x, y))
  sheet.save(out)
  return True


def markdown_table(headers, rows):
  lines = ["| " + " | ".join(headers) + " |",
           "|" + "|".join("---" for _ in headers) + "|"]
  lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
  return "\n".join(lines)


def main() -> int:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--input", type=pathlib.Path,
                      default=pathlib.Path("data/input"))
  parser.add_argument("--output", type=pathlib.Path,
                      default=pathlib.Path("data/output"))
  parser.add_argument("--results", type=pathlib.Path,
                      default=pathlib.Path("results"))
  parser.add_argument("--max-side", type=int, default=512,
                      help="longest side of the per-image PNGs")
  parser.add_argument("--gallery-rows", type=int, default=6)
  args = parser.parse_args()

  results = args.results
  plots = results / "plots"
  images_dir = results / "images"
  plots.mkdir(parents=True, exist_ok=True)
  images_dir.mkdir(parents=True, exist_ok=True)

  benchmark = read_csv(results / "benchmark.csv")
  sweep = read_csv(results / "streams_sweep.csv")
  sigma = read_csv(results / "sigma_sweep.csv")
  per_image = read_csv(results / "per_image.csv")
  stage_tiled = read_csv(results / "stage_profile_tiled.csv")
  stage_naive = read_csv(results / "stage_profile_naive.csv")

  # 1. A PNG for every edge map (proof that every image was processed).
  edge_maps = sorted(args.output.glob("*_edges.pgm"))
  for path in edge_maps:
    thumbnail(Image.open(path), args.max_side).save(
        images_dir / (path.stem + ".png"))
  print(f"Converted {len(edge_maps)} edge maps to {images_dir}/")

  # 2. Gallery of sample images, spread across the batch.
  # Prefer images large enough to be legible in the gallery.
  names = [path.stem[:-len("_edges")] for path in edge_maps]
  sizes = {}
  for path in edge_maps:
    with Image.open(path) as image:
      sizes[path.stem[:-len("_edges")]] = min(image.size)
  large = [name for name in names if sizes[name] >= 128]
  names = large or names
  if names:
    step = max(1, len(names) // args.gallery_rows)
    picks = names[::step][:args.gallery_rows]
    if make_gallery(args.input, args.output, picks, results / "gallery.png"):
      print(f"Wrote {results / 'gallery.png'}")

  # 3. Charts.
  if plt is not None:
    if sweep:
      plot_stream_sweep(sweep, plots / "streams_sweep.png")
    if sigma:
      plot_sigma_sweep(sigma, plots / "sigma_sweep.png")
    if stage_tiled:
      plot_stage_profile(stage_tiled, stage_naive,
                         plots / "stage_profile.png")
    print(f"Wrote charts to {plots}/")

  # 4. RESULTS.md.
  lines = ["# Results (auto-generated by scripts/make_report.py)", ""]
  if benchmark:
    run = benchmark[-1]
    lines += [
        "## Main run", "",
        markdown_table(
            ["metric", "value"],
            [["GPU", run["device"]],
             ["images", run["images"]],
             ["megapixels", f"{to_float(run['megapixels']):.2f}"],
             ["kernels / streams / sigma",
              f"{run['kernels']} / {run['streams']} / {run['sigma']}"],
             ["GPU batch time (best)", f"{to_float(run['gpu_best_ms']):.2f} ms"],
             ["GPU throughput",
              f"{to_float(run['gpu_mpix_per_s']):,.0f} MPix/s, "
              f"{to_float(run['images_per_s']):,.0f} images/s"],
             ["CPU reference (1 thread)", f"{to_float(run['cpu_ms']):.1f} ms"],
             ["speedup", f"{to_float(run['speedup']):.1f}x"],
             ["mismatched pixels vs CPU", run["mismatched_pixels"]]]),
        ""]
  if sweep:
    lines += ["## Stream sweep", "",
              markdown_table(
                  ["streams", "best ms", "MPix/s"],
                  [[r["streams"], f"{to_float(r['gpu_best_ms']):.2f}",
                    f"{to_float(r['gpu_mpix_per_s']):,.0f}"]
                   for r in sorted(sweep, key=lambda r: int(r["streams"]))]),
              "", "![streams](plots/streams_sweep.png)", ""]
  if sigma:
    lines += ["## Tiled vs naive kernels across blur radii", "",
              markdown_table(
                  ["kernels", "sigma", "radius", "best ms", "MPix/s"],
                  [[r["kernels"], r["sigma"], r["radius"],
                    f"{to_float(r['gpu_best_ms']):.2f}",
                    f"{to_float(r['gpu_mpix_per_s']):,.0f}"]
                   for r in sigma]),
              "", "![sigma](plots/sigma_sweep.png)", ""]
  if stage_tiled:
    naive_lookup = {r["stage"]: r for r in stage_naive}
    lines += ["## Per-stage profile (ms per image, single stream)", "",
              markdown_table(
                  ["stage", "tiled", "naive"],
                  [[r["stage"], f"{to_float(r['ms_per_image']):.4f}",
                    f"{to_float(naive_lookup[r['stage']]['ms_per_image']):.4f}"
                    if r["stage"] in naive_lookup else ""]
                   for r in stage_tiled]),
              "", "![stages](plots/stage_profile.png)", ""]
  if per_image:
    lines += [f"## Per-image results ({len(per_image)} images)", "",
              "Full table: [per_image.csv](per_image.csv). Edge maps for every "
              "image: [images/](images/).", "",
              "![gallery](gallery.png)", ""]
  (results / "RESULTS.md").write_text("\n".join(lines))
  print(f"Wrote {results / 'RESULTS.md'}")
  return 0


if __name__ == "__main__":
  sys.exit(main())
