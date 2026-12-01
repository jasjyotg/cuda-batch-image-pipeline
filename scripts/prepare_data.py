#!/usr/bin/env python3
"""Fetches or generates input images and converts them to binary PPM.

The CUDA program reads only binary PPM/PGM (no image-library dependency), so
this helper turns any common format into .ppm files in data/input/.

Examples:
  # USC-SIPI "misc" and "aerials" volumes (TIFF -> PPM), ~77 images
  python3 scripts/prepare_data.py --source sipi --sets misc aerials

  # Procedurally generated low-contrast test images (no download needed)
  python3 scripts/prepare_data.py --source synthetic --count 48 --size 1024

  # Your own folder of PNG/JPEG/TIFF files
  python3 scripts/prepare_data.py --source folder --path ~/Pictures

Requires: Python 3.8+, numpy, Pillow (both preinstalled on Google Colab).
"""

import argparse
import pathlib
import shutil
import sys
import tarfile
import urllib.request

import numpy as np
from PIL import Image

SIPI_URL = "https://sipi.usc.edu/database/{volume}.tar.gz"
IMAGE_SUFFIXES = {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp", ".gif",
                  ".ppm", ".pgm", ".pnm"}


def save_ppm(image: Image.Image, path: pathlib.Path) -> None:
  """Saves any PIL image as an 8-bit binary RGB PPM (P6)."""
  if image.mode not in ("RGB", "L"):
    if image.mode.startswith("I;16") or image.mode == "I":
      array = np.asarray(image, dtype=np.float64)
      span = max(array.max() - array.min(), 1.0)
      image = Image.fromarray(
          ((array - array.min()) / span * 255.0).astype(np.uint8))
    image = image.convert("RGB")
  image.convert("RGB").save(path, format="PPM")


def convert_folder(source: pathlib.Path, out_dir: pathlib.Path,
                   prefix: str = "") -> int:
  """Converts every image under source into out_dir; returns the count."""
  count = 0
  for path in sorted(source.rglob("*")):
    if path.suffix.lower() not in IMAGE_SUFFIXES or not path.is_file():
      continue
    try:
      with Image.open(path) as image:
        image.seek(0)  # First frame of multi-page TIFF/GIF.
        name = prefix + path.stem.replace(" ", "_").replace(".", "_")
        save_ppm(image, out_dir / f"{name}.ppm")
        count += 1
    except (OSError, ValueError) as error:
      print(f"  skipped {path.name}: {error}")
  return count


def fetch_sipi(volumes, raw_dir: pathlib.Path, out_dir: pathlib.Path) -> int:
  total = 0
  for volume in volumes:
    archive = raw_dir / f"{volume}.tar.gz"
    if not archive.exists():
      url = SIPI_URL.format(volume=volume)
      print(f"Downloading {url} ...")
      request = urllib.request.Request(
          url, headers={"User-Agent": "Mozilla/5.0 (capstone data script)"})
      with urllib.request.urlopen(request, timeout=120) as response, \
          open(archive, "wb") as handle:
        shutil.copyfileobj(response, handle)
    extract_dir = raw_dir / volume
    if not extract_dir.exists():
      extract_dir.mkdir(parents=True)
      with tarfile.open(archive) as tar:
        try:  # Python 3.12+: refuse unsafe paths inside the archive.
          tar.extractall(extract_dir, filter="data")
        except TypeError:
          tar.extractall(extract_dir)
    count = convert_folder(extract_dir, out_dir, prefix=f"{volume}_")
    print(f"  {volume}: converted {count} images")
    total += count
  return total


def synthetic_image(rng: np.random.Generator, width: int,
                    height: int) -> np.ndarray:
  """Low-contrast scene with shapes and noise: a good equalization test."""
  yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
  base = rng.uniform(70, 110, size=3)
  slope = rng.uniform(-30, 30, size=(2, 3))
  image = (base + xx[..., None] / width * slope[0]
           + yy[..., None] / height * slope[1])
  for _ in range(rng.integers(6, 16)):
    color = rng.uniform(60, 170, size=3)
    cx, cy = rng.uniform(0, width), rng.uniform(0, height)
    radius = rng.uniform(0.03, 0.25) * min(width, height)
    if rng.random() < 0.5:
      mask = (xx - cx) ** 2 + (yy - cy) ** 2 < radius ** 2
    else:
      mask = (np.abs(xx - cx) < radius) & (np.abs(yy - cy) < radius * 0.6)
    image[mask] = 0.6 * image[mask] + 0.4 * color
  # Thin stripes give the edge detector something fine to find.
  stripes = (np.sin(xx / rng.uniform(6, 20)) > 0.95)[..., None]
  image = np.where(stripes, image * 0.85, image)
  image += rng.normal(0, 4, size=image.shape)
  return np.clip(image, 0, 255).astype(np.uint8)


def make_synthetic(count: int, size: int, seed: int,
                   out_dir: pathlib.Path) -> int:
  rng = np.random.default_rng(seed)
  for index in range(count):
    if size > 0:
      width = height = size
    else:  # Mixed sizes, including ones that are not multiples of 16.
      width = int(rng.integers(200, 1600))
      height = int(rng.integers(200, 1200))
    array = synthetic_image(rng, width, height)
    Image.fromarray(array, "RGB").save(
        out_dir / f"synthetic_{index:03d}.ppm", format="PPM")
  return count


def main() -> int:
  parser = argparse.ArgumentParser(description=__doc__,
                                   formatter_class=argparse.RawTextHelpFormatter)
  parser.add_argument("--source", choices=["sipi", "synthetic", "folder"],
                      default="sipi")
  parser.add_argument("--sets", nargs="+", default=["misc", "aerials"],
                      help="SIPI volumes: misc, aerials, textures, sequences")
  parser.add_argument("--count", type=int, default=48,
                      help="number of synthetic images")
  parser.add_argument("--size", type=int, default=0,
                      help="synthetic image side (0 = mixed random sizes)")
  parser.add_argument("--seed", type=int, default=2026)
  parser.add_argument("--path", type=pathlib.Path,
                      help="folder to convert (with --source folder)")
  parser.add_argument("--out", type=pathlib.Path,
                      default=pathlib.Path("data/input"))
  parser.add_argument("--raw", type=pathlib.Path,
                      default=pathlib.Path("data/raw"))
  parser.add_argument("--keep-existing", action="store_true",
                      help="do not delete existing .ppm files in --out")
  parser.add_argument("--fallback-synthetic", action="store_true",
                      help="generate synthetic images if the download fails")
  args = parser.parse_args()

  args.out.mkdir(parents=True, exist_ok=True)
  if not args.keep_existing:
    for old in list(args.out.glob("*.ppm")) + list(args.out.glob("*.pgm")):
      old.unlink()

  if args.source == "sipi":
    args.raw.mkdir(parents=True, exist_ok=True)
    try:
      count = fetch_sipi(args.sets, args.raw, args.out)
    except OSError as error:
      print(f"SIPI download failed: {error}")
      if not args.fallback_synthetic:
        print("Re-run with --fallback-synthetic or --source synthetic.")
        return 1
      print("Falling back to synthetic images.")
      count = make_synthetic(args.count, args.size, args.seed, args.out)
  elif args.source == "synthetic":
    count = make_synthetic(args.count, args.size, args.seed, args.out)
  else:
    if args.path is None or not args.path.is_dir():
      parser.error("--source folder needs an existing --path")
    count = convert_folder(args.path, args.out)

  total_pixels = 0
  for path in args.out.glob("*.ppm"):
    with Image.open(path) as image:
      total_pixels += image.width * image.height
  print(f"Ready: {count} images, {total_pixels / 1e6:.1f} megapixels "
        f"in {args.out}/")
  return 0 if count > 0 else 1


if __name__ == "__main__":
  sys.exit(main())
