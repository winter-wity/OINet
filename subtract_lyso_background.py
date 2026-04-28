import argparse
from pathlib import Path

import numpy as np
import tifffile
from scipy import ndimage as ndi


def robust_normalize(img: np.ndarray, low: float = 0.2, high: float = 99.8) -> np.ndarray:
    img = img.astype(np.float32)
    lo, hi = np.percentile(img, [low, high])
    if hi <= lo:
        return np.zeros_like(img, dtype=np.float32)
    return np.clip((img - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


def white_tophat_background_subtraction(
    img: np.ndarray,
    radius: int,
    clip_percentile: float,
    smooth_sigma: float,
    median_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    x = robust_normalize(img)
    if smooth_sigma > 0:
        x = ndi.gaussian_filter(x, sigma=smooth_sigma)

    size = radius * 2 + 1
    # Grey opening is the morphology basis of white top-hat background subtraction.
    background = ndi.grey_opening(x, size=(size, size))
    bgsub = np.clip(x - background, 0.0, None)

    if clip_percentile > 0:
        cutoff = np.percentile(bgsub, clip_percentile)
        bgsub[bgsub < cutoff] = 0.0
    if median_size > 1:
        bgsub = ndi.median_filter(bgsub, size=median_size)
    return robust_normalize(bgsub, low=0.0, high=99.9), background.astype(np.float32)


def parse_args():
    parser = argparse.ArgumentParser(description="Subtract diffuse lysosome background with white top-hat / rolling-ball-like morphology.")
    parser.add_argument("--input_dir", required=True, type=Path)
    parser.add_argument("--output_dir", required=True, type=Path)
    parser.add_argument("--pattern", default="*lyso_unet.tif")
    parser.add_argument("--radius", type=int, default=24, help="Structuring radius; should be larger than lysosome diameter.")
    parser.add_argument("--clip_percentile", type=float, default=60.0, help="Set very low residual background to zero.")
    parser.add_argument("--smooth_sigma", type=float, default=0.4)
    parser.add_argument("--median_size", type=int, default=1)
    parser.add_argument("--save_background", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    paths = sorted(args.input_dir.glob(args.pattern))
    paths = [p for p in paths if "stack" not in p.stem.lower() and "mask" not in p.stem.lower()]
    if not paths:
        raise RuntimeError(f"No matching lyso tif files found: {args.input_dir / args.pattern}")

    for path in paths:
        img = tifffile.imread(str(path)).astype(np.float32)
        if img.ndim != 2:
            print(f"Skip non-2D tif: {path}")
            continue
        bgsub, background = white_tophat_background_subtraction(
            img,
            radius=args.radius,
            clip_percentile=args.clip_percentile,
            smooth_sigma=args.smooth_sigma,
            median_size=args.median_size,
        )
        stem = path.stem.replace("_unet", "")
        tifffile.imwrite(str(args.output_dir / f"{stem}_bgsub.tif"), bgsub.astype(np.float32))
        if args.save_background:
            tifffile.imwrite(str(args.output_dir / f"{stem}_background.tif"), background.astype(np.float32))
        print(f"Saved: {stem}_bgsub.tif")

    print(f"Done. Output dir: {args.output_dir}")


if __name__ == "__main__":
    main()
