import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tifffile

from train_two_channel_unet import read_two_channel_tif, robust_normalize_cyx


def display01(img: np.ndarray, low: float = 1.0, high: float = 99.5) -> np.ndarray:
    x = img.astype(np.float32)
    lo, hi = np.percentile(x, [low, high])
    if hi <= lo:
        return np.zeros_like(x, dtype=np.float32)
    return np.clip((x - lo) / (hi - lo), 0.0, 1.0)


def read_float(path: Path) -> np.ndarray:
    return tifffile.imread(str(path)).astype(np.float32)


def make_panel(
    stem: str,
    input_path: Path,
    unmix_dir: Path,
    mask_dir: Path,
    method: str,
    output_dir: Path,
) -> None:
    raw = robust_normalize_cyx(read_two_channel_tif(input_path))
    er_unmix = read_float(unmix_dir / method / f"{stem}_er_{method}.tif")
    lyso_unmix = read_float(unmix_dir / method / f"{stem}_lyso_{method}.tif")
    er_mask = read_float(mask_dir / f"{stem}_er_mask.tif")
    lyso_mask = read_float(mask_dir / f"{stem}_lyso_mask.tif")

    fig, axes = plt.subplots(2, 4, figsize=(14, 7))
    items = [
        (raw[0], "raw ch0 / ER-like", "gray"),
        (display01(er_unmix), f"{method} ER", "gray"),
        (er_mask > 0, "ER mask", "gray"),
        (display01(raw[0]) * 0.65 + (er_mask > 0) * 0.35, "ER overlay", "gray"),
        (raw[1], "raw ch1 / Lyso-like", "gray"),
        (display01(lyso_unmix), f"{method} Lyso", "gray"),
        (lyso_mask > 0, "Lyso mask", "gray"),
        (display01(raw[1]) * 0.65 + (lyso_mask > 0) * 0.35, "Lyso overlay", "gray"),
    ]
    for ax, (img, title, cmap) in zip(axes.ravel(), items):
        ax.imshow(img, cmap=cmap)
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    fig.suptitle(stem)
    fig.tight_layout()
    fig.savefig(output_dir / f"{stem}_qc.png", dpi=150)
    plt.close(fig)

    print(
        f"{stem}: er_mask_fg={float((er_mask > 0).mean()):.4f}, "
        f"lyso_mask_fg={float((lyso_mask > 0).mean()):.4f}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create QC panels for ER/Lyso pseudo-label consistency.")
    parser.add_argument("--input_dir", required=True, type=Path)
    parser.add_argument("--unmix_dir", required=True, type=Path)
    parser.add_argument("--mask_dir", required=True, type=Path)
    parser.add_argument("--output_dir", required=True, type=Path)
    parser.add_argument("--method", choices=("nmf", "linear"), default="nmf")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    input_paths = sorted(args.input_dir.glob("*.tif"))
    if not input_paths:
        raise RuntimeError(f"No input tif files found: {args.input_dir}")
    for input_path in input_paths:
        stem = input_path.stem
        make_panel(stem, input_path, args.unmix_dir, args.mask_dir, args.method, args.output_dir)
    print(f"Done. QC panels: {args.output_dir}")


if __name__ == "__main__":
    main()
