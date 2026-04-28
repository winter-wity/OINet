import argparse
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import tifffile
from scipy import ndimage as ndi

try:
    from skimage.filters import frangi
except Exception:  # pragma: no cover - optional dependency fallback
    frangi = None

try:
    from skimage import exposure
except Exception:  # pragma: no cover - optional dependency fallback
    exposure = None


def normalize01(img: np.ndarray, low: float = 0.2, high: float = 99.8) -> np.ndarray:
    x = img.astype(np.float32)
    lo, hi = np.percentile(x, [low, high])
    if hi <= lo:
        return np.zeros_like(x, dtype=np.float32)
    return np.clip((x - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


def otsu_threshold(x: np.ndarray, bins: int = 256) -> float:
    hist, edges = np.histogram(x.reshape(-1), bins=bins, range=(0.0, 1.0))
    hist = hist.astype(np.float64)
    prob = hist / max(hist.sum(), 1.0)
    centers = (edges[:-1] + edges[1:]) * 0.5
    omega = np.cumsum(prob)
    mu = np.cumsum(prob * centers)
    mu_t = mu[-1]
    sigma_b = (mu_t * omega - mu) ** 2 / np.maximum(omega * (1.0 - omega), 1e-12)
    return float(centers[int(np.nanargmax(sigma_b))])


def remove_components(mask: np.ndarray, min_area: int, max_area: Optional[int] = None) -> np.ndarray:
    labels, count = ndi.label(mask)
    if count == 0:
        return mask.astype(bool)
    sizes = np.bincount(labels.ravel())
    keep = np.zeros_like(sizes, dtype=bool)
    keep[1:] = sizes[1:] >= min_area
    if max_area is not None:
        keep[1:] &= sizes[1:] <= max_area
    return keep[labels]


def make_lyso_mask(
    img: np.ndarray,
    radius: int,
    percentile: float,
    min_area: int,
    max_area: int,
    clahe: bool,
) -> tuple[np.ndarray, np.ndarray]:
    x = normalize01(img)
    if clahe and exposure is not None:
        x = exposure.equalize_adapthist(x, clip_limit=0.01).astype(np.float32)
    background = ndi.grey_opening(x, size=(radius * 2 + 1, radius * 2 + 1))
    enhanced = normalize01(np.clip(x - background, 0.0, None), low=0.0, high=99.9)
    enhanced = ndi.gaussian_filter(enhanced, sigma=0.35)
    threshold = max(np.percentile(enhanced, percentile), otsu_threshold(enhanced))
    mask = enhanced > threshold
    mask = remove_components(mask, min_area=min_area, max_area=max_area)
    mask = ndi.binary_fill_holes(mask)
    mask = ndi.binary_closing(mask, iterations=1)
    mask = remove_components(mask, min_area=min_area, max_area=max_area)
    return enhanced.astype(np.float32), mask.astype(np.uint8)


def make_er_mask(
    img: np.ndarray,
    percentile: float,
    min_area: int,
    close_iter: int,
    intensity_gate_percentile: float,
    otsu_scale: float,
) -> tuple[np.ndarray, np.ndarray]:
    x = normalize01(img)
    smooth = ndi.gaussian_filter(x, sigma=0.7)
    if frangi is not None:
        response = frangi(
            smooth,
            sigmas=(1.0, 1.6, 2.4, 3.2),
            alpha=0.5,
            beta=0.5,
            gamma=None,
            black_ridges=False,
        )
        # Use tubeness as the main ER cue. Mixing the raw intensity back in tends
        # to turn dense perinuclear ER into a large solid blob.
        enhanced = normalize01(response.astype(np.float32), low=0.0, high=99.8)
    else:
        enhanced = normalize01(smooth, low=0.0, high=99.8)

    threshold = max(np.percentile(enhanced, percentile), otsu_threshold(enhanced) * otsu_scale)
    intensity_gate = smooth > np.percentile(smooth, intensity_gate_percentile)
    mask = (enhanced > threshold) & intensity_gate
    if close_iter > 0:
        mask = ndi.binary_closing(mask, iterations=close_iter)
    mask = remove_components(mask, min_area=min_area)
    return enhanced.astype(np.float32), mask.astype(np.uint8)


def save_preview(
    stem: str,
    er_soft: np.ndarray,
    er_mask: np.ndarray,
    lyso_soft: np.ndarray,
    lyso_mask: np.ndarray,
    preview_dir: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(8, 8))
    items = [
        (er_soft, "ER enhanced"),
        (er_mask, "ER mask"),
        (lyso_soft, "Lyso enhanced"),
        (lyso_mask, "Lyso mask"),
    ]
    for ax, (img, title) in zip(axes.ravel(), items):
        ax.imshow(img, cmap="gray")
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    fig.suptitle(stem)
    fig.tight_layout()
    fig.savefig(preview_dir / f"{stem}_pseudolabel_preview.png", dpi=150)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create ER/Lyso pseudo-label masks from linear or NMF unmixing results.")
    parser.add_argument("--unmix_dir", required=True, type=Path, help="Root folder from run_linear_nmf_unmixing_2d.py.")
    parser.add_argument("--output_dir", required=True, type=Path)
    parser.add_argument("--method", choices=("nmf", "linear"), default="nmf")
    parser.add_argument("--er_percentile", type=float, default=82.0)
    parser.add_argument("--er_min_area", type=int, default=96)
    parser.add_argument("--er_close_iter", type=int, default=1)
    parser.add_argument("--er_intensity_gate_percentile", type=float, default=45.0)
    parser.add_argument("--er_otsu_scale", type=float, default=0.9)
    parser.add_argument("--lyso_radius", type=int, default=18)
    parser.add_argument("--lyso_percentile", type=float, default=94.0)
    parser.add_argument("--lyso_min_area", type=int, default=5)
    parser.add_argument("--lyso_max_area", type=int, default=2500)
    parser.add_argument("--lyso_clahe", action="store_true")
    parser.add_argument("--save_soft", action="store_true")
    parser.add_argument("--save_preview", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source_dir = args.unmix_dir / args.method
    mask_dir = args.output_dir / "masks"
    soft_dir = args.output_dir / "soft"
    preview_dir = args.output_dir / "preview"
    mask_dir.mkdir(parents=True, exist_ok=True)
    if args.save_soft:
        soft_dir.mkdir(parents=True, exist_ok=True)
    if args.save_preview:
        preview_dir.mkdir(parents=True, exist_ok=True)

    er_paths = sorted(source_dir.glob(f"*_er_{args.method}.tif"))
    if not er_paths:
        raise RuntimeError(f"No ER unmixing files found: {source_dir}")

    for er_path in er_paths:
        stem = er_path.name[: -len(f"_er_{args.method}.tif")]
        lyso_path = source_dir / f"{stem}_lyso_{args.method}.tif"
        if not lyso_path.exists():
            raise FileNotFoundError(lyso_path)

        er = tifffile.imread(str(er_path)).astype(np.float32)
        lyso = tifffile.imread(str(lyso_path)).astype(np.float32)

        er_soft, er_mask = make_er_mask(
            er,
            percentile=args.er_percentile,
            min_area=args.er_min_area,
            close_iter=args.er_close_iter,
            intensity_gate_percentile=args.er_intensity_gate_percentile,
            otsu_scale=args.er_otsu_scale,
        )
        lyso_soft, lyso_mask = make_lyso_mask(
            lyso,
            radius=args.lyso_radius,
            percentile=args.lyso_percentile,
            min_area=args.lyso_min_area,
            max_area=args.lyso_max_area,
            clahe=args.lyso_clahe,
        )

        tifffile.imwrite(str(mask_dir / f"{stem}_er_mask.tif"), er_mask.astype(np.uint8))
        tifffile.imwrite(str(mask_dir / f"{stem}_lyso_mask.tif"), lyso_mask.astype(np.uint8))
        if args.save_soft:
            tifffile.imwrite(str(soft_dir / f"{stem}_er_soft.tif"), er_soft.astype(np.float32))
            tifffile.imwrite(str(soft_dir / f"{stem}_lyso_soft.tif"), lyso_soft.astype(np.float32))
        if args.save_preview:
            save_preview(stem, er_soft, er_mask, lyso_soft, lyso_mask, preview_dir)

        print(
            f"{stem}: er_fg={er_mask.mean():.4f}, lyso_fg={lyso_mask.mean():.4f}, "
            f"method={args.method}"
        )

    print(f"Done. Output dir: {args.output_dir}")


if __name__ == "__main__":
    main()
