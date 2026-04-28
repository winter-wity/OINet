import argparse
import csv
from pathlib import Path

import numpy as np
import tifffile
from sklearn.decomposition import NMF


def read_two_channel_tif(path: Path) -> np.ndarray:
    arr = tifffile.imread(str(path)).astype(np.float32)
    if arr.ndim != 3:
        raise ValueError(f"Expected 2-channel 2D tif, got shape {arr.shape}: {path}")
    if arr.shape[0] == 2:
        return arr
    if arr.shape[-1] == 2:
        return np.moveaxis(arr, -1, 0)
    raise ValueError(f"Cannot infer channel axis from shape {arr.shape}: {path}")


def robust_normalize_cyx(arr: np.ndarray, low: float = 0.5, high: float = 99.8) -> np.ndarray:
    out = np.zeros_like(arr, dtype=np.float32)
    for c in range(arr.shape[0]):
        lo, hi = np.percentile(arr[c], [low, high])
        if hi > lo:
            out[c] = np.clip((arr[c] - lo) / (hi - lo), 0.0, 1.0)
    return out


def rescale_01(x: np.ndarray, high: float = 99.8) -> np.ndarray:
    lo, hi = np.percentile(x, [0.0, high])
    if hi <= lo:
        return np.zeros_like(x, dtype=np.float32)
    return np.clip((x - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


def reorder_by_correlation(original_cyx: np.ndarray, components_cyx: np.ndarray) -> np.ndarray:
    orig = original_cyx.reshape(2, -1)
    comp = components_cyx.reshape(2, -1)
    corr = np.zeros((2, 2), dtype=np.float32)
    for i in range(2):
        oi = orig[i] - orig[i].mean()
        oi_norm = np.sqrt(np.sum(oi * oi)) + 1e-8
        for j in range(2):
            cj = comp[j] - comp[j].mean()
            cj_norm = np.sqrt(np.sum(cj * cj)) + 1e-8
            corr[i, j] = float(np.sum(oi * cj) / (oi_norm * cj_norm))
    if corr[0, 0] + corr[1, 1] >= corr[0, 1] + corr[1, 0]:
        return components_cyx
    return components_cyx[[1, 0]]


def _estimate_single_crosstalk(
    source: np.ndarray,
    other: np.ndarray,
    dominant_percentile: float,
    dominance_ratio: float,
) -> tuple[float, int]:
    eps = 1e-8
    threshold = np.percentile(source, dominant_percentile)
    mask = (source >= threshold) & (source >= dominance_ratio * np.maximum(other, eps))
    count = int(mask.sum())

    if count < 64:
        threshold = np.percentile(source, max(95.0, dominant_percentile - 2.5))
        mask = (source >= threshold) & (source >= max(1.8, dominance_ratio - 0.7) * np.maximum(other, eps))
        count = int(mask.sum())

    if count == 0:
        return 0.0, 0

    ratio = other[mask] / np.maximum(source[mask], eps)
    value = float(np.median(ratio))
    return float(np.clip(value, 0.0, 0.95)), count


def estimate_linear_mixing_matrix(
    image_cyx: np.ndarray,
    dominant_percentile: float,
    dominance_ratio: float,
) -> tuple[np.ndarray, dict[str, float]]:
    norm = robust_normalize_cyx(image_cyx)
    c10, n0 = _estimate_single_crosstalk(norm[0], norm[1], dominant_percentile, dominance_ratio)
    c01, n1 = _estimate_single_crosstalk(norm[1], norm[0], dominant_percentile, dominance_ratio)

    matrix = np.array([[1.0, c01], [c10, 1.0]], dtype=np.float32)
    det = float(np.linalg.det(matrix))
    if abs(det) < 1e-4:
        c10 = min(c10, 0.45)
        c01 = min(c01, 0.45)
        matrix = np.array([[1.0, c01], [c10, 1.0]], dtype=np.float32)
        det = float(np.linalg.det(matrix))

    info = {
        "crosstalk_0_to_1": c10,
        "crosstalk_1_to_0": c01,
        "pure_pixels_ch0": float(n0),
        "pure_pixels_ch1": float(n1),
        "determinant": det,
    }
    return matrix, info


def linear_unmix(image_cyx: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    norm = robust_normalize_cyx(image_cyx)
    pixels = np.moveaxis(norm, 0, -1).reshape(-1, 2)
    inv = np.linalg.inv(matrix).astype(np.float32)
    unmixed = pixels @ inv.T
    unmixed = np.clip(unmixed, 0.0, None)
    components = unmixed.reshape(norm.shape[1], norm.shape[2], 2).transpose(2, 0, 1)
    components = reorder_by_correlation(norm, components)
    return np.stack([rescale_01(components[0]), rescale_01(components[1])], axis=0)


def nmf_unmix(image_cyx: np.ndarray, fit_pixels: int, max_iter: int, seed: int) -> np.ndarray:
    norm = robust_normalize_cyx(image_cyx)
    _, h, w = norm.shape
    pixels = np.moveaxis(norm, 0, -1).reshape(-1, 2)
    valid = pixels.max(axis=1) > 1e-6
    valid_pixels = pixels[valid]
    if valid_pixels.size == 0:
        return np.zeros((2, h, w), dtype=np.float32)

    rng = np.random.default_rng(seed)
    if len(valid_pixels) > fit_pixels:
        idx = rng.choice(len(valid_pixels), size=fit_pixels, replace=False)
        fit = valid_pixels[idx]
    else:
        fit = valid_pixels

    model = NMF(
        n_components=2,
        init="nndsvda",
        random_state=seed,
        max_iter=max_iter,
        solver="cd",
    )
    model.fit(fit)

    abundance = np.zeros((pixels.shape[0], 2), dtype=np.float32)
    batch = 250000
    for start in range(0, pixels.shape[0], batch):
        end = min(start + batch, pixels.shape[0])
        abundance[start:end] = model.transform(pixels[start:end]).astype(np.float32)

    components = abundance.reshape(h, w, 2).transpose(2, 0, 1)
    components = reorder_by_correlation(norm, components)
    return np.stack([rescale_01(components[0]), rescale_01(components[1])], axis=0)


def difference_metrics(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    flat_a = a.reshape(-1).astype(np.float64)
    flat_b = b.reshape(-1).astype(np.float64)
    if flat_a.std() < 1e-8 or flat_b.std() < 1e-8:
        corr = 0.0
    else:
        corr = float(np.corrcoef(flat_a, flat_b)[0, 1])
    mse = float(np.mean((flat_a - flat_b) ** 2))
    return corr, mse


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run estimated linear unmixing and NMF unmixing for 2-channel 2D TIFF images."
    )
    parser.add_argument("--input_dir", required=True, type=Path, help="Folder with 2-channel TIFF files.")
    parser.add_argument("--output_dir", required=True, type=Path, help="Root output folder.")
    parser.add_argument(
        "--channel_names",
        nargs=2,
        default=("lyso", "er"),
        metavar=("CH0_NAME", "CH1_NAME"),
        help="Output names for the two channels, in input order.",
    )
    parser.add_argument("--input_pattern", default="*.tif", help="Glob pattern for input files.")
    parser.add_argument("--dominant_percentile", type=float, default=99.5)
    parser.add_argument("--dominance_ratio", type=float, default=2.5)
    parser.add_argument("--fit_pixels", type=int, default=200000)
    parser.add_argument("--max_iter", type=int, default=800)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save_inputs", action="store_true", help="Also save normalized input channels.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_paths = sorted(args.input_dir.glob(args.input_pattern))
    input_paths = [p for p in input_paths if p.is_file()]
    if not input_paths:
        raise RuntimeError(f"No input files found: {args.input_dir / args.input_pattern}")

    linear_dir = args.output_dir / "linear"
    nmf_dir = args.output_dir / "nmf"
    input_dir = args.output_dir / "input_normalized"
    report_dir = args.output_dir / "reports"
    linear_dir.mkdir(parents=True, exist_ok=True)
    nmf_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    if args.save_inputs:
        input_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, float | str]] = []
    ch0_name, ch1_name = args.channel_names

    for path in input_paths:
        image_cyx = read_two_channel_tif(path)
        norm = robust_normalize_cyx(image_cyx)

        matrix, info = estimate_linear_mixing_matrix(
            image_cyx,
            dominant_percentile=args.dominant_percentile,
            dominance_ratio=args.dominance_ratio,
        )
        linear = linear_unmix(image_cyx, matrix)
        nmf = nmf_unmix(
            image_cyx,
            fit_pixels=args.fit_pixels,
            max_iter=args.max_iter,
            seed=args.seed,
        )

        stem = path.stem
        tifffile.imwrite(str(linear_dir / f"{stem}_{ch0_name}_linear.tif"), linear[0].astype(np.float32))
        tifffile.imwrite(str(linear_dir / f"{stem}_{ch1_name}_linear.tif"), linear[1].astype(np.float32))
        tifffile.imwrite(str(nmf_dir / f"{stem}_{ch0_name}_nmf.tif"), nmf[0].astype(np.float32))
        tifffile.imwrite(str(nmf_dir / f"{stem}_{ch1_name}_nmf.tif"), nmf[1].astype(np.float32))

        if args.save_inputs:
            tifffile.imwrite(str(input_dir / f"{stem}_{ch0_name}_input.tif"), norm[0].astype(np.float32))
            tifffile.imwrite(str(input_dir / f"{stem}_{ch1_name}_input.tif"), norm[1].astype(np.float32))

        corr0, mse0 = difference_metrics(linear[0], nmf[0])
        corr1, mse1 = difference_metrics(linear[1], nmf[1])
        rows.append(
            {
                "file": path.name,
                "shape": f"{image_cyx.shape}",
                "crosstalk_0_to_1": info["crosstalk_0_to_1"],
                "crosstalk_1_to_0": info["crosstalk_1_to_0"],
                "pure_pixels_ch0": info["pure_pixels_ch0"],
                "pure_pixels_ch1": info["pure_pixels_ch1"],
                "determinant": info["determinant"],
                f"{ch0_name}_linear_vs_nmf_corr": corr0,
                f"{ch0_name}_linear_vs_nmf_mse": mse0,
                f"{ch1_name}_linear_vs_nmf_corr": corr1,
                f"{ch1_name}_linear_vs_nmf_mse": mse1,
            }
        )
        print(
            f"{path.name}: linear matrix=[[1,{info['crosstalk_1_to_0']:.4f}],"
            f"[{info['crosstalk_0_to_1']:.4f},1]]"
        )

    summary_path = report_dir / "unmixing_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"Done. Output root: {args.output_dir}")
    print(f"Summary CSV: {summary_path}")


if __name__ == "__main__":
    main()
