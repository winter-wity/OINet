import argparse
import re
from pathlib import Path

import numpy as np
import tifffile
from sklearn.decomposition import NMF


INPUT_RE = re.compile(r"^COS7_LYSO_MITO_(\d+)H_(\d+)\.tif$", re.IGNORECASE)


def sample_key(path: Path) -> str:
    match = INPUT_RE.match(path.name)
    if not match:
        raise ValueError(f"Unexpected input filename: {path.name}")
    hour, idx = match.groups()
    return f"cos7{hour}h{idx}"


def read_two_channel_tif(path: Path) -> np.ndarray:
    arr = tifffile.imread(str(path)).astype(np.float32)
    if arr.ndim != 3:
        raise ValueError(f"Expected 2-channel tif, got shape {arr.shape}: {path}")
    if arr.shape[0] == 2:
        return arr
    if arr.shape[-1] == 2:
        return np.moveaxis(arr, -1, 0)
    raise ValueError(f"Cannot infer channel axis from shape {arr.shape}: {path}")


def normalize_cyx(arr: np.ndarray, low: float = 0.5, high: float = 99.8) -> np.ndarray:
    out = np.zeros_like(arr, dtype=np.float32)
    for c in range(arr.shape[0]):
        lo, hi = np.percentile(arr[c], [low, high])
        if hi <= lo:
            continue
        out[c] = np.clip((arr[c] - lo) / (hi - lo), 0.0, 1.0)
    return out


def reorder_by_correlation(original_cyx: np.ndarray, components_cyx: np.ndarray) -> np.ndarray:
    orig = original_cyx.reshape(2, -1)
    comp = components_cyx.reshape(2, -1)
    corr = np.zeros((2, 2), dtype=np.float32)
    for i in range(2):
        for j in range(2):
            oi = orig[i] - orig[i].mean()
            cj = comp[j] - comp[j].mean()
            denom = np.sqrt(np.sum(oi * oi) * np.sum(cj * cj)) + 1e-8
            corr[i, j] = float(np.sum(oi * cj) / denom)
    # Two components only: choose mapping with larger diagonal correlation.
    if corr[0, 0] + corr[1, 1] >= corr[0, 1] + corr[1, 0]:
        return components_cyx
    return components_cyx[[1, 0]]


def nmf_unmix_mito(image_cyx: np.ndarray, fit_pixels: int, max_iter: int, seed: int) -> np.ndarray:
    norm = normalize_cyx(image_cyx)
    _, h, w = norm.shape
    pixels = np.moveaxis(norm, 0, -1).reshape(-1, 2)
    valid = pixels.max(axis=1) > 1e-6
    valid_pixels = pixels[valid]
    if valid_pixels.size == 0:
        return np.zeros((h, w), dtype=np.float32)

    rng = np.random.default_rng(seed)
    if len(valid_pixels) > fit_pixels:
        idx = rng.choice(len(valid_pixels), size=fit_pixels, replace=False)
        fit = valid_pixels[idx]
    else:
        fit = valid_pixels

    model = NMF(n_components=2, init="nndsvda", random_state=seed, max_iter=max_iter, solver="cd")
    model.fit(fit)

    abundance = np.zeros((pixels.shape[0], 2), dtype=np.float32)
    batch = 250000
    for start in range(0, pixels.shape[0], batch):
        end = min(start + batch, pixels.shape[0])
        abundance[start:end] = model.transform(pixels[start:end]).astype(np.float32)
    components = abundance.reshape(h, w, 2).transpose(2, 0, 1)
    components = reorder_by_correlation(norm, components)
    mito = components[1]
    lo, hi = np.percentile(mito, [0.0, 99.8])
    if hi > lo:
        mito = np.clip((mito - lo) / (hi - lo), 0.0, 1.0)
    return mito.astype(np.float32)


def parse_args():
    parser = argparse.ArgumentParser(description="Prepare downstream inputs: lyso background-subtracted + mito NMF.")
    parser.add_argument("--input_dir", required=True, type=Path)
    parser.add_argument("--lyso_bgsub_dir", required=True, type=Path)
    parser.add_argument("--output_dir", required=True, type=Path)
    parser.add_argument("--fit_pixels", type=int, default=200000)
    parser.add_argument("--max_iter", type=int, default=800)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    input_paths = sorted(p for p in args.input_dir.glob("*.tif") if INPUT_RE.match(p.name))
    if not input_paths:
        raise RuntimeError(f"No COS7 input tif files found in {args.input_dir}")

    for input_path in input_paths:
        key = sample_key(input_path)
        lyso_path = args.lyso_bgsub_dir / f"{key}lyso_bgsub.tif"
        if not lyso_path.exists():
            raise FileNotFoundError(lyso_path)

        lyso = tifffile.imread(str(lyso_path)).astype(np.float32)
        mito = nmf_unmix_mito(
            read_two_channel_tif(input_path),
            fit_pixels=args.fit_pixels,
            max_iter=args.max_iter,
            seed=args.seed,
        )

        tifffile.imwrite(str(args.output_dir / f"{key}lyso_bgsub.tif"), lyso.astype(np.float32))
        tifffile.imwrite(str(args.output_dir / f"{key}mito_nmf.tif"), mito.astype(np.float32))
        print(f"Prepared: {key}")

    print(f"Done. Output dir: {args.output_dir}")


if __name__ == "__main__":
    main()
