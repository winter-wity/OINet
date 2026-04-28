import argparse
import json
import os
from typing import Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from aicsimageio import AICSImage
from PIL import Image
from skimage import filters, morphology


NOTEBOOK_CHANNEL_ORDER: List[Tuple[str, int]] = [
    ("lysosome", 0),
    ("mitochondria", 5),
    ("endoplasmic_reticulum", 3),
    ("peroxisome", 1),
    ("golgi_clustered", 4),
    ("lipid_droplet", 2),
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Export weak-supervision CZI channels into the Mathematica baseline notebook TIFF layout."
    )
    parser.add_argument("--project_root", default=r"G:\OINet")
    parser.add_argument("--data_folder", default=None)
    parser.add_argument("--raw_path", default=None)
    parser.add_argument("--unmixed_path", default=None)
    parser.add_argument(
        "--output_dir",
        default=None,
        help="Output folder that will contain *ch00.tif ... *ch05.tif plus one *mask.tif.",
    )
    parser.add_argument(
        "--timepoints",
        nargs="*",
        type=int,
        default=None,
        help="Specific timepoints to export. Defaults to all timepoints.",
    )
    parser.add_argument(
        "--clip_percentile",
        type=float,
        default=99.9,
        help="Per-channel percentile used for uint8 scaling.",
    )
    parser.add_argument(
        "--mask_threshold_scale",
        type=float,
        default=0.85,
        help="Scale factor applied to the Otsu threshold when deriving the cell mask.",
    )
    return parser.parse_args()


def resolve_dataset_paths(project_root: str, data_folder=None, raw_path=None, unmixed_path=None):
    if raw_path and unmixed_path:
        return raw_path, unmixed_path, data_folder or os.path.dirname(raw_path)

    dataset_root = data_folder or os.path.join(project_root, "Dateset")
    if not os.path.isdir(dataset_root):
        raise FileNotFoundError(f"Dataset folder not found: {dataset_root}")

    czi_files = []
    for dirpath, _, filenames in os.walk(dataset_root):
        for filename in filenames:
            if filename.lower().endswith(".czi"):
                czi_files.append(os.path.join(dirpath, filename))

    if not czi_files:
        raise FileNotFoundError(f"No CZI files found under {dataset_root}")

    if raw_path is None:
        raw_candidates = [
            path for path in czi_files
            if "linear unmixing" not in os.path.basename(path).lower()
        ]
        if not raw_candidates:
            raise FileNotFoundError("Could not infer raw CZI file.")
        raw_path = sorted(raw_candidates)[0]

    if unmixed_path is None:
        unmixed_candidates = [
            path for path in czi_files
            if "linear unmixing" in os.path.basename(path).lower()
        ]
        if not unmixed_candidates:
            raise FileNotFoundError("Could not infer linear-unmixing CZI file.")
        unmixed_path = sorted(unmixed_candidates)[0]

    return raw_path, unmixed_path, os.path.dirname(raw_path)


def ensure_uint8(image: np.ndarray) -> np.ndarray:
    image = np.clip(image, 0, 255)
    return image.astype(np.uint8)


def compute_channel_clip_values(
    unmixed_img: AICSImage,
    timepoints: Sequence[int],
    clip_percentile: float,
) -> Dict[str, float]:
    clip_values: Dict[str, float] = {}
    for notebook_idx, (channel_name, source_idx) in enumerate(NOTEBOOK_CHANNEL_ORDER):
        del notebook_idx
        per_t_percentiles = []
        for timepoint in timepoints:
            data_t = unmixed_img.get_image_data("CYX", T=timepoint)
            channel = data_t[source_idx].astype(np.float32)
            per_t_percentiles.append(float(np.percentile(channel, clip_percentile)))
        clip_value = max(max(per_t_percentiles), 1.0)
        clip_values[channel_name] = clip_value
    return clip_values


def export_channels(
    unmixed_img: AICSImage,
    timepoints: Sequence[int],
    output_dir: str,
    clip_values: Dict[str, float],
):
    for timepoint in timepoints:
        data_t = unmixed_img.get_image_data("CYX", T=timepoint)
        stem = f"astro_control_13_linearunmix_t{timepoint:03d}"
        for notebook_idx, (channel_name, source_idx) in enumerate(NOTEBOOK_CHANNEL_ORDER):
            channel = data_t[source_idx].astype(np.float32)
            scaled = np.clip(channel / max(clip_values[channel_name], 1e-6), 0.0, 1.0)
            image_uint8 = ensure_uint8(np.round(scaled * 255.0))
            filename = f"{stem}_ch{notebook_idx:02d}.tif"
            Image.fromarray(image_uint8).save(os.path.join(output_dir, filename))


def build_cell_mask(
    raw_img: AICSImage,
    timepoints: Sequence[int],
    output_dir: str,
    threshold_scale: float,
) -> Dict[str, float]:
    accumulator = None
    for timepoint in timepoints:
        raw_t = raw_img.get_image_data("CYX", T=timepoint).astype(np.float32)
        mean_image = raw_t.mean(axis=0)
        accumulator = mean_image if accumulator is None else accumulator + mean_image

    mean_image = accumulator / max(1, len(timepoints))
    mean_image = mean_image / max(float(mean_image.max()), 1e-6)
    smoothed = filters.gaussian(mean_image, sigma=3.0, preserve_range=True)
    otsu_threshold = float(filters.threshold_otsu(smoothed))
    inside_mask = smoothed > (otsu_threshold * float(threshold_scale))
    inside_mask = morphology.binary_closing(inside_mask, morphology.disk(7))
    inside_mask = morphology.remove_small_objects(inside_mask, min_size=8000)
    inside_mask = morphology.remove_small_holes(inside_mask, area_threshold=12000)

    labeled = morphology.label(inside_mask)
    if labeled.max() > 0:
        region_labels, region_counts = np.unique(labeled[labeled > 0], return_counts=True)
        largest_label = int(region_labels[np.argmax(region_counts)])
        inside_mask = labeled == largest_label

    outside_white_mask = np.where(inside_mask, 0, 255).astype(np.uint8)
    mask_path = os.path.join(output_dir, "astro_control_13_mask.tif")
    Image.fromarray(outside_white_mask).save(mask_path)
    meta_dir = os.path.join(output_dir, "_meta")
    os.makedirs(meta_dir, exist_ok=True)

    plt.figure(figsize=(6, 6))
    plt.imshow(outside_white_mask, cmap="gray")
    plt.title("baseline notebook mask (white=outside, black=cell)")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(meta_dir, "mask_preview.png"), dpi=150)
    plt.close()

    return {
        "otsu_threshold": otsu_threshold,
        "threshold_scale": float(threshold_scale),
        "inside_ratio": float(np.mean(inside_mask)),
        "outside_ratio": float(np.mean(~inside_mask)),
        "mask_path": mask_path,
    }


def save_preview(
    output_dir: str,
    exported_timepoint: int,
):
    meta_dir = os.path.join(output_dir, "_meta")
    os.makedirs(meta_dir, exist_ok=True)
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    axes = axes.ravel()
    stem = f"astro_control_13_linearunmix_t{exported_timepoint:03d}"
    for idx, (channel_name, _) in enumerate(NOTEBOOK_CHANNEL_ORDER):
        image_path = os.path.join(output_dir, f"{stem}_ch{idx:02d}.tif")
        image = np.array(Image.open(image_path))
        axes[idx].imshow(image, cmap="magma", vmin=0, vmax=255)
        axes[idx].set_title(f"ch{idx:02d} {channel_name}")
        axes[idx].axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(meta_dir, f"{stem}_preview.png"), dpi=150)
    plt.close(fig)


def main():
    args = parse_args()
    raw_path, unmixed_path, dataset_folder = resolve_dataset_paths(
        args.project_root,
        data_folder=args.data_folder,
        raw_path=args.raw_path,
        unmixed_path=args.unmixed_path,
    )

    raw_img = AICSImage(raw_path)
    unmixed_img = AICSImage(unmixed_path)
    total_timepoints = int(raw_img.dims.T)
    timepoints = args.timepoints if args.timepoints else list(range(total_timepoints))

    dataset_name = os.path.splitext(os.path.basename(unmixed_path))[0].replace(" ", "_")
    output_dir = args.output_dir or os.path.join(
        args.project_root, "baseline_notebook_inputs", dataset_name
    )
    os.makedirs(output_dir, exist_ok=True)
    meta_dir = os.path.join(output_dir, "_meta")
    os.makedirs(meta_dir, exist_ok=True)

    clip_values = compute_channel_clip_values(unmixed_img, timepoints, args.clip_percentile)
    export_channels(unmixed_img, timepoints, output_dir, clip_values)
    mask_info = build_cell_mask(raw_img, timepoints, output_dir, args.mask_threshold_scale)
    save_preview(output_dir, exported_timepoint=timepoints[0])

    manifest = {
        "raw_path": raw_path,
        "unmixed_path": unmixed_path,
        "dataset_folder": dataset_folder,
        "output_dir": output_dir,
        "timepoints": list(timepoints),
        "clip_percentile": float(args.clip_percentile),
        "channel_mapping": [
            {
                "notebook_channel_index": idx,
                "notebook_filename_suffix": f"ch{idx:02d}",
                "semantic_name": channel_name,
                "source_unmixed_channel_index": source_idx,
                "clip_value": float(clip_values[channel_name]),
            }
            for idx, (channel_name, source_idx) in enumerate(NOTEBOOK_CHANNEL_ORDER)
        ],
        "mask_info": mask_info,
    }

    manifest_path = os.path.join(meta_dir, "baseline_notebook_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, ensure_ascii=False)

    print("=" * 60)
    print("baseline notebook input export completed")
    print("=" * 60)
    print(f"raw_path: {raw_path}")
    print(f"unmixed_path: {unmixed_path}")
    print(f"output_dir: {output_dir}")
    print(f"timepoints exported: {len(timepoints)}")
    print(f"mask inside ratio: {mask_info['inside_ratio']:.4f}")
    print(f"preview: {os.path.join(meta_dir, f'astro_control_13_linearunmix_t{timepoints[0]:03d}_preview.png')}")


if __name__ == "__main__":
    main()
