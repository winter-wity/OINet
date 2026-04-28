"""
Unified dataset and pipeline diagnostics for the unmixing module.

This script replaces the old:
- check_dataset_size.py
- validate_pipeline.py

Goals:
1. Resolve the active dataset automatically.
2. Inspect raw / weak-supervision CZI structure.
3. Save lightweight preview figures.
4. Verify dataset splitting and DataLoader behavior.
5. Run a minimal forward / loss / backward / optimizer step check.
"""

from __future__ import annotations

import argparse
import glob
import os
import random
import sys
from typing import Any

import matplotlib
import numpy as np
import torch
from aicsimageio import AICSImage

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Unified diagnostics for the organelle unmixing dataset.")
    parser.add_argument("--project_root", default=r"G:\OINet", help="Project root directory.")
    parser.add_argument("--data_folder", default=None, help="Optional explicit dataset folder.")
    parser.add_argument("--raw_path", default=None, help="Optional explicit raw CZI path.")
    parser.add_argument("--unmixed_path", default=None, help="Optional explicit unmixed CZI path.")
    parser.add_argument("--sample_timepoint", type=int, default=0, help="Timepoint used for preview and sanity checks.")
    parser.add_argument("--patch_size", type=int, default=256, help="Patch size for loader / forward checks.")
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size for loader / forward checks.")
    parser.add_argument(
        "--num_patches_per_timepoint",
        type=int,
        default=10,
        help="Patches sampled per timepoint when building the training dataset.",
    )
    parser.add_argument(
        "--train_timepoint_end",
        type=int,
        default=48,
        help="Training split uses timepoints [0, train_timepoint_end).",
    )
    parser.add_argument("--normalize_value", type=float, default=3373.0, help="Normalization divisor.")
    parser.add_argument("--output_dir", default=None, help="Output directory for plots.")
    parser.add_argument(
        "--model_variant",
        choices=["baseline", "draft"],
        default="baseline",
        help="Model variant used for forward / backward checks.",
    )
    parser.add_argument(
        "--skip_training_check",
        action="store_true",
        help="Skip backward pass and optimizer-step verification.",
    )
    parser.add_argument(
        "--full_loader_check",
        action="store_true",
        help="Instantiate OrganelleDataModule and run the full loader check. This can require large RAM.",
    )
    return parser.parse_args()


def resolve_dataset_paths(
    project_root: str,
    data_folder: str | None = None,
    raw_path: str | None = None,
    unmixed_path: str | None = None,
) -> tuple[str, str, str]:
    if raw_path and unmixed_path:
        return raw_path, unmixed_path, data_folder or os.path.dirname(raw_path)

    if data_folder is None:
        dataset_root = os.path.join(project_root, "Dateset")
        subdirs = [path for path in glob.glob(os.path.join(dataset_root, "*")) if os.path.isdir(path)]
        if not subdirs:
            raise FileNotFoundError(f"No dataset folder found under {dataset_root}")
        if len(subdirs) > 1:
            raise FileNotFoundError(
                f"Multiple dataset folders found under {dataset_root}; please pass --data_folder explicitly."
            )
        data_folder = subdirs[0]

    czi_files = sorted(glob.glob(os.path.join(data_folder, "*.czi")))
    if not czi_files:
        raise FileNotFoundError(f"No .czi files found under {data_folder}")

    unmixed_keywords = ("linear unmixing", "linear-unmixing", "unmixed", "unmix", "解混")
    raw_keywords = ("raw", "control", "original", "原始")

    if unmixed_path is None:
        unmixed_candidates = [
            path
            for path in czi_files
            if any(keyword in os.path.basename(path).lower() for keyword in unmixed_keywords)
        ]
        if unmixed_candidates:
            unmixed_path = unmixed_candidates[0]

    if raw_path is None:
        raw_candidates = [
            path
            for path in czi_files
            if path != unmixed_path and any(keyword in os.path.basename(path).lower() for keyword in raw_keywords)
        ]
        if raw_candidates:
            raw_path = raw_candidates[0]

    if unmixed_path is None:
        fallback = [path for path in czi_files if path != raw_path]
        if not fallback:
            raise FileNotFoundError("Could not infer unmixed supervision file; please pass --unmixed_path.")
        unmixed_path = fallback[0]

    if raw_path is None:
        fallback = [path for path in czi_files if path != unmixed_path]
        if not fallback:
            raise FileNotFoundError("Could not infer raw input file; please pass --raw_path.")
        raw_path = fallback[0]

    return raw_path, unmixed_path, data_folder


def dims_to_dict(img: AICSImage) -> dict[str, int]:
    return {axis: int(size) for axis, size in zip(img.dims.order, img.shape)}


def load_sample_cyx(img: AICSImage, sample_timepoint: int = 0) -> np.ndarray:
    axes = dims_to_dict(img)
    indexers: dict[str, int] = {}
    if "T" in axes:
        indexers["T"] = max(0, min(sample_timepoint, axes["T"] - 1))
    if "Z" in axes:
        indexers["Z"] = 0
    if "S" in axes:
        indexers["S"] = 0
    return np.asarray(img.get_image_data("CYX", **indexers))


def ensure_output_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def summarize_channel_stats(data_cyx: np.ndarray) -> list[dict[str, float]]:
    stats: list[dict[str, float]] = []
    for channel_idx in range(data_cyx.shape[0]):
        channel = data_cyx[channel_idx]
        stats.append(
            {
                "min": float(channel.min()),
                "max": float(channel.max()),
                "mean": float(channel.mean()),
                "std": float(channel.std()),
                "nonzero_ratio": float((channel > 0).mean()),
            }
        )
    return stats


def analyze_czi_file(file_path: str, label: str, sample_timepoint: int = 0) -> dict[str, Any] | None:
    print(f"\n{'=' * 72}")
    print(f"分析: {label}")
    print(f"{'=' * 72}")

    if not os.path.exists(file_path):
        print(f"[ERROR] 文件不存在: {file_path}")
        return None

    try:
        img = AICSImage(file_path)
        axes = dims_to_dict(img)
        data_cyx = load_sample_cyx(img, sample_timepoint=sample_timepoint)
        channel_stats = summarize_channel_stats(data_cyx)

        print(f"[OK] 文件路径: {file_path}")
        print(f"维度顺序: {img.dims.order}")
        print(f"完整形状: {img.shape}")
        print(f"轴尺寸: {axes}")
        print(f"采样时间点: T={min(sample_timepoint, max(axes.get('T', 1) - 1, 0))}")
        print(f"样例形状 (C, Y, X): {data_cyx.shape}")
        print(f"数据类型: {data_cyx.dtype}")
        print(f"样例范围: [{data_cyx.min():.4f}, {data_cyx.max():.4f}]")
        print(f"样例均值: {data_cyx.mean():.4f}")
        print(f"样例标准差: {data_cyx.std():.4f}")
        print(f"样例非零比例: {(data_cyx > 0).mean() * 100:.2f}%")

        print("\n通道统计:")
        for idx, stats in enumerate(channel_stats):
            print(
                f"  c{idx}: min={stats['min']:.4f}, max={stats['max']:.4f}, "
                f"mean={stats['mean']:.4f}, std={stats['std']:.4f}, nz={stats['nonzero_ratio']:.4f}"
            )

        return {
            "path": file_path,
            "axes": axes,
            "shape": tuple(int(x) for x in data_cyx.shape),
            "dtype": str(data_cyx.dtype),
            "sample_timepoint": int(min(sample_timepoint, max(axes.get("T", 1) - 1, 0))),
            "data": data_cyx,
            "channel_stats": channel_stats,
        }
    except Exception as exc:
        print(f"[ERROR] 读取失败: {exc}")
        return None


def compare_datasets(raw_info: dict[str, Any] | None, unmixed_info: dict[str, Any] | None) -> None:
    print(f"\n{'=' * 72}")
    print("数据集对比")
    print(f"{'=' * 72}")

    if raw_info is None or unmixed_info is None:
        print("[ERROR] 数据不完整，无法对比")
        return

    raw_data = raw_info["data"]
    unmixed_data = unmixed_info["data"]

    print(f"原始样例形状: {raw_data.shape} (C, Y, X)")
    print(f"解混样例形状: {unmixed_data.shape} (C, Y, X)")
    print(f"空间尺寸一致: {raw_data.shape[1:] == unmixed_data.shape[1:]}")
    print(f"原始通道数: {raw_data.shape[0]}")
    print(f"解混通道数: {unmixed_data.shape[0]}")

    raw_max = float(raw_data.max())
    if raw_max > 0:
        raw_norm = raw_data.astype(np.float32) / raw_max
        unmixed_norm = unmixed_data.astype(np.float32) / raw_max
        print(f"原始归一化范围: [{raw_norm.min():.4f}, {raw_norm.max():.4f}]")
        print(f"解混归一化范围: [{unmixed_norm.min():.4f}, {unmixed_norm.max():.4f}]")

    print("\n解混通道均值:")
    unmixed_means = [stats["mean"] for stats in unmixed_info["channel_stats"]]
    print("  " + " | ".join(f"c{i}={value:.4f}" for i, value in enumerate(unmixed_means)))


def visualize_data(
    raw_info: dict[str, Any] | None,
    unmixed_info: dict[str, Any] | None,
    output_dir: str,
) -> None:
    print(f"\n{'=' * 72}")
    print("数据可视化")
    print(f"{'=' * 72}")

    if raw_info is None or unmixed_info is None:
        print("[ERROR] 数据不完整，无法可视化")
        return

    raw_data = raw_info["data"]
    unmixed_data = unmixed_info["data"]
    ensure_output_dir(output_dir)

    preview_path = os.path.join(output_dir, "dataset_visualization.png")
    hist_path = os.path.join(output_dir, "dataset_histogram.png")

    raw_preview_channels = min(4, raw_data.shape[0])
    unmixed_preview_channels = min(4, unmixed_data.shape[0])
    cols = max(raw_preview_channels, unmixed_preview_channels)
    fig, axes = plt.subplots(2, cols, figsize=(4 * cols, 8))
    if cols == 1:
        axes = np.array([[axes[0]], [axes[1]]])

    for col in range(cols):
        ax_raw = axes[0, col]
        ax_unmixed = axes[1, col]

        if col < raw_preview_channels:
            raw_channel = raw_data[col]
            im = ax_raw.imshow(raw_channel, cmap="viridis")
            ax_raw.set_title(f"Raw c{col}")
            ax_raw.axis("off")
            plt.colorbar(im, ax=ax_raw, fraction=0.046, pad=0.04)
        else:
            ax_raw.axis("off")

        if col < unmixed_preview_channels:
            unmixed_channel = unmixed_data[col]
            im = ax_unmixed.imshow(unmixed_channel, cmap="viridis")
            ax_unmixed.set_title(f"Unmixed c{col}")
            ax_unmixed.axis("off")
            plt.colorbar(im, ax=ax_unmixed, fraction=0.046, pad=0.04)
        else:
            ax_unmixed.axis("off")

    plt.tight_layout()
    plt.savefig(preview_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] 保存预览图: {preview_path}")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].hist(raw_data.reshape(-1), bins=100, alpha=0.7, color="royalblue")
    axes[0].set_title("Raw Histogram")
    axes[0].set_xlabel("Pixel Value")
    axes[0].set_ylabel("Frequency")
    axes[0].set_yscale("log")

    axes[1].hist(unmixed_data.reshape(-1), bins=100, alpha=0.7, color="seagreen")
    axes[1].set_title("Unmixed Histogram")
    axes[1].set_xlabel("Pixel Value")
    axes[1].set_ylabel("Frequency")
    axes[1].set_yscale("log")

    plt.tight_layout()
    plt.savefig(hist_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] 保存直方图: {hist_path}")


def print_dataset_size_estimate(
    raw_info: dict[str, Any] | None,
    unmixed_info: dict[str, Any] | None,
    num_patches_per_timepoint: int,
    batch_size: int,
    train_timepoint_end: int,
) -> None:
    print(f"\n{'=' * 72}")
    print("数据规模估算")
    print(f"{'=' * 72}")

    if raw_info is None or unmixed_info is None:
        print("[ERROR] 数据不完整，无法估算")
        return

    raw_axes = raw_info["axes"]
    unmixed_axes = unmixed_info["axes"]
    num_timepoints = int(raw_axes.get("T", 1))
    raw_channels = int(raw_axes.get("C", raw_info["shape"][0]))
    unmixed_channels = int(unmixed_axes.get("C", unmixed_info["shape"][0]))
    height = int(raw_axes.get("Y", raw_info["shape"][-2]))
    width = int(raw_axes.get("X", raw_info["shape"][-1]))

    total_samples = num_timepoints * num_patches_per_timepoint
    train_samples = min(train_timepoint_end, num_timepoints) * num_patches_per_timepoint
    val_samples = max(0, num_timepoints - min(train_timepoint_end, num_timepoints)) * num_patches_per_timepoint

    raw_bytes = num_timepoints * raw_channels * height * width * 4
    unmixed_bytes = num_timepoints * unmixed_channels * height * width * 4

    print(f"时间点数: {num_timepoints}")
    print(f"原始通道数: {raw_channels}")
    print(f"解混通道数: {unmixed_channels}")
    print(f"空间尺寸: ({height}, {width})")
    print(f"每个时间点 patch 数: {num_patches_per_timepoint}")
    print(f"总样本数: {total_samples}")
    print(f"训练样本数: {train_samples}")
    print(f"验证样本数: {val_samples}")
    print(f"按 float32 估算的原始数组内存: {raw_bytes / (1024 ** 3):.2f} GiB")
    print(f"按 float32 估算的解混数组内存: {unmixed_bytes / (1024 ** 3):.2f} GiB")
    print(f"估算总内存: {(raw_bytes + unmixed_bytes) / (1024 ** 3):.2f} GiB")
    print(f"batch_size={batch_size} 时每个 epoch 的步数约为: {(train_samples + batch_size - 1) // batch_size}")


def inspect_data_module(
    raw_path: str,
    unmixed_path: str,
    batch_size: int,
    patch_size: int,
    num_patches_per_timepoint: int,
    normalize_value: float,
    train_timepoint_end: int,
) -> tuple[Any, torch.Tensor, torch.Tensor]:
    from data_loader import OrganelleDataModule

    print(f"\n{'=' * 72}")
    print("DataLoader 与数据集检查")
    print(f"{'=' * 72}")

    try:
        data_module = OrganelleDataModule(
            raw_path=raw_path,
            unmixed_path=unmixed_path,
            batch_size=batch_size,
            num_workers=0,
            patch_size=patch_size,
            num_patches_per_timepoint=num_patches_per_timepoint,
            normalize_value=normalize_value,
            train_timepoint_end=train_timepoint_end,
        )
    except Exception as exc:
        print(f"[WARN] 完整 DataLoader 检查失败: {exc}")
        raise

    dataset = data_module.full_dataset
    train_dataset = data_module.train_dataset
    val_dataset = data_module.val_dataset

    print(f"总时间点数: {dataset.num_timepoints}")
    print(f"原始通道数: {dataset.num_raw_channels}")
    print(f"解混通道数: {dataset.num_unmixed_channels}")
    print(f"每个时间点 patch 数: {dataset.num_patches_per_timepoint}")
    print(f"总样本数: {len(dataset)}")
    print(f"训练样本数: {len(train_dataset)}")
    print(f"验证样本数: {len(val_dataset)}")

    expected_total = dataset.num_timepoints * dataset.num_patches_per_timepoint
    print(f"总样本数是否匹配: {len(dataset) == expected_total} ({len(dataset)} vs {expected_total})")

    train_loader = data_module.get_train_loader(shuffle=True)
    x, y_weak = next(iter(train_loader))
    print(f"[OK] 训练 batch 原始形状: {tuple(x.shape)}")
    print(f"[OK] 训练 batch 解混形状: {tuple(y_weak.shape)}")
    print(f"[OK] 原始值范围: [{x.min().item():.4f}, {x.max().item():.4f}]")
    print(f"[OK] 解混值范围: [{y_weak.min().item():.4f}, {y_weak.max().item():.4f}]")

    return data_module, x, y_weak


def run_training_sanity_check(
    project_root: str,
    model_variant: str,
    x: torch.Tensor,
    y_weak: torch.Tensor,
) -> None:
    print(f"\n{'=' * 72}")
    print("最小训练步检查")
    print(f"{'=' * 72}")

    if torch.cuda.is_available():
        device = "cuda:0"
        torch.cuda.set_device(0)
    else:
        device = "cpu"

    x = x.to(device)
    y_weak = y_weak.to(device)

    model_dir = os.path.join(project_root, "Unmixing")
    if model_dir not in sys.path:
        sys.path.insert(0, model_dir)

    from model import load_model_module

    model_module = load_model_module(model_variant=model_variant)
    model = model_module.OrganelleAutoencoder(
        in_channels=x.shape[1],
        latent_channels=y_weak.shape[1],
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    model.train()
    optimizer.zero_grad()

    x_hat, z = model(x)
    loss = model_module.total_loss(
        x,
        x_hat,
        z,
        y_weak,
        alpha=1.0,
        beta=0.1,
        gamma=0.5,
        beta_seg_weight=1.0,
    )

    print(f"[OK] Forward 完成")
    print(f"  Latent 形状: {tuple(z.shape)}")
    print(f"  Reconstruction 形状: {tuple(x_hat.shape)}")
    print(f"  Loss: {loss.item():.6f}")

    loss.backward()

    grad_sq_sum = 0.0
    grad_count = 0
    for param in model.parameters():
        if param.grad is not None:
            grad_sq_sum += float(param.grad.data.norm(2).item() ** 2)
            grad_count += 1
    total_grad_norm = grad_sq_sum ** 0.5
    print(f"[OK] Backward 完成")
    print(f"  有梯度参数数: {grad_count}")
    print(f"  总梯度范数: {total_grad_norm:.6f}")

    before = [param.detach().clone() for param in model.parameters()]
    optimizer.step()

    updated = False
    for before_param, current_param in zip(before, model.parameters()):
        if not torch.allclose(before_param, current_param.detach()):
            updated = True
            break

    print(f"[OK] Optimizer step 完成")
    print(f"  参数已更新: {updated}")

    if not updated:
        raise RuntimeError("Optimizer step finished but parameters did not change.")


def run_basic_flow_check(
    project_root: str,
    raw_path: str,
    unmixed_path: str,
    sample_timepoint: int,
    patch_size: int,
    model_variant: str,
) -> None:
    print(f"\n{'=' * 72}")
    print("基础数据流检查")
    print(f"{'=' * 72}")

    raw_img = AICSImage(raw_path)
    unmixed_img = AICSImage(unmixed_path)
    raw_data = load_sample_cyx(raw_img, sample_timepoint=sample_timepoint)
    unmixed_data = load_sample_cyx(unmixed_img, sample_timepoint=sample_timepoint)

    normalize_value = float(raw_data.max())
    if normalize_value <= 0:
        raise RuntimeError("Raw sample max is 0; cannot normalize.")

    raw_normalized = raw_data.astype(np.float32) / normalize_value
    unmixed_normalized = unmixed_data.astype(np.float32) / normalize_value

    _, height, width = raw_data.shape
    actual_patch = min(patch_size, height, width)
    rng = random.Random(42)
    y_start = rng.randint(0, height - actual_patch) if height > actual_patch else 0
    x_start = rng.randint(0, width - actual_patch) if width > actual_patch else 0

    raw_patch = raw_normalized[:, y_start : y_start + actual_patch, x_start : x_start + actual_patch]
    unmixed_patch = unmixed_normalized[:, y_start : y_start + actual_patch, x_start : x_start + actual_patch]

    raw_batch = torch.from_numpy(raw_patch).float().unsqueeze(0).repeat(4, 1, 1, 1)
    unmixed_batch = torch.from_numpy(unmixed_patch).float().unsqueeze(0).repeat(4, 1, 1, 1)

    model_dir = os.path.join(project_root, "Unmixing")
    if model_dir not in sys.path:
        sys.path.insert(0, model_dir)

    from model import load_model_module

    model_module = load_model_module(model_variant=model_variant)
    model = model_module.OrganelleAutoencoder(
        in_channels=raw_batch.shape[1],
        latent_channels=unmixed_batch.shape[1],
    )
    model.eval()

    with torch.no_grad():
        x_hat, z = model(raw_batch)

    loss = model_module.total_loss(
        raw_batch,
        x_hat,
        z,
        unmixed_batch,
        alpha=1.0,
        beta=0.1,
        gamma=0.5,
        beta_seg_weight=1.0,
    )

    print(f"[OK] 样例 patch 起点: ({y_start}, {x_start})")
    print(f"[OK] 样例 batch 形状: {tuple(raw_batch.shape)} -> {tuple(z.shape)} -> {tuple(x_hat.shape)}")
    print(f"[OK] 样例 loss: {loss.item():.6f}")


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir or os.path.join(args.project_root, "dataset_inspection", "analyze_dataset")
    ensure_output_dir(output_dir)

    raw_path, unmixed_path, data_folder = resolve_dataset_paths(
        project_root=args.project_root,
        data_folder=args.data_folder,
        raw_path=args.raw_path,
        unmixed_path=args.unmixed_path,
    )

    print("\n" + "=" * 72)
    print("细胞器数据集统一检查")
    print("=" * 72)
    print(f"数据集目录: {data_folder}")
    print(f"原始数据路径: {raw_path}")
    print(f"解混监督路径: {unmixed_path}")
    print(f"输出目录: {output_dir}")
    print(f"模型变体: {args.model_variant}")

    raw_info = analyze_czi_file(raw_path, "原始数据集", sample_timepoint=args.sample_timepoint)
    unmixed_info = analyze_czi_file(unmixed_path, "解混后伪标签数据集", sample_timepoint=args.sample_timepoint)

    compare_datasets(raw_info, unmixed_info)
    visualize_data(raw_info, unmixed_info, output_dir=output_dir)
    run_basic_flow_check(
        project_root=args.project_root,
        raw_path=raw_path,
        unmixed_path=unmixed_path,
        sample_timepoint=args.sample_timepoint,
        patch_size=args.patch_size,
        model_variant=args.model_variant,
    )

    print_dataset_size_estimate(
        raw_info=raw_info,
        unmixed_info=unmixed_info,
        num_patches_per_timepoint=args.num_patches_per_timepoint,
        batch_size=args.batch_size,
        train_timepoint_end=args.train_timepoint_end,
    )

    if args.full_loader_check:
        _, x, y_weak = inspect_data_module(
            raw_path=raw_path,
            unmixed_path=unmixed_path,
            batch_size=args.batch_size,
            patch_size=args.patch_size,
            num_patches_per_timepoint=args.num_patches_per_timepoint,
            normalize_value=args.normalize_value,
            train_timepoint_end=args.train_timepoint_end,
        )

        if not args.skip_training_check:
            run_training_sanity_check(
                project_root=args.project_root,
                model_variant=args.model_variant,
                x=x,
                y_weak=y_weak,
            )
    elif not args.skip_training_check:
        print("\n[INFO] 已跳过完整 DataLoader 检查，因此也跳过最小训练步检查。")
        print("[INFO] 如需继续验证 loader/反向传播，请加上 --full_loader_check。")

    print("\n[OK] 全部检查完成")


if __name__ == "__main__":
    main()
