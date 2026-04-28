#!/usr/bin/env python3
"""
Run unmixing-only evaluation without segmentation.

This script is intended for rapid draft-vs-baseline comparison before
launching the full end-to-end pipeline.
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime
from typing import Dict, List, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
from aicsimageio import AICSImage

from bridge_config import get_config
from unmixing_segmentation_bridge import UnmixingSegmentationBridge


def parse_arguments():
    parser = argparse.ArgumentParser(description="Run unmixing-only diagnostics and optional slot comparison.")
    parser.add_argument("--timepoint", type=int, default=0, help="Single timepoint to process.")
    parser.add_argument(
        "--timepoints",
        type=int,
        nargs="+",
        default=None,
        help="Optional list of timepoints to process. Overrides --timepoint.",
    )
    parser.add_argument(
        "--model_slots",
        type=str,
        nargs="+",
        default=["draft", "baseline"],
        choices=["baseline", "draft"],
        help="One or more model slots to evaluate in order.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Output directory name or absolute path. Relative names are created under the unmixing-only results root.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cuda", "cpu"],
        help="Execution device.",
    )
    parser.add_argument(
        "--save_weak_channels",
        action="store_true",
        help="Save weak-supervision channel previews alongside unmixing outputs.",
    )
    return parser.parse_args()


def resolve_timepoints(args) -> List[int]:
    if args.timepoints:
        return sorted(set(int(tp) for tp in args.timepoints))
    return [int(args.timepoint)]


def resolve_output_dir(config, output_dir: Optional[str], model_slots: Sequence[str], timepoints: Sequence[int]) -> str:
    os.makedirs(config.unmixing_only_results_dir, exist_ok=True)

    if output_dir is None:
        slot_tag = "_vs_".join(model_slots)
        if len(timepoints) == 1:
            run_name = f"{slot_tag}_tp{timepoints[0]:03d}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        else:
            run_name = (
                f"{slot_tag}_tp{min(timepoints):03d}-{max(timepoints):03d}_"
                f"{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            )
        return config.get_default_unmixing_only_output_dir(run_name)

    if os.path.isabs(output_dir):
        return output_dir

    return config.get_default_unmixing_only_output_dir(output_dir)


def load_cyx_timepoint(data_path: str, timepoint: int) -> np.ndarray:
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Data file not found: {data_path}")

    img = AICSImage(data_path)
    data = img.get_image_data("CYX", T=timepoint)
    return data.astype(np.float32)


def normalize_weak_supervision(weak_data: np.ndarray, normalize_value: float) -> np.ndarray:
    weak_data = weak_data.astype(np.float32) / float(normalize_value)
    return np.clip(weak_data, 0.0, 1.0)


def compute_alignment_stats(pred_latent: np.ndarray, weak_data: np.ndarray) -> Dict[str, object]:
    semantic_pred = pred_latent[: weak_data.shape[0]]
    mse_per_channel = np.mean((semantic_pred - weak_data) ** 2, axis=(1, 2))
    nz_gap_005 = np.abs(
        (semantic_pred > 0.05).mean(axis=(1, 2)) - (weak_data > 0.05).mean(axis=(1, 2))
    )
    corr_per_channel = []
    for channel_idx in range(weak_data.shape[0]):
        pred_flat = semantic_pred[channel_idx].reshape(-1)
        weak_flat = weak_data[channel_idx].reshape(-1)
        pred_std = float(pred_flat.std())
        weak_std = float(weak_flat.std())
        if pred_std < 1e-8 or weak_std < 1e-8:
            corr_per_channel.append(0.0)
        else:
            corr_per_channel.append(float(np.corrcoef(pred_flat, weak_flat)[0, 1]))

    return {
        "global_mean_gap": float(np.mean(np.abs(semantic_pred.mean(axis=(1, 2)) - weak_data.mean(axis=(1, 2))))),
        "global_mse": float(np.mean(mse_per_channel)),
        "global_nz_gap_005": float(np.mean(nz_gap_005)),
        "per_channel_mse": [float(x) for x in mse_per_channel],
        "per_channel_nz_gap_005": [float(x) for x in nz_gap_005],
        "per_channel_correlation": corr_per_channel,
        "weak_channel_means": [float(x) for x in weak_data.mean(axis=(1, 2))],
        "weak_channel_nz_005": [float(x) for x in (weak_data > 0.05).mean(axis=(1, 2))],
    }


def save_channel_previews(output_dir: str, channel_mapping: Dict[int, str], weak_data: np.ndarray):
    weak_dir = os.path.join(output_dir, "weak_supervision_channels")
    os.makedirs(weak_dir, exist_ok=True)

    for channel_idx, organelle_name in channel_mapping.items():
        if channel_idx >= weak_data.shape[0]:
            continue
        channel = weak_data[channel_idx]
        channel_path = os.path.join(weak_dir, f"{organelle_name}.png")
        plt.figure(figsize=(8, 8))
        plt.imshow(channel, cmap="gray")
        plt.title(f"Weak supervision: {organelle_name}")
        plt.colorbar()
        plt.savefig(channel_path, dpi=150, bbox_inches="tight")
        plt.close()


def save_model_vs_weak_comparison(
    output_dir: str,
    channel_mapping: Dict[int, str],
    pred_latent: np.ndarray,
    weak_data: np.ndarray,
) -> Dict[str, Dict[str, float]]:
    comparison_dir = os.path.join(output_dir, "model_vs_weak")
    os.makedirs(comparison_dir, exist_ok=True)

    semantic_pred = np.clip(pred_latent[: weak_data.shape[0]], 0.0, 1.0)
    metrics: Dict[str, Dict[str, float]] = {}

    for channel_idx, organelle_name in channel_mapping.items():
        if channel_idx >= weak_data.shape[0]:
            continue

        pred_channel = semantic_pred[channel_idx]
        weak_channel = weak_data[channel_idx]
        diff_channel = np.abs(pred_channel - weak_channel)
        vmax = float(max(pred_channel.max(), weak_channel.max(), 1e-6))

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        panels = [
            ("model_output", pred_channel, "gray", 0.0, vmax),
            ("weak_label", weak_channel, "gray", 0.0, vmax),
            ("abs_diff", diff_channel, "magma", 0.0, float(diff_channel.max() + 1e-6)),
        ]
        for ax, (title, image, cmap, vmin, vmax_local) in zip(axes, panels):
            im = ax.imshow(image, cmap=cmap, vmin=vmin, vmax=vmax_local)
            ax.set_title(title)
            ax.axis("off")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        fig.suptitle(organelle_name)
        fig.tight_layout()
        fig.savefig(os.path.join(comparison_dir, f"{organelle_name}.png"), dpi=150, bbox_inches="tight")
        plt.close(fig)

        metrics[organelle_name] = {
            "mae": float(diff_channel.mean()),
            "max_abs_diff": float(diff_channel.max()),
            "pred_mean": float(pred_channel.mean()),
            "weak_mean": float(weak_channel.mean()),
        }

    metrics_path = os.path.join(comparison_dir, "channel_diff_metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2, ensure_ascii=False)
    return metrics


def evaluate_slot(
    slot: str,
    config,
    raw_image_hwc: np.ndarray,
    weak_data: Optional[np.ndarray],
    output_dir: str,
    device: str,
    save_weak_channels: bool,
) -> Dict[str, object]:
    slot_model_path = config.get_available_model_path(slot)
    slot_output_dir = os.path.join(output_dir, slot)
    os.makedirs(slot_output_dir, exist_ok=True)

    bridge = UnmixingSegmentationBridge(
        unmixing_model_path=slot_model_path,
        device=device,
        normalize_value=config.unmixing_params["normalize_value"],
        initialize_segmentation_pipeline=False,
    )
    result = bridge.run_unmixing_only(
        raw_image=raw_image_hwc,
        save_results=True,
        output_dir=slot_output_dir,
    )

    stats: Dict[str, object] = {
        "model_slot": slot,
        "selected_unmixing_model_path": result["selected_unmixing_model_path"],
        "unmixing_diagnostics": result["unmixing_diagnostics"],
    }

    if weak_data is not None:
        stats["weak_supervision_alignment"] = compute_alignment_stats(result["z_latent"], weak_data)
        stats["channel_diff_metrics"] = save_model_vs_weak_comparison(
            slot_output_dir,
            config.channel_mapping,
            result["z_latent"],
            weak_data,
        )
        if save_weak_channels:
            save_channel_previews(slot_output_dir, config.channel_mapping, weak_data)

    stats_path = os.path.join(slot_output_dir, "unmixing_stats.json")
    with open(stats_path, "w", encoding="utf-8") as handle:
        json.dump(stats, handle, indent=2, ensure_ascii=False)

    return stats


def build_comparison_summary(slot_results: List[Dict[str, object]]) -> Dict[str, object]:
    comparison = {"slots": {}}
    for result in slot_results:
        slot = str(result["model_slot"])
        diagnostics = result["unmixing_diagnostics"]
        entry = {
            "latent_mean": diagnostics.get("latent_mean"),
            "channel_means": diagnostics.get("channel_means"),
            "nz_005": diagnostics.get("nonzero_ratios", {}).get("nz@0.05"),
        }
        weak_alignment = result.get("weak_supervision_alignment")
        if weak_alignment is not None:
            entry["weak_supervision_alignment"] = {
                "global_mean_gap": weak_alignment.get("global_mean_gap"),
                "global_mse": weak_alignment.get("global_mse"),
                "global_nz_gap_005": weak_alignment.get("global_nz_gap_005"),
            }
        comparison["slots"][slot] = entry
    return comparison


def summarize_timepoints(all_results: Dict[int, List[Dict[str, object]]]) -> Dict[str, object]:
    aggregate: Dict[str, Dict[str, List[float]]] = {}
    for timepoint_results in all_results.values():
        for result in timepoint_results:
            slot = str(result["model_slot"])
            diagnostics = result["unmixing_diagnostics"]
            slot_bucket = aggregate.setdefault(
                slot,
                {
                    "latent_mean": [],
                    "global_mean_gap": [],
                    "global_mse": [],
                    "global_nz_gap_005": [],
                },
            )
            slot_bucket["latent_mean"].append(float(diagnostics.get("latent_mean", 0.0)))
            weak_alignment = result.get("weak_supervision_alignment")
            if weak_alignment is not None:
                slot_bucket["global_mean_gap"].append(float(weak_alignment.get("global_mean_gap", 0.0)))
                slot_bucket["global_mse"].append(float(weak_alignment.get("global_mse", 0.0)))
                slot_bucket["global_nz_gap_005"].append(float(weak_alignment.get("global_nz_gap_005", 0.0)))

    summary = {"slots": {}}
    for slot, values in aggregate.items():
        summary["slots"][slot] = {
            key: (float(np.mean(value_list)) if value_list else None)
            for key, value_list in values.items()
        }
    return summary


def save_markdown_summary(
    output_dir: str,
    timepoint_summaries: Dict[int, Dict[str, object]],
    aggregate_summary: Dict[str, object],
) -> str:
    lines = [
        "# Unmixing-only Summary",
        "",
        "## Aggregate",
        "",
        "| Slot | latent_mean | weak_mean_gap | weak_mse | weak_nz_gap@0.05 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]

    for slot, metrics in aggregate_summary.get("slots", {}).items():
        lines.append(
            "| {slot} | {latent_mean:.4f} | {mean_gap:.4f} | {mse:.4f} | {nz_gap:.4f} |".format(
                slot=slot,
                latent_mean=metrics.get("latent_mean") or 0.0,
                mean_gap=metrics.get("global_mean_gap") or 0.0,
                mse=metrics.get("global_mse") or 0.0,
                nz_gap=metrics.get("global_nz_gap_005") or 0.0,
            )
        )

    for timepoint in sorted(timepoint_summaries):
        lines.extend(
            [
                "",
                f"## Timepoint {timepoint}",
                "",
                "| Slot | latent_mean | weak_mean_gap | weak_mse | weak_nz_gap@0.05 |",
                "| --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for slot, metrics in timepoint_summaries[timepoint].get("slots", {}).items():
            weak_metrics = metrics.get("weak_supervision_alignment", {})
            lines.append(
                "| {slot} | {latent_mean:.4f} | {mean_gap:.4f} | {mse:.4f} | {nz_gap:.4f} |".format(
                    slot=slot,
                    latent_mean=metrics.get("latent_mean") or 0.0,
                    mean_gap=weak_metrics.get("global_mean_gap") or 0.0,
                    mse=weak_metrics.get("global_mse") or 0.0,
                    nz_gap=weak_metrics.get("global_nz_gap_005") or 0.0,
                )
            )

    summary_md_path = os.path.join(output_dir, "comparison_summary.md")
    with open(summary_md_path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")
    return summary_md_path


def main():
    args = parse_arguments()
    config = get_config()

    if not config.validate_data_paths():
        raise SystemExit(1)

    timepoints = resolve_timepoints(args)
    output_dir = resolve_output_dir(config, args.output_dir, args.model_slots, timepoints)
    os.makedirs(output_dir, exist_ok=True)

    print("=" * 60)
    print("仅解混评估")
    print("=" * 60)
    print(f"时间点: {', '.join(str(tp) for tp in timepoints)}")
    print(f"模型槽位: {', '.join(args.model_slots)}")
    print(f"输出目录: {output_dir}")
    print(f"原始数据路径: {config.raw_data_path}")
    print(f"弱监督路径: {config.unmixed_data_path}")

    all_slot_results: Dict[int, List[Dict[str, object]]] = {}
    timepoint_summaries: Dict[int, Dict[str, object]] = {}

    for timepoint in timepoints:
        raw_data = load_cyx_timepoint(config.raw_data_path, timepoint)
        raw_image_hwc = raw_data.transpose(1, 2, 0)

        weak_data = None
        if os.path.exists(config.unmixed_data_path):
            weak_raw = load_cyx_timepoint(config.unmixed_data_path, timepoint)
            weak_data = normalize_weak_supervision(weak_raw, config.unmixing_params["normalize_value"])

        timepoint_dir = os.path.join(output_dir, f"timepoint_{timepoint:03d}")
        os.makedirs(timepoint_dir, exist_ok=True)

        slot_results = []
        for slot in args.model_slots:
            print("\n" + "-" * 60)
            print(f"评估模型槽位: {slot} @ timepoint {timepoint}")
            print("-" * 60)
            slot_results.append(
                evaluate_slot(
                    slot=slot,
                    config=config,
                    raw_image_hwc=raw_image_hwc,
                    weak_data=weak_data,
                    output_dir=timepoint_dir,
                    device=args.device,
                    save_weak_channels=args.save_weak_channels,
                )
            )

        comparison_summary = build_comparison_summary(slot_results)
        comparison_summary.update(
            {
                "timepoint": timepoint,
                "raw_data_path": config.raw_data_path,
                "weak_supervision_path": config.unmixed_data_path if weak_data is not None else None,
                "processing_time": datetime.now().isoformat(),
            }
        )
        with open(os.path.join(timepoint_dir, "comparison_summary.json"), "w", encoding="utf-8") as handle:
            json.dump(comparison_summary, handle, indent=2, ensure_ascii=False)

        all_slot_results[timepoint] = slot_results
        timepoint_summaries[timepoint] = comparison_summary

    aggregate_summary = summarize_timepoints(all_slot_results)
    aggregate_summary.update(
        {
            "timepoints": timepoints,
            "raw_data_path": config.raw_data_path,
            "weak_supervision_path": config.unmixed_data_path if os.path.exists(config.unmixed_data_path) else None,
            "processing_time": datetime.now().isoformat(),
            "per_timepoint": timepoint_summaries,
        }
    )

    summary_path = os.path.join(output_dir, "comparison_summary.json")
    with open(summary_path, "w", encoding="utf-8") as handle:
        json.dump(aggregate_summary, handle, indent=2, ensure_ascii=False)
    summary_md_path = save_markdown_summary(output_dir, timepoint_summaries, aggregate_summary)

    print("\n" + "=" * 60)
    print("仅解混评估完成")
    print("=" * 60)
    print(f"结果目录: {output_dir}")
    print(f"JSON 汇总: {summary_path}")
    print(f"Markdown 汇总: {summary_md_path}")
    for slot, metrics in aggregate_summary.get("slots", {}).items():
        print(
            f"[{slot}] avg latent_mean={metrics['latent_mean']:.4f}, "
            f"avg weak mean gap={(metrics.get('global_mean_gap') or 0.0):.4f}, "
            f"avg weak mse={(metrics.get('global_mse') or 0.0):.4f}, "
            f"avg nz@0.05 gap={(metrics.get('global_nz_gap_005') or 0.0):.4f}"
        )


if __name__ == "__main__":
    main()
