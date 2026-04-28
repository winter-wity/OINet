#!/usr/bin/env python3
"""
End-to-end unmixing + segmentation runner.

Model policy:
- `baseline_model.pth` is the default inference model
- `draft_model.pth` is available for explicit comparison/testing

Result policy:
- all end-to-end outputs are stored under one root folder:
  `G:\\OINet\\end_to_end_results`
"""

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from aicsimageio import AICSImage

# Add local modules. Resolve from this script, not from the caller's cwd.
PROJECT_ROOT = Path(__file__).resolve().parent
unmixing_path = str(PROJECT_ROOT / "Unmixing")
segmentation_path = str(PROJECT_ROOT / "Segmentation")
if unmixing_path not in sys.path:
    sys.path.insert(0, unmixing_path)
if segmentation_path not in sys.path:
    sys.path.insert(0, segmentation_path)

from bridge_config import get_config
from unmixing_segmentation_bridge import UnmixingSegmentationBridge


def parse_arguments():
    parser = argparse.ArgumentParser(description="Run the full unmixing + segmentation pipeline.")
    parser.add_argument("--timepoint", type=int, default=0, help="Single timepoint to process.")
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Output directory name or absolute path. Relative names are created under the unified results root.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cuda", "cpu"],
        help="Execution device.",
    )
    parser.add_argument(
        "--model_slot",
        type=str,
        default="baseline",
        choices=["baseline", "draft"],
        help="Which model slot to use for unmixing.",
    )
    parser.add_argument(
        "--segmentation_profile",
        type=str,
        default="baseline",
        choices=["baseline", "draft"],
        help="Segmentation profile. Use draft for cutting-rule experiments.",
    )
    parser.add_argument("--save_intermediate", action="store_true", help="Keep intermediate outputs.")
    parser.add_argument("--batch_process", action="store_true", help="Process a range of timepoints.")
    parser.add_argument("--start_time", type=int, default=0, help="Batch start timepoint.")
    parser.add_argument("--end_time", type=int, default=5, help="Batch end timepoint.")
    return parser.parse_args()


def resolve_output_dir(config, output_dir):
    os.makedirs(config.end_to_end_results_dir, exist_ok=True)

    if output_dir is None:
        run_name = f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        return config.get_default_end_to_end_output_dir(run_name)

    if os.path.isabs(output_dir):
        return output_dir

    return config.get_default_end_to_end_output_dir(output_dir)


def load_image_data(data_path: str, timepoint: int) -> np.ndarray:
    print("加载图像数据...")
    print(f"  文件: {data_path}")
    print(f"  时间点: {timepoint}")

    if not os.path.exists(data_path):
        raise FileNotFoundError(f"图像文件不存在: {data_path}")

    img = AICSImage(data_path)
    scene_shape = img.shape
    if scene_shape:
        print(f"  数据形状: {scene_shape}")

    image_data = img.get_image_data("CYX", T=timepoint)
    image_data = image_data.transpose(1, 2, 0)

    print(f"  提取图像形状: {image_data.shape}")
    print(f"  数据范围: [{image_data.min()}, {image_data.max()}]")
    return image_data


def process_single_timepoint(
    bridge: UnmixingSegmentationBridge,
    data_path: str,
    timepoint: int,
    output_dir: str,
    save_intermediate: bool = False,
) -> dict:
    print(f"\n{'=' * 60}")
    print(f"处理时间点 {timepoint}")
    print(f"{'=' * 60}")

    image_data = load_image_data(data_path, timepoint)

    timepoint_output_dir = os.path.join(output_dir, f"timepoint_{timepoint:03d}")
    os.makedirs(timepoint_output_dir, exist_ok=True)

    results = bridge.process_image(
        raw_image=image_data,
        save_results=True,
        output_dir=timepoint_output_dir,
    )

    stats = {
        "timepoint": timepoint,
        "total_objects": results["total_objects"],
        "segmentation_profile": bridge.segmentation_profile,
        "organelle_counts": {},
        "segmentation_methods": {},
        "selected_unmixing_model_path": results.get("selected_unmixing_model_path"),
        "unmixing_diagnostics": results.get("unmixing_diagnostics"),
        "processing_time": datetime.now().isoformat(),
        "save_intermediate": bool(save_intermediate),
    }

    for organelle_name, result in results["segmentation_results"].items():
        stats["segmentation_methods"][organelle_name] = {
            "used_method": result.get("segmentation_method"),
            "configured_primary_method": result.get("configured_primary_method"),
            "configured_fallback_method": result.get("configured_fallback_method"),
        }
        if "masks" in result and result["masks"] is not None:
            stats["organelle_counts"][organelle_name] = len(np.unique(result["masks"])) - 1
        else:
            stats["organelle_counts"][organelle_name] = 0

    stats_path = os.path.join(timepoint_output_dir, "processing_stats.json")
    with open(stats_path, "w", encoding="utf-8") as handle:
        json.dump(stats, handle, indent=2, ensure_ascii=False)

    return stats


def batch_process_timepoints(
    bridge: UnmixingSegmentationBridge,
    data_path: str,
    start_time: int,
    end_time: int,
    output_dir: str,
) -> list:
    print(f"\n{'=' * 60}")
    print(f"批量处理时间点 {start_time} 到 {end_time}")
    print(f"{'=' * 60}")

    all_stats = []
    for timepoint in range(start_time, end_time + 1):
        try:
            stats = process_single_timepoint(
                bridge=bridge,
                data_path=data_path,
                timepoint=timepoint,
                output_dir=output_dir,
                save_intermediate=False,
            )
            all_stats.append(stats)
            print(f"[OK] 时间点 {timepoint} 处理完成")
        except Exception as exc:
            print(f"[ERROR] 时间点 {timepoint} 处理失败: {exc}")

    summary = {
        "total_timepoints": len(all_stats),
        "start_time": start_time,
        "end_time": end_time,
        "processing_time": datetime.now().isoformat(),
        "timepoint_stats": all_stats,
    }

    summary_path = os.path.join(output_dir, "batch_processing_summary.json")
    with open(summary_path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)

    print(f"\n[OK] 批量处理完成，共处理 {len(all_stats)} 个时间点")
    print(f"摘要已保存到: {summary_path}")
    return all_stats


def main():
    args = parse_arguments()

    print("解混-分割联合处理系统")
    print("=" * 60)

    config = get_config()
    config.print_config_summary()

    if not config.validate_data_paths():
        print("[ERROR] 数据路径检查失败")
        return

    try:
        model_path = config.get_available_model_path(args.model_slot)
        print(f"\n[OK] 使用{args.model_slot}模型: {model_path}")
    except FileNotFoundError as exc:
        print(f"\n[ERROR] {exc}")
        return

    args.output_dir = resolve_output_dir(config, args.output_dir)
    os.makedirs(args.output_dir, exist_ok=True)
    print(f"[OK] 输出目录: {args.output_dir}")

    try:
        print("\n初始化桥接器...")
        bridge = UnmixingSegmentationBridge(
            unmixing_model_path=model_path,
            device=args.device,
            normalize_value=config.unmixing_params["normalize_value"],
            segmentation_profile=args.segmentation_profile,
        )

        if args.batch_process:
            all_stats = batch_process_timepoints(
                bridge=bridge,
                data_path=config.raw_data_path,
                start_time=args.start_time,
                end_time=args.end_time,
                output_dir=args.output_dir,
            )

            print(f"\n{'=' * 60}")
            print("批处理结果摘要")
            print(f"{'=' * 60}")
            total_objects = sum(stats["total_objects"] for stats in all_stats)
            print(f"处理时间点数: {len(all_stats)}")
            print(f"总检测对象数: {total_objects}")

            organelle_totals = {}
            for stats in all_stats:
                for organelle, count in stats["organelle_counts"].items():
                    organelle_totals[organelle] = organelle_totals.get(organelle, 0) + count

            print("各细胞器检测总数:")
            for organelle, total in organelle_totals.items():
                print(f"  {organelle}: {total}")
        else:
            stats = process_single_timepoint(
                bridge=bridge,
                data_path=config.raw_data_path,
                timepoint=args.timepoint,
                output_dir=args.output_dir,
                save_intermediate=args.save_intermediate,
            )

            print(f"\n{'=' * 60}")
            print("处理结果摘要")
            print(f"{'=' * 60}")
            print(f"时间点: {stats['timepoint']}")
            print(f"总检测对象: {stats['total_objects']}")
            print("各细胞器检测数:")
            for organelle, count in stats["organelle_counts"].items():
                print(f"  {organelle}: {count}")

        print(f"\n[DONE] 处理完成，结果保存在: {args.output_dir}")

    except Exception as exc:
        print(f"[ERROR] 处理失败: {exc}")
        import traceback

        traceback.print_exc()


if __name__ == "__main__":
    main()
