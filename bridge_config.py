#!/usr/bin/env python3
"""
Configuration for the unmixing-segmentation bridge.

The bridge now resolves dataset files dynamically so evaluation scripts keep
working when the dataset filenames change.
"""

from __future__ import annotations

import glob
import os
from typing import Dict, List, Sequence


def _normalize_name(path: str) -> str:
    return os.path.basename(path).lower()


def _contains_any(text: str, keywords: Sequence[str]) -> bool:
    return any(keyword in text for keyword in keywords)


class BridgeConfig:
    """Centralized paths and defaults for the bridge pipeline."""

    RAW_KEYWORDS = ("raw", "input", "mixed", "control", "original", "原始")
    UNMIXED_KEYWORDS = (
        "unmix",
        "unmixed",
        "linear unmix",
        "linear_unmix",
        "linear-unmix",
        "解混",
    )

    def __init__(self):
        self.project_root = r"G:\OINet"
        self.dataset_root = os.path.join(self.project_root, "Dateset")
        self.data_folder = self._resolve_data_folder()
        self.dataset_files = self._list_czi_files(self.data_folder)
        self.raw_data_path, self.unmixed_data_path = self._resolve_dataset_paths(self.dataset_files)

        self.checkpoints_dir = os.path.join(self.project_root, "Unmixing", "checkpoints")
        self.baseline_model_path = os.path.join(self.checkpoints_dir, "baseline_model.pth")
        self.draft_model_path = os.path.join(self.checkpoints_dir, "draft_model.pth")
        self.model_paths = [
            self.baseline_model_path,
            self.draft_model_path,
        ]

        self.end_to_end_results_dir = os.path.join(self.project_root, "end_to_end_results")
        self.unmixing_only_results_dir = os.path.join(self.project_root, "unmixing_only_results")

        self.unmixing_params = {
            "in_channels": 28,
            "latent_channels": 7,
            "base_filters": 32,
            "normalize_value": 3373.0,
        }

        self.channel_mapping = {
            0: "lysosome",
            1: "peroxisome",
            2: "lipid_droplet",
            3: "endoplasmic_reticulum",
            4: "golgi_clustered",
            5: "mitochondria",
        }

        self.organelle_types = {
            "lysosome": "discrete",
            "peroxisome": "discrete",
            "lipid_droplet": "discrete",
            "endoplasmic_reticulum": "continuous",
            "golgi_clustered": "clustered",
            "mitochondria": "variable",
        }

        self.conversion_params = {
            "output_dtype": "uint8",
            "output_range": (0, 255),
            "normalization_method": "minmax",
        }

        self.segmentation_overrides = {
            "discrete": {
                "min_object_size": 50,
                "max_object_size": 5000,
            },
            "continuous": {
                "threshold_method": "otsu",
                "min_area_ratio": 0.01,
            },
            "clustered": {
                "clustering_method": "watershed",
                "min_cluster_size": 100,
            },
            "variable": {
                "fragmentation_threshold": 0.3,
                "network_threshold": 0.7,
            },
        }

        self.output_config = {
            "save_unmixed_channels": True,
            "save_segmentation_masks": True,
            "save_overlay_images": True,
            "save_statistics": True,
            "output_format": "png",
            "dpi": 150,
        }

        self.device_config = {
            "preferred_device": "auto",
            "memory_limit_gb": 8,
            "batch_size": 1,
        }

    def _resolve_data_folder(self) -> str:
        if not os.path.isdir(self.dataset_root):
            raise FileNotFoundError(f"Dataset root not found: {self.dataset_root}")

        subdirs = [
            path
            for path in sorted(glob.glob(os.path.join(self.dataset_root, "*")))
            if os.path.isdir(path)
        ]
        if not subdirs:
            raise FileNotFoundError(f"No dataset folder found under {self.dataset_root}")
        if len(subdirs) == 1:
            return subdirs[0]

        czi_direct = sorted(glob.glob(os.path.join(self.dataset_root, "*.czi")))
        if czi_direct:
            return self.dataset_root

        raise FileNotFoundError(
            f"Multiple dataset folders found under {self.dataset_root}; set BridgeConfig.data_folder explicitly."
        )

    def _list_czi_files(self, data_folder: str) -> List[str]:
        czi_files = sorted(glob.glob(os.path.join(data_folder, "*.czi")))
        if not czi_files:
            raise FileNotFoundError(f"No .czi files found under {data_folder}")
        return czi_files

    def _resolve_dataset_paths(self, czi_files: Sequence[str]) -> tuple[str, str]:
        raw_path = self._select_raw_path(czi_files)
        unmixed_path = self._select_unmixed_path(czi_files, raw_path)
        return raw_path, unmixed_path

    def _select_raw_path(self, czi_files: Sequence[str]) -> str:
        preferred = []
        fallback = []
        for path in czi_files:
            name = _normalize_name(path)
            if _contains_any(name, self.UNMIXED_KEYWORDS):
                continue
            fallback.append(path)
            if _contains_any(name, self.RAW_KEYWORDS):
                preferred.append(path)
        if preferred:
            return preferred[0]
        if fallback:
            return fallback[0]
        return czi_files[0]

    def _select_unmixed_path(self, czi_files: Sequence[str], raw_path: str) -> str:
        preferred = []
        fallback = []
        for path in czi_files:
            if path == raw_path:
                continue
            name = _normalize_name(path)
            fallback.append(path)
            if _contains_any(name, self.UNMIXED_KEYWORDS):
                preferred.append(path)
        if preferred:
            return preferred[0]
        if fallback:
            return fallback[0]
        raise FileNotFoundError("Could not infer weak-supervision CZI file.")

    def refresh_dataset_paths(self):
        """Re-scan the dataset directory and refresh raw/unmixed file paths."""
        self.data_folder = self._resolve_data_folder()
        self.dataset_files = self._list_czi_files(self.data_folder)
        self.raw_data_path, self.unmixed_data_path = self._resolve_dataset_paths(self.dataset_files)

    def get_model_path(self, slot: str = "baseline") -> str:
        slot = str(slot).lower()
        slot_to_path = {
            "baseline": self.baseline_model_path,
            "draft": self.draft_model_path,
        }
        if slot not in slot_to_path:
            raise ValueError(f"Unsupported model slot: {slot}")
        return slot_to_path[slot]

    def get_available_model_path(self, slot: str = "baseline") -> str:
        model_path = self.get_model_path(slot)
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model slot '{slot}' is missing: {model_path}")
        return model_path

    def get_available_model_paths(self, slot: str = "baseline") -> List[str]:
        slot = str(slot).lower()
        if slot == "auto":
            available_paths = [path for path in self.model_paths if os.path.exists(path)]
            if not available_paths:
                raise FileNotFoundError(f"No model checkpoint found among: {self.model_paths}")
            return available_paths
        return [self.get_available_model_path(slot)]

    def get_default_end_to_end_output_dir(self, run_name: str) -> str:
        return os.path.join(self.end_to_end_results_dir, run_name)

    def get_default_unmixing_only_output_dir(self, run_name: str) -> str:
        return os.path.join(self.unmixing_only_results_dir, run_name)

    def validate_data_paths(self) -> bool:
        for path in (self.data_folder, self.raw_data_path, self.unmixed_data_path):
            if not os.path.exists(path):
                print(f"[ERROR] Missing bridge path: {path}")
                return False
        return True

    def get_channel_info(self) -> Dict:
        return {
            "total_input_channels": self.unmixing_params["in_channels"],
            "total_latent_channels": self.unmixing_params["latent_channels"],
            "organelle_channels": len(self.channel_mapping),
            "noise_channels": self.unmixing_params["latent_channels"] - len(self.channel_mapping),
            "channel_mapping": self.channel_mapping,
            "organelle_types": self.organelle_types,
        }

    def print_config_summary(self):
        print("=" * 60)
        print("Bridge Configuration")
        print("=" * 60)
        print(f"Project root: {self.project_root}")
        print(f"Dataset folder: {self.data_folder}")
        print(f"Raw input: {self.raw_data_path}")
        print(f"Weak supervision: {self.unmixed_data_path}")
        print(f"Detected CZI files: {len(self.dataset_files)}")
        for path in self.dataset_files:
            print(f"  - {os.path.basename(path)}")

        print("\nModel slots:")
        for slot in ("baseline", "draft"):
            model_path = self.get_model_path(slot)
            status = "OK" if os.path.exists(model_path) else "MISSING"
            print(f"  {slot}: {model_path} [{status}]")

        print("\nChannel mapping:")
        for idx, name in self.channel_mapping.items():
            organelle_type = self.organelle_types[name]
            print(f"  latent[{idx}] -> {name} ({organelle_type})")

        print(f"\nPath validation: {'PASS' if self.validate_data_paths() else 'FAIL'}")


BRIDGE_CONFIG = BridgeConfig()


def get_config() -> BridgeConfig:
    BRIDGE_CONFIG.refresh_dataset_paths()
    return BRIDGE_CONFIG


def print_config():
    get_config().print_config_summary()


if __name__ == "__main__":
    print_config()
