"""Runtime segmentation profiles for end-to-end inference.

Edit the ``draft`` profile when experimenting. Keep ``baseline`` as the
regenerable reference profile.
"""

from __future__ import annotations

from copy import deepcopy

from .segmentation_config import SegmentationConfig


SUPPORTED_PROFILES = ("baseline", "draft")


def build_runtime_segmentation_config(use_gpu: bool, profile: str = "baseline") -> SegmentationConfig:
    profile = (profile or "baseline").lower()
    if profile not in SUPPORTED_PROFILES:
        raise ValueError(
            f"Unknown segmentation profile '{profile}'. "
            f"Choose one of: {', '.join(SUPPORTED_PROFILES)}"
        )

    config = SegmentationConfig()
    _apply_runtime_defaults(config, use_gpu)
    _apply_baseline(config)
    if profile == "draft":
        _apply_draft(config)
    return config


def _apply_runtime_defaults(config: SegmentationConfig, use_gpu: bool) -> None:
    config.postprocessing.apply_opening = False
    config.postprocessing.apply_closing = False
    config.postprocessing.remove_small_objects = False
    config.postprocessing.fill_holes = False
    config.postprocessing.apply_size_filter = False

    for strategy_name in ("discrete", "continuous", "clustered", "variable"):
        strategy = config.segmentation.get(strategy_name)
        if strategy is not None:
            strategy.parameters["use_gpu"] = bool(use_gpu)


def _apply_baseline(config: SegmentationConfig) -> None:
    """Current reference cutting profile."""
    discrete = config.segmentation.get("discrete")
    if discrete is not None:
        discrete.primary_method = "cellpose"
        discrete.fallback_method = "log"
        discrete.parameters["organelle_method_overrides"] = {
            "lysosome": {
                "primary_method": "log",
                "fallback_method": "log",
                "parameters": {
                    "fast_blob_mode": True,
                    "fast_blob_max_pixels": 180000,
                    "background_subtraction": True,
                    "background_sigma": 16.0,
                    "white_tophat_radius": 3,
                    "detection_floor_quantile": 0.85,
                    "log_sigma_min": 0.8,
                    "log_sigma_max": 6.0,
                    "log_num_sigma": 8,
                    "log_threshold": 0.055,
                    "peak_sigma": 1.0,
                    "peak_min_distance": 4,
                    "peak_threshold_abs": 0.055,
                    "peak_threshold_rel": 0.0,
                    "peak_max_peaks": 2200,
                    "peak_radius": 3,
                    "threshold_method": "triangle",
                    "min_area": 4,
                    "max_area": 450,
                    "morphology_kernel_size": 1,
                    "apply_opening": False,
                    "apply_closing": False,
                    "refine_with_watershed": True,
                    "watershed_seed_dilation": 1,
                    "max_watershed_markers": 500,
                    "max_watershed_foreground_pixels": 50000,
                    "component_min_mean_intensity": 0.12,
                    "component_min_integrated_intensity": 0.7,
                },
            },
            "peroxisome": {
                "primary_method": "log",
                "fallback_method": "log",
                "parameters": {
                    "log_sigma_min": 0.8,
                    "log_sigma_max": 6.0,
                    "log_num_sigma": 7,
                    "log_threshold": 0.09,
                    "threshold_method": "otsu",
                    "min_area": 10,
                    "max_area": 1500,
                    "morphology_kernel_size": 1,
                    "apply_opening": False,
                    "apply_closing": False,
                },
            },
            "lipid_droplet": {
                "primary_method": "cellpose",
                "fallback_method": "log",
                "parameters": {
                    "cellpose_diameter": 24,
                    "min_area": 12,
                    "max_area": 5000,
                },
            },
        }

    continuous = config.segmentation.get("continuous")
    if continuous is not None:
        continuous.fallback_method = "tubeness"
        continuous.parameters.update(
            {
                "threshold": 0.35,
                "tubeness_sigma_min": 1.0,
                "tubeness_sigma_max": 6.0,
                "tubeness_sigma_step": 1.0,
                "background_subtraction": True,
                "background_sigma": 24.0,
                "tubeness_threshold": 0.10,
                "tubeness_percentile": 90.0,
                "tubeness_intensity_weight": 0.08,
                "tubeness_support_threshold": 0.03,
                "tubeness_support_threshold_method": "mean",
                "tubeness_support_threshold_scale": 0.65,
                "tubeness_closing_radius": 2,
                "tubeness_dilation_radius": 0,
                "semantic_mask": True,
                "morphology_kernel_size": 1,
                "apply_opening": False,
                "apply_closing": False,
                "min_area": 150,
            }
        )

    clustered = config.segmentation.get("clustered")
    if clustered is not None:
        clustered.primary_method = "threshold"
        clustered.fallback_method = "threshold"
        clustered.parameters.update(
            {
                "threshold_method": "triangle",
                "morphology_kernel_size": 2,
                "apply_opening": True,
                "apply_closing": True,
                "opening_iterations": 1,
                "closing_iterations": 2,
                "min_area": 120,
                "max_area": 80000,
                "max_objects": 2,
                "border_margin": 18,
                "min_component_mean_intensity": 0.12,
            }
        )

    variable = config.segmentation.get("variable")
    if variable is not None:
        variable.parameters.update(
            {
                "min_area": 100,
                "morphology_kernel_size": 1,
                "discrete_params": {
                    "cellpose_diameter": 18,
                    "log_sigma_min": 0.8,
                    "log_sigma_max": 8.0,
                    "threshold_method": "triangle",
                },
                "continuous_params": {
                    "threshold": 0.25,
                    "skeleton_method": "zhang",
                    "network_method": "tubeness",
                    "force_network_method": True,
                    "tubeness_sigma_min": 0.8,
                    "tubeness_sigma_max": 5.0,
                    "tubeness_sigma_step": 0.8,
                    "background_subtraction": True,
                    "background_sigma": 20.0,
                    "tubeness_threshold": 0.10,
                    "tubeness_percentile": 90.0,
                    "tubeness_intensity_weight": 0.10,
                    "tubeness_support_threshold": 0.03,
                    "tubeness_support_threshold_method": "mean",
                    "tubeness_support_threshold_scale": 0.75,
                    "tubeness_closing_radius": 1,
                    "tubeness_dilation_radius": 0,
                    "semantic_mask": True,
                },
            }
        )


def _apply_draft(config: SegmentationConfig) -> None:
    """Sandbox cutting profile.

    It starts equivalent to baseline. Tune only this function when testing new
    cutting rules, then run with ``--segmentation_profile draft``.
    """
    for strategy in config.segmentation.values():
        strategy.parameters = deepcopy(strategy.parameters)

    # First-pass draft tuning: optimize only discrete organelles while keeping
    # the structural channels identical to baseline. This keeps comparisons
    # clean and easy to roll back.
    discrete = config.segmentation.get("discrete")
    if discrete is not None:
        overrides = deepcopy(discrete.parameters.get("organelle_method_overrides", {}))

        lysosome = deepcopy(overrides.get("lysosome", {}))
        lysosome_params = deepcopy(lysosome.get("parameters", {}))
        lysosome_params.update(
            {
                "fast_blob_mode": True,
                "fast_blob_max_pixels": 180000,
                "log_sigma_min": 0.7,
                "log_sigma_max": 6.0,
                "log_num_sigma": 9,
                "log_threshold": 0.028,
                "peak_sigma": 1.1,
                "peak_min_distance": 4,
                "peak_threshold_abs": 0.028,
                "peak_threshold_rel": 0.0,
                "peak_max_peaks": 3500,
                "peak_radius": 3,
                "min_area": 3,
                "max_area": 900,
                "refine_with_watershed": True,
                "watershed_seed_dilation": 1,
                "max_watershed_markers": 600,
                "max_watershed_foreground_pixels": 80000,
                "component_min_mean_intensity": 0.10,
            }
        )
        lysosome["parameters"] = lysosome_params
        overrides["lysosome"] = lysosome

        peroxisome = deepcopy(overrides.get("peroxisome", {}))
        peroxisome_params = deepcopy(peroxisome.get("parameters", {}))
        peroxisome_params.update(
            {
                "fast_blob_mode": True,
                "fast_blob_max_pixels": 180000,
                "log_sigma_min": 0.7,
                "log_sigma_max": 5.5,
                "log_num_sigma": 8,
                "log_threshold": 0.075,
                "peak_sigma": 1.0,
                "peak_min_distance": 5,
                "peak_threshold_abs": 0.075,
                "peak_threshold_rel": 0.0,
                "peak_max_peaks": 2500,
                "peak_radius": 4,
                "min_area": 8,
                "max_area": 1800,
                "refine_with_watershed": True,
                "watershed_seed_dilation": 1,
                "max_watershed_markers": 600,
                "max_watershed_foreground_pixels": 80000,
                "component_min_mean_intensity": 0.12,
            }
        )
        peroxisome["parameters"] = peroxisome_params
        overrides["peroxisome"] = peroxisome

        lipid_droplet = deepcopy(overrides.get("lipid_droplet", {}))
        lipid_params = deepcopy(lipid_droplet.get("parameters", {}))
        lipid_params.update(
            {
                "cellpose_diameter": 28,
                "min_area": 16,
                "max_area": 7000,
                # Lipid droplets can be genuinely few; do not fallback to LoG
                # just because Cellpose returned only a handful of objects.
                "min_objects_count_for_cellpose": 2,
                "min_mask_coverage_ratio_for_cellpose": 2e-4,
                "component_min_mean_intensity": 0.08,
            }
        )
        lipid_droplet["parameters"] = lipid_params
        overrides["lipid_droplet"] = lipid_droplet

        discrete.parameters["organelle_method_overrides"] = overrides
