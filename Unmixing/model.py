"""
Variant-aware model dispatcher.

Real implementations live in:
- model_baseline.py
- model_draft.py

This file exists so older imports can keep working while train/inference code
selects the correct implementation explicitly.
"""

from importlib import import_module
from typing import Any, Dict, Optional, Tuple


MODEL_VARIANTS = ("baseline", "draft")
DEFAULT_MODEL_VARIANT = "baseline"


def normalize_model_variant(model_variant: Optional[str]) -> str:
    if model_variant is None:
        return DEFAULT_MODEL_VARIANT
    normalized = str(model_variant).strip().lower()
    if normalized not in MODEL_VARIANTS:
        raise ValueError(f"Unsupported model variant: {model_variant}")
    return normalized


def infer_model_variant_from_path(checkpoint_path: Optional[str]) -> str:
    if not checkpoint_path:
        return DEFAULT_MODEL_VARIANT

    lower_path = str(checkpoint_path).lower()
    if "draft_model" in lower_path or "model_draft" in lower_path:
        return "draft"
    if "baseline_model" in lower_path or "model_baseline" in lower_path:
        return "baseline"
    return DEFAULT_MODEL_VARIANT


def load_model_module(
    model_variant: Optional[str] = None,
    checkpoint_path: Optional[str] = None,
):
    resolved_variant = normalize_model_variant(
        model_variant or infer_model_variant_from_path(checkpoint_path)
    )
    module_name = f"model_{resolved_variant}"
    return import_module(module_name)


_DEFAULT_MODULE = load_model_module(DEFAULT_MODEL_VARIANT)

# Re-export the default symbols for compatibility with existing imports.
MODEL_VARIANT = DEFAULT_MODEL_VARIANT
SUPPORTED_NORM_TYPES = _DEFAULT_MODULE.SUPPORTED_NORM_TYPES
DEFAULT_GROUP_NORM_GROUPS = _DEFAULT_MODULE.DEFAULT_GROUP_NORM_GROUPS
OrganelleAutoencoder = _DEFAULT_MODULE.OrganelleAutoencoder
OrganelleAutoencoderTrainer = _DEFAULT_MODULE.OrganelleAutoencoderTrainer
build_normalization_layer = _DEFAULT_MODULE.build_normalization_layer
reconstruction_loss = _DEFAULT_MODULE.reconstruction_loss
semantic_anchoring_loss = _DEFAULT_MODULE.semantic_anchoring_loss
latent_activity_alignment_loss = _DEFAULT_MODULE.latent_activity_alignment_loss
latent_occupancy_alignment_loss = _DEFAULT_MODULE.latent_occupancy_alignment_loss
latent_sparsity_loss = _DEFAULT_MODULE.latent_sparsity_loss
structure_consistency_loss = _DEFAULT_MODULE.structure_consistency_loss
targeted_channel_separation_loss = _DEFAULT_MODULE.targeted_channel_separation_loss
spatial_decoupling_loss = _DEFAULT_MODULE.spatial_decoupling_loss
total_loss = _DEFAULT_MODULE.total_loss
extract_state_dict_from_checkpoint = _DEFAULT_MODULE.extract_state_dict_from_checkpoint
infer_model_config_from_state_dict = _DEFAULT_MODULE.infer_model_config_from_state_dict


def load_checkpoint_artifacts(
    checkpoint_path: str,
    map_location: str = "cpu",
    model_variant: Optional[str] = None,
) -> Tuple[Any, Dict[str, Any], Dict[str, Any]]:
    module = load_model_module(model_variant=model_variant, checkpoint_path=checkpoint_path)
    checkpoint, state_dict, metadata = module.load_checkpoint_artifacts(
        checkpoint_path,
        map_location=map_location,
    )
    if isinstance(metadata, dict):
        metadata.setdefault("model_variant", infer_model_variant_from_path(checkpoint_path))
    return checkpoint, state_dict, metadata


def build_training_checkpoint(
    model,
    optimizer=None,
    scheduler=None,
    epoch: Optional[int] = None,
    history: Optional[Dict[str, Any]] = None,
    training_config: Optional[Dict[str, Any]] = None,
    extra_metadata: Optional[Dict[str, Any]] = None,
    model_variant: Optional[str] = None,
) -> Dict[str, Any]:
    resolved_variant = normalize_model_variant(model_variant)
    module = load_model_module(model_variant=resolved_variant)
    checkpoint = module.build_training_checkpoint(
        model,
        optimizer=optimizer,
        scheduler=scheduler,
        epoch=epoch,
        history=history,
        training_config=training_config,
        extra_metadata=extra_metadata,
    )
    if isinstance(checkpoint, dict):
        checkpoint.setdefault("model_variant", resolved_variant)
    return checkpoint


def build_model_from_checkpoint(
    checkpoint_path: str,
    map_location: str = "cpu",
    default_model_config: Optional[Dict[str, Any]] = None,
    model_variant: Optional[str] = None,
):
    resolved_variant = normalize_model_variant(
        model_variant or infer_model_variant_from_path(checkpoint_path)
    )
    module = load_model_module(model_variant=resolved_variant)
    model, metadata = module.build_model_from_checkpoint(
        checkpoint_path,
        map_location=map_location,
        default_model_config=default_model_config,
    )
    if isinstance(metadata, dict):
        metadata.setdefault("model_variant", resolved_variant)
    return model, metadata


def __getattr__(name: str):
    return getattr(_DEFAULT_MODULE, name)
