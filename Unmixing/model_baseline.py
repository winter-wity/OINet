"""
Cell-organelle interaction autoencoder model.

This file restores the previous training behavior for the unmixing model:
- 28-channel input
- 7-channel latent representation
- 28-channel reconstruction
"""

import os
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


MODEL_VARIANT = "baseline"
SUPPORTED_NORM_TYPES = ("batch", "group")
DEFAULT_GROUP_NORM_GROUPS = 8


def _resolve_group_count(num_channels: int, requested_groups: int) -> int:
    """Pick the largest valid group count that divides num_channels."""
    groups = max(1, min(int(requested_groups), int(num_channels)))
    while groups > 1 and num_channels % groups != 0:
        groups -= 1
    return groups


def build_normalization_layer(
    num_channels: int,
    norm_type: str = "group",
    group_norm_groups: int = DEFAULT_GROUP_NORM_GROUPS,
) -> nn.Module:
    """Build a 2D normalization layer for the convolution block."""
    if norm_type == "batch":
        return nn.BatchNorm2d(num_channels)
    if norm_type == "group":
        groups = _resolve_group_count(num_channels, group_norm_groups)
        return nn.GroupNorm(groups, num_channels)
    raise ValueError(f"Unsupported norm_type: {norm_type}")


class ConvBlock(nn.Module):
    """Standard Conv2d -> normalization -> ReLU block."""

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size=3,
        padding=1,
        norm_type: str = "group",
        group_norm_groups: int = DEFAULT_GROUP_NORM_GROUPS,
    ):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, padding=padding),
            build_normalization_layer(
                out_channels,
                norm_type=norm_type,
                group_norm_groups=group_norm_groups,
            ),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class Encoder(nn.Module):
    """Encode the 28-channel input into a non-negative latent representation."""

    def __init__(
        self,
        in_channels=32,
        latent_channels=6,
        base_filters=64,
        norm_type: str = "group",
        group_norm_groups: int = DEFAULT_GROUP_NORM_GROUPS,
    ):
        super().__init__()
        self.conv_blocks = nn.Sequential(
            ConvBlock(
                in_channels,
                base_filters,
                kernel_size=3,
                padding=1,
                norm_type=norm_type,
                group_norm_groups=group_norm_groups,
            ),
            ConvBlock(
                base_filters,
                base_filters * 2,
                kernel_size=3,
                padding=1,
                norm_type=norm_type,
                group_norm_groups=group_norm_groups,
            ),
            ConvBlock(
                base_filters * 2,
                base_filters * 4,
                kernel_size=3,
                padding=1,
                norm_type=norm_type,
                group_norm_groups=group_norm_groups,
            ),
            ConvBlock(
                base_filters * 4,
                base_filters * 2,
                kernel_size=3,
                padding=1,
                norm_type=norm_type,
                group_norm_groups=group_norm_groups,
            ),
            nn.Conv2d(base_filters * 2, latent_channels, kernel_size=1),
            nn.Softplus(),
        )

    def forward(self, x):
        return self.conv_blocks(x)


class Decoder(nn.Module):
    """Decode the latent channels back to the normalized 28-channel image."""

    def __init__(
        self,
        latent_channels=6,
        out_channels=32,
        base_filters=64,
        norm_type: str = "group",
        group_norm_groups: int = DEFAULT_GROUP_NORM_GROUPS,
    ):
        super().__init__()
        self.conv_blocks = nn.Sequential(
            ConvBlock(
                latent_channels,
                base_filters * 2,
                kernel_size=3,
                padding=1,
                norm_type=norm_type,
                group_norm_groups=group_norm_groups,
            ),
            ConvBlock(
                base_filters * 2,
                base_filters * 4,
                kernel_size=3,
                padding=1,
                norm_type=norm_type,
                group_norm_groups=group_norm_groups,
            ),
            ConvBlock(
                base_filters * 4,
                base_filters * 2,
                kernel_size=3,
                padding=1,
                norm_type=norm_type,
                group_norm_groups=group_norm_groups,
            ),
            ConvBlock(
                base_filters * 2,
                base_filters,
                kernel_size=3,
                padding=1,
                norm_type=norm_type,
                group_norm_groups=group_norm_groups,
            ),
            nn.Conv2d(base_filters, out_channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, z):
        return self.conv_blocks(z)


class OrganelleAutoencoder(nn.Module):
    """
    Organelle autoencoder.

    Architecture:
    - encoder: 28 channels -> 7 latent channels
    - decoder: 7 latent channels -> 28 channels
    """

    def __init__(
        self,
        in_channels=28,
        latent_channels=7,
        base_filters=32,
        norm_type: str = "group",
        group_norm_groups: int = DEFAULT_GROUP_NORM_GROUPS,
    ):
        super().__init__()
        if norm_type not in SUPPORTED_NORM_TYPES:
            raise ValueError(
                f"Unsupported norm_type {norm_type!r}. Supported values: {SUPPORTED_NORM_TYPES}"
            )

        self.in_channels = in_channels
        self.latent_channels = latent_channels
        self.base_filters = base_filters
        self.norm_type = norm_type
        self.group_norm_groups = int(group_norm_groups)

        self.encoder = Encoder(
            in_channels,
            latent_channels,
            base_filters,
            norm_type=norm_type,
            group_norm_groups=group_norm_groups,
        )
        self.decoder = Decoder(
            latent_channels,
            in_channels,
            base_filters,
            norm_type=norm_type,
            group_norm_groups=group_norm_groups,
        )

    def forward(self, x):
        z = self.encoder(x)
        x_hat = self.decoder(z)
        return x_hat, z

    def get_config(self) -> Dict[str, Any]:
        """Return the model architecture config for checkpointing."""
        return {
            "in_channels": self.in_channels,
            "latent_channels": self.latent_channels,
            "base_filters": self.base_filters,
            "norm_type": self.norm_type,
            "group_norm_groups": self.group_norm_groups,
        }


def extract_state_dict_from_checkpoint(checkpoint: Any) -> Dict[str, torch.Tensor]:
    """Extract a model state dict from either a rich checkpoint or a legacy .pth."""
    if isinstance(checkpoint, dict):
        if "model_state_dict" in checkpoint and isinstance(checkpoint["model_state_dict"], dict):
            return checkpoint["model_state_dict"]
        if "state_dict" in checkpoint and isinstance(checkpoint["state_dict"], dict):
            return checkpoint["state_dict"]
        if checkpoint and all(torch.is_tensor(value) for value in checkpoint.values()):
            return checkpoint
    raise TypeError("Unsupported checkpoint format: expected a state_dict or rich checkpoint dict")


def infer_model_config_from_state_dict(
    state_dict: Dict[str, torch.Tensor],
    default_group_norm_groups: int = DEFAULT_GROUP_NORM_GROUPS,
) -> Dict[str, Any]:
    """Infer the autoencoder architecture from a loaded state dict."""
    first_conv_weight = state_dict.get("encoder.conv_blocks.0.block.0.weight")
    latent_projection_weight = state_dict.get("encoder.conv_blocks.4.weight")

    if first_conv_weight is None or latent_projection_weight is None:
        return {
            "in_channels": 28,
            "latent_channels": 7,
            "base_filters": 32,
            "norm_type": "batch",
            "group_norm_groups": default_group_norm_groups,
        }

    has_batch_stats = any(
        key.endswith("running_mean") or key.endswith("running_var")
        for key in state_dict
    )

    return {
        "in_channels": int(first_conv_weight.shape[1]),
        "latent_channels": int(latent_projection_weight.shape[0]),
        "base_filters": int(first_conv_weight.shape[0]),
        "norm_type": "batch" if has_batch_stats else "group",
        "group_norm_groups": int(default_group_norm_groups),
    }


def load_checkpoint_artifacts(
    checkpoint_path: str,
    map_location: str = "cpu",
) -> Tuple[Any, Dict[str, torch.Tensor], Dict[str, Any]]:
    """Load checkpoint data and normalize metadata across legacy and rich formats."""
    checkpoint = torch.load(checkpoint_path, map_location=map_location)
    state_dict = extract_state_dict_from_checkpoint(checkpoint)

    metadata: Dict[str, Any] = {}
    if isinstance(checkpoint, dict):
        for key, value in checkpoint.items():
            if key in {"model_state_dict", "state_dict"}:
                continue
            metadata[key] = value

    metadata["model_config"] = dict(
        metadata.get("model_config") or infer_model_config_from_state_dict(state_dict)
    )
    return checkpoint, state_dict, metadata


def build_training_checkpoint(
    model: OrganelleAutoencoder,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    epoch: Optional[int] = None,
    history: Optional[Dict[str, Any]] = None,
    training_config: Optional[Dict[str, Any]] = None,
    extra_metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Create a rich training checkpoint with model config and optimizer state."""
    checkpoint: Dict[str, Any] = {
        "model_state_dict": model.state_dict(),
        "model_config": model.get_config(),
        "model_variant": MODEL_VARIANT,
    }
    if optimizer is not None:
        checkpoint["optimizer_state_dict"] = optimizer.state_dict()
    if scheduler is not None:
        checkpoint["scheduler_state_dict"] = scheduler.state_dict()
    if epoch is not None:
        checkpoint["epoch"] = int(epoch)
    if history is not None:
        checkpoint["history"] = history
    if training_config is not None:
        checkpoint["training_config"] = training_config
    if extra_metadata:
        checkpoint.update(extra_metadata)
    return checkpoint


def build_model_from_checkpoint(
    checkpoint_path: str,
    map_location: str = "cpu",
    default_model_config: Optional[Dict[str, Any]] = None,
) -> Tuple[OrganelleAutoencoder, Dict[str, Any]]:
    """Instantiate and load an autoencoder directly from a checkpoint path."""
    _, state_dict, metadata = load_checkpoint_artifacts(checkpoint_path, map_location=map_location)
    model_config = dict(default_model_config or {})
    model_config.update(metadata.get("model_config", {}))

    model = OrganelleAutoencoder(**model_config)
    model.load_state_dict(state_dict)
    return model, metadata


def reconstruction_loss(x, x_hat):
    """Mean squared reconstruction error."""
    return torch.mean((x - x_hat) ** 2)


def _prepare_channel_weights(channel_weights, num_channels, device, dtype):
    """Create normalized per-channel weights on the target device."""
    if channel_weights is None:
        weights = torch.ones(num_channels, device=device, dtype=dtype)
    else:
        weights = torch.as_tensor(channel_weights, device=device, dtype=dtype)
        if weights.numel() != num_channels:
            raise ValueError(
                f"channel_weights length {weights.numel()} does not match num_channels {num_channels}"
            )

    weights = torch.clamp(weights, min=1e-6)
    return weights / weights.mean()


def semantic_anchoring_loss(
    z,
    y_weak,
    weight=1.0,
    channel_weights=None,
    positive_region_emphasis=2.0,
):
    """Align latent channels to the weak supervision channels."""
    diff = (z - y_weak) ** 2

    if positive_region_emphasis > 0:
        diff = diff * (1.0 + positive_region_emphasis * torch.clamp(y_weak, 0.0, 1.0))

    per_channel_loss = diff.mean(dim=(0, 2, 3))
    weights = _prepare_channel_weights(
        channel_weights, per_channel_loss.numel(), per_channel_loss.device, per_channel_loss.dtype
    )
    return weight * torch.sum(per_channel_loss * weights)


def latent_activity_alignment_loss(z, y_weak, channel_weights=None, mean_weight=1.0, energy_weight=0.5):
    """Align per-channel activation statistics between prediction and target."""
    z_mean = z.mean(dim=(0, 2, 3))
    y_mean = y_weak.mean(dim=(0, 2, 3))

    z_energy = torch.sqrt(torch.mean(z ** 2, dim=(0, 2, 3)) + 1e-8)
    y_energy = torch.sqrt(torch.mean(y_weak ** 2, dim=(0, 2, 3)) + 1e-8)

    weights = _prepare_channel_weights(channel_weights, z_mean.numel(), z_mean.device, z_mean.dtype)
    mean_loss = torch.sum(((z_mean - y_mean) ** 2) * weights)
    energy_loss = torch.sum(((z_energy - y_energy) ** 2) * weights)
    return mean_weight * mean_loss + energy_weight * energy_loss


def latent_occupancy_alignment_loss(
    z,
    y_weak,
    channel_weights=None,
    occupancy_threshold=0.05,
    occupancy_softness=0.02,
    exclude_last_channel=True,
):
    """
    Align the soft foreground occupancy between predicted and target latent maps.

    Mean / energy alignment alone can still allow "whole-image haze". This loss
    directly constrains how much area each channel occupies above a soft threshold.
    """
    if exclude_last_channel and z.shape[1] > 1:
        z = z[:, :-1]
        y_weak = y_weak[:, :-1]

    z_clamped = torch.clamp(z, 0.0, 1.0)
    y_clamped = torch.clamp(y_weak, 0.0, 1.0)
    softness = max(float(occupancy_softness), 1e-6)

    pred_occupancy = torch.sigmoid((z_clamped - occupancy_threshold) / softness)
    target_occupancy = torch.sigmoid((y_clamped - occupancy_threshold) / softness)

    pred_ratio = pred_occupancy.mean(dim=(0, 2, 3))
    target_ratio = target_occupancy.mean(dim=(0, 2, 3))

    weights = _prepare_channel_weights(
        channel_weights,
        pred_ratio.numel(),
        pred_ratio.device,
        pred_ratio.dtype,
    )
    return torch.sum(((pred_ratio - target_ratio) ** 2) * weights)


def latent_sparsity_loss(
    z,
    sparse_channels=None,
    noise_channel_index=-1,
    noise_weight=0.0,
):
    """Encourage organelle channels to remain spatially sparse."""
    num_channels = z.shape[1]

    if sparse_channels is None:
        sparse_channels = list(range(num_channels))
        if num_channels > 0:
            resolved_noise_index = noise_channel_index % num_channels
            sparse_channels = [idx for idx in sparse_channels if idx != resolved_noise_index]

    if not sparse_channels:
        return z.new_tensor(0.0)

    weights = torch.ones(num_channels, device=z.device, dtype=z.dtype)
    if num_channels > 0:
        weights[noise_channel_index % num_channels] = noise_weight

    sparse_term = z[:, sparse_channels].mean(dim=(0, 2, 3))
    sparse_weights = weights[sparse_channels]
    sparse_weights = sparse_weights / sparse_weights.sum().clamp_min(1e-6)
    return torch.sum(sparse_term * sparse_weights)


def structure_consistency_loss(
    z,
    y_weak,
    channel_weights=None,
    structure_threshold=0.08,
    structure_softness=0.04,
    dice_weight=0.5,
    bce_weight=0.5,
    exclude_last_channel=True,
):
    """Match the foreground structure of predicted and target latent maps."""
    if exclude_last_channel and z.shape[1] > 1:
        z = z[:, :-1]
        y_weak = y_weak[:, :-1]

    z_clamped = torch.clamp(z, 0.0, 1.0)
    y_clamped = torch.clamp(y_weak, 0.0, 1.0)

    pred_structure = torch.sigmoid((z_clamped - structure_threshold) / max(structure_softness, 1e-6))
    target_structure = torch.sigmoid((y_clamped - structure_threshold) / max(structure_softness, 1e-6))

    weights = _prepare_channel_weights(
        channel_weights,
        pred_structure.shape[1],
        pred_structure.device,
        pred_structure.dtype,
    )

    bce = F.binary_cross_entropy(pred_structure, target_structure, reduction="none")
    bce = bce.mean(dim=(0, 2, 3))

    intersection = (pred_structure * target_structure).sum(dim=(0, 2, 3))
    denominator = pred_structure.sum(dim=(0, 2, 3)) + target_structure.sum(dim=(0, 2, 3))
    dice = 1.0 - ((2.0 * intersection + 1e-6) / (denominator + 1e-6))

    return torch.sum((bce_weight * bce + dice_weight * dice) * weights)


def targeted_channel_separation_loss(
    z,
    y_weak,
    target_pairs=((3, 4), (3, 5), (4, 5)),
    structure_threshold=0.08,
    structure_softness=0.04,
    overlap_weight=0.6,
    difference_weight=0.4,
):
    """Encourage ER / golgi / mitochondria channels to stay distinct."""
    if z.shape[1] <= 1:
        return z.new_tensor(0.0)

    z_clamped = torch.clamp(z, 0.0, 1.0)
    y_clamped = torch.clamp(y_weak, 0.0, 1.0)
    softness = max(structure_softness, 1e-6)

    pred_structure = torch.sigmoid((z_clamped - structure_threshold) / softness)
    target_structure = torch.sigmoid((y_clamped - structure_threshold) / softness)

    pair_losses = []
    for idx_a, idx_b in target_pairs:
        if idx_a >= pred_structure.shape[1] or idx_b >= pred_structure.shape[1]:
            continue

        pred_a = pred_structure[:, idx_a]
        pred_b = pred_structure[:, idx_b]
        target_a = target_structure[:, idx_a]
        target_b = target_structure[:, idx_b]

        pred_overlap = pred_a * pred_b
        target_overlap = target_a * target_b
        overlap_penalty = F.relu(pred_overlap - target_overlap).mean()

        pred_difference = pred_a - pred_b
        target_difference = target_a - target_b
        difference_penalty = torch.mean((pred_difference - target_difference) ** 2)

        pair_losses.append(
            overlap_weight * overlap_penalty + difference_weight * difference_penalty
        )

    if not pair_losses:
        return z.new_tensor(0.0)

    return torch.stack(pair_losses).mean()


def spatial_decoupling_loss(z, lambda_decouple=1.0, exclude_last_channel=True):
    """
    Penalize overlap between latent channels.

    This restores the previous effective behavior used before the recent changes.
    """
    if exclude_last_channel and z.shape[1] > 1:
        z = z[:, :-1]

    batch_size, num_channels, h, w = z.shape
    if num_channels <= 1:
        return z.new_tensor(0.0)

    z_flat = z.view(batch_size, num_channels, -1)
    channel_norm = torch.linalg.norm(z_flat, dim=2, keepdim=True).clamp_min(1e-6)
    normalized = z_flat / channel_norm

    overlap_terms = []
    for i in range(num_channels):
        for j in range(i + 1, num_channels):
            overlap = torch.mean(torch.abs(normalized[:, i, :] * normalized[:, j, :]), dim=1)
            overlap_terms.append(overlap.mean())

    if not overlap_terms:
        return z.new_tensor(0.0)

    return lambda_decouple * torch.stack(overlap_terms).mean()


def total_loss(
    x,
    x_hat,
    z,
    y_weak,
    alpha=1.0,
    beta=1.0,
    gamma=1.0,
    beta_seg_weight=1.0,
    delta=0.25,
    eta=0.02,
    theta=0.20,
    kappa=0.20,
    iota=0.15,
    channel_weights=None,
    positive_region_emphasis=2.0,
    exclude_noise_channel_from_decouple=True,
    sparsity_noise_weight=0.0,
    structure_threshold=0.08,
    structure_softness=0.04,
    occupancy_threshold=0.05,
    occupancy_softness=0.02,
    return_components=False,
):
    """Combined training loss."""
    l_rec = reconstruction_loss(x, x_hat)
    l_seg = semantic_anchoring_loss(
        z,
        y_weak,
        weight=beta_seg_weight,
        channel_weights=channel_weights,
        positive_region_emphasis=positive_region_emphasis,
    )
    l_activity = latent_activity_alignment_loss(z, y_weak, channel_weights=channel_weights)
    l_sparse = latent_sparsity_loss(
        z,
        noise_channel_index=-1,
        noise_weight=sparsity_noise_weight,
    )
    l_occupancy = latent_occupancy_alignment_loss(
        z,
        y_weak,
        channel_weights=channel_weights[:-1] if channel_weights is not None and len(channel_weights) > 1 else None,
        occupancy_threshold=occupancy_threshold,
        occupancy_softness=occupancy_softness,
    )
    l_structure = structure_consistency_loss(
        z,
        y_weak,
        channel_weights=channel_weights[:-1] if channel_weights is not None and len(channel_weights) > 1 else None,
        structure_threshold=structure_threshold,
        structure_softness=structure_softness,
    )
    l_targeted_separation = targeted_channel_separation_loss(
        z,
        y_weak,
        structure_threshold=structure_threshold,
        structure_softness=structure_softness,
    )
    l_decouple = spatial_decoupling_loss(
        z,
        lambda_decouple=1.0,
        exclude_last_channel=exclude_noise_channel_from_decouple,
    )

    total = (
        alpha * l_rec
        + beta * l_seg
        + gamma * l_decouple
        + delta * l_activity
        + eta * l_sparse
        + iota * l_occupancy
        + theta * l_structure
        + kappa * l_targeted_separation
    )

    if return_components:
        return total, {
            "reconstruction": l_rec.detach(),
            "semantic": l_seg.detach(),
            "decouple": l_decouple.detach(),
            "activity": l_activity.detach(),
            "sparsity": l_sparse.detach(),
            "occupancy": l_occupancy.detach(),
            "structure": l_structure.detach(),
            "targeted_separation": l_targeted_separation.detach(),
        }

    return total


class OrganelleAutoencoderTrainer:
    """Trainer that restores the previous scheduling and checkpoint selection behavior."""

    def __init__(
        self,
        model,
        optimizer,
        device="cuda",
        channel_weights=None,
        latent_nonzero_threshold=1e-2,
        scheduler=None,
        grad_clip_norm: Optional[float] = None,
        early_stopping_patience: Optional[int] = None,
        early_stopping_min_delta: float = 0.0,
        schedule_mode: str = "stable",
        training_config: Optional[Dict[str, Any]] = None,
    ):
        self.model = model
        self.optimizer = optimizer
        self.device = device
        self.channel_weights = channel_weights
        self.latent_nonzero_threshold = latent_nonzero_threshold
        self.scheduler = scheduler
        self.grad_clip_norm = grad_clip_norm
        self.early_stopping_patience = early_stopping_patience
        self.early_stopping_min_delta = early_stopping_min_delta
        self.schedule_mode = schedule_mode
        self.training_config = training_config or {}
        self.loss_history = []
        self.val_loss_history = []
        self.train_diagnostics_history = []
        self.val_diagnostics_history = []
        self.lr_history = []
        self.hyperparameter_history = []

    def _init_epoch_diagnostics(self, num_channels):
        zeros = torch.zeros(num_channels, dtype=torch.float32)
        return {
            "pred_mean": zeros.clone(),
            "pred_max": zeros.clone(),
            "pred_nonzero": zeros.clone(),
            "target_mean": zeros.clone(),
            "target_nonzero": zeros.clone(),
        }

    def _update_epoch_diagnostics(self, diagnostics, z, y_weak):
        diagnostics["pred_mean"] += z.mean(dim=(0, 2, 3)).detach().cpu()
        diagnostics["pred_max"] += z.amax(dim=(0, 2, 3)).detach().cpu()
        diagnostics["pred_nonzero"] += (
            (z > self.latent_nonzero_threshold).float().mean(dim=(0, 2, 3)).detach().cpu()
        )
        diagnostics["target_mean"] += y_weak.mean(dim=(0, 2, 3)).detach().cpu()
        diagnostics["target_nonzero"] += (
            (y_weak > self.latent_nonzero_threshold).float().mean(dim=(0, 2, 3)).detach().cpu()
        )

    def _finalize_epoch_diagnostics(self, diagnostics, num_batches):
        if diagnostics is None:
            return {
                "pred_mean": [],
                "pred_max": [],
                "pred_nonzero": [],
                "target_mean": [],
                "target_nonzero": [],
            }
        result = {}
        for key, value in diagnostics.items():
            result[key] = (value / max(1, num_batches)).tolist()
        return result

    def _format_channel_values(self, values):
        return " | ".join(f"c{idx}={value:.3f}" for idx, value in enumerate(values))

    def get_hyperparameters(self, epoch, total_epochs):
        """Choose training hyperparameters for the current epoch."""
        phase_ratio = epoch / max(1, total_epochs)
        alpha = 1.0
        beta_seg_weight = 1.0

        if self.schedule_mode == "legacy":
            if phase_ratio < 0.2:
                beta = 0.6
                delta = 0.35
                eta = 0.015
                iota = 0.10
                theta = 0.15
                kappa = 0.12
            elif phase_ratio < 0.7:
                beta = 0.9
                delta = 0.30
                eta = 0.025
                iota = 0.14
                theta = 0.20
                kappa = 0.20
            else:
                beta = 1.2
                delta = 0.25
                eta = 0.035
                iota = 0.18
                theta = 0.25
                kappa = 0.28
            gamma = 0.1
            positive_region_emphasis = 2.5
        else:
            # A milder schedule is more stable for small batch training.
            if phase_ratio < 0.15:
                beta = 0.55
                delta = 0.22
                eta = 0.010
                iota = 0.10
                theta = 0.10
                kappa = 0.10
            elif phase_ratio < 0.75:
                beta = 0.70
                delta = 0.20
                eta = 0.015
                iota = 0.12
                theta = 0.14
                kappa = 0.14
            else:
                beta = 0.75
                delta = 0.18
                eta = 0.018
                iota = 0.15
                theta = 0.16
                kappa = 0.16
            gamma = 0.08
            positive_region_emphasis = 2.0

        return {
            "alpha": alpha,
            "beta": beta,
            "gamma": gamma,
            "beta_seg_weight": beta_seg_weight,
            "delta": delta,
            "eta": eta,
            "iota": iota,
            "theta": theta,
            "kappa": kappa,
            "positive_region_emphasis": positive_region_emphasis,
            "sparsity_noise_weight": 0.0,
            "structure_threshold": 0.08,
            "structure_softness": 0.04,
            "occupancy_threshold": 0.05,
            "occupancy_softness": 0.02,
        }

    def _compute_selection_metrics(self, val_loss: float, diagnostics: Dict[str, Any]) -> Dict[str, float]:
        """
        Build a downstream-oriented validation selection metric.

        We still report the plain validation loss, but checkpoint selection should
        also penalize overly diffuse latent occupancy and a dominant noise channel.
        """
        pred_mean = diagnostics.get("pred_mean", [])
        pred_nonzero = diagnostics.get("pred_nonzero", [])
        target_nonzero = diagnostics.get("target_nonzero", [])

        organelle_channels = max(0, len(pred_mean) - 1)
        organelle_pred_nz = pred_nonzero[:organelle_channels] if organelle_channels else pred_nonzero
        organelle_target_nz = target_nonzero[:organelle_channels] if organelle_channels else target_nonzero
        organelle_pred_mean = pred_mean[:organelle_channels] if organelle_channels else pred_mean

        if organelle_pred_nz and organelle_target_nz:
            occupancy_gap = sum(
                abs(float(pred_value) - float(target_value))
                for pred_value, target_value in zip(organelle_pred_nz, organelle_target_nz)
            ) / max(1, len(organelle_pred_nz))
            diffuse_penalty = sum(
                max(0.0, float(pred_value) - float(target_value))
                for pred_value, target_value in zip(organelle_pred_nz, organelle_target_nz)
            ) / max(1, len(organelle_pred_nz))
        else:
            occupancy_gap = 0.0
            diffuse_penalty = 0.0

        if organelle_pred_mean:
            organelle_mean = sum(float(value) for value in organelle_pred_mean) / max(1, len(organelle_pred_mean))
        else:
            organelle_mean = 0.0

        noise_mean = float(pred_mean[-1]) if pred_mean else 0.0
        noise_dominance_penalty = max(0.0, noise_mean - 1.5 * organelle_mean)

        selection_loss = (
            float(val_loss)
            + 0.75 * occupancy_gap
            + 0.75 * diffuse_penalty
            + 0.50 * noise_dominance_penalty
        )

        return {
            "selection_loss": float(selection_loss),
            "occupancy_gap": float(occupancy_gap),
            "diffuse_penalty": float(diffuse_penalty),
            "noise_dominance_penalty": float(noise_dominance_penalty),
        }

    def train_epoch(self, train_loader, epoch, total_epochs):
        self.model.train()
        total_loss_value = 0.0
        num_batches = 0
        hyperparams = self.get_hyperparameters(epoch, total_epochs)
        diagnostics = None

        for x, y_weak in train_loader:
            x = x.to(self.device)
            y_weak = y_weak.to(self.device)

            if diagnostics is None:
                diagnostics = self._init_epoch_diagnostics(y_weak.shape[1])

            self.optimizer.zero_grad()
            x_hat, z = self.model(x)
            loss = total_loss(
                x,
                x_hat,
                z,
                y_weak,
                alpha=hyperparams["alpha"],
                beta=hyperparams["beta"],
                gamma=hyperparams["gamma"],
                beta_seg_weight=hyperparams["beta_seg_weight"],
                delta=hyperparams["delta"],
                eta=hyperparams["eta"],
                iota=hyperparams["iota"],
                theta=hyperparams["theta"],
                kappa=hyperparams["kappa"],
                channel_weights=self.channel_weights,
                positive_region_emphasis=hyperparams["positive_region_emphasis"],
                sparsity_noise_weight=hyperparams["sparsity_noise_weight"],
                structure_threshold=hyperparams["structure_threshold"],
                structure_softness=hyperparams["structure_softness"],
                occupancy_threshold=hyperparams["occupancy_threshold"],
                occupancy_softness=hyperparams["occupancy_softness"],
            )
            loss.backward()
            if self.grad_clip_norm is not None and self.grad_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip_norm)
            self.optimizer.step()

            self._update_epoch_diagnostics(diagnostics, z, y_weak)
            total_loss_value += loss.item()
            num_batches += 1

        avg_loss = total_loss_value / max(1, num_batches)
        self.loss_history.append(avg_loss)
        epoch_diagnostics = self._finalize_epoch_diagnostics(diagnostics, num_batches)
        self.train_diagnostics_history.append(epoch_diagnostics)
        return {
            "loss": avg_loss,
            "diagnostics": epoch_diagnostics,
        }

    def train(self, train_loader, val_loader, num_epochs, checkpoint_dir=None):
        best_val_loss = float("inf")
        best_selection_loss = float("inf")
        best_model_path = None
        best_epoch = 0
        epochs_without_improvement = 0
        early_stopped = False
        selection_loss_history = []
        active_model_slot = str(self.training_config.get("model_slot", MODEL_VARIANT)).lower()
        if active_model_slot not in {"baseline", "draft"}:
            active_model_slot = MODEL_VARIANT

        if checkpoint_dir is not None:
            os.makedirs(checkpoint_dir, exist_ok=True)

        for epoch in range(num_epochs):
            hyperparams = self.get_hyperparameters(epoch, num_epochs)
            self.hyperparameter_history.append(dict(hyperparams))

            train_result = self.train_epoch(train_loader, epoch, num_epochs)

            val_result = self.validate(val_loader, hyperparams=hyperparams)
            train_loss = train_result["loss"]
            val_loss = val_result["loss"]
            selection_metrics = val_result["selection_metrics"]
            selection_loss = selection_metrics["selection_loss"]
            self.val_loss_history.append(val_loss)
            selection_loss_history.append(selection_loss)
            self.val_diagnostics_history.append(val_result["diagnostics"])
            current_lr = float(self.optimizer.param_groups[0]["lr"])
            self.lr_history.append(current_lr)

            print(
                f"Epoch {epoch+1}/{num_epochs}, "
                f"Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}, "
                f"Selection Loss: {selection_loss:.6f}, LR: {current_lr:.2e}"
            )
            print(f"  train latent mean: {self._format_channel_values(train_result['diagnostics']['pred_mean'])}")
            print(f"  train latent nz  : {self._format_channel_values(train_result['diagnostics']['pred_nonzero'])}")
            print(f"  val latent mean  : {self._format_channel_values(val_result['diagnostics']['pred_mean'])}")
            print(f"  val target mean  : {self._format_channel_values(val_result['diagnostics']['target_mean'])}")
            print(
                "  selection terms : "
                f"occupancy_gap={selection_metrics['occupancy_gap']:.4f}, "
                f"diffuse_penalty={selection_metrics['diffuse_penalty']:.4f}, "
                f"noise_penalty={selection_metrics['noise_dominance_penalty']:.4f}"
            )

            if self.scheduler is not None:
                try:
                    self.scheduler.step(val_loss)
                except TypeError:
                    self.scheduler.step()

            if best_selection_loss - selection_loss > self.early_stopping_min_delta:
                best_selection_loss = selection_loss
                best_val_loss = val_loss
                best_epoch = epoch + 1
                epochs_without_improvement = 0
                if checkpoint_dir is not None:
                    best_model_path = os.path.join(checkpoint_dir, f"{active_model_slot}_model.pth")
                    torch.save(self.model.state_dict(), best_model_path)
                    print(
                        f"  Updated {active_model_slot} model "
                        f"(selection loss: {selection_loss:.6f}, val loss: {val_loss:.6f})"
                    )
            else:
                epochs_without_improvement += 1
                if self.early_stopping_patience is not None:
                    print(
                        f"  No selection improvement for {epochs_without_improvement} epoch(s) "
                        f"(patience={self.early_stopping_patience})"
                    )
                    if epochs_without_improvement >= self.early_stopping_patience:
                        early_stopped = True
                        print(f"  Early stopping triggered at epoch {epoch+1}")
                        break

        return {
            "train_loss": self.loss_history,
            "val_loss": self.val_loss_history,
            "selection_loss": selection_loss_history,
            "best_val_loss": best_val_loss,
            "best_selection_loss": best_selection_loss,
            "best_model_path": best_model_path,
            "best_epoch": best_epoch,
            "channel_weights": self.channel_weights,
            "train_diagnostics": self.train_diagnostics_history,
            "val_diagnostics": self.val_diagnostics_history,
            "lr_history": self.lr_history,
            "hyperparameters": self.hyperparameter_history,
            "early_stopped": early_stopped,
            "epochs_ran": len(self.loss_history),
        }

    def validate(self, val_loader, hyperparams=None):
        self.model.eval()
        total_loss_value = 0.0
        num_batches = 0
        diagnostics = None

        with torch.no_grad():
            for x, y_weak in val_loader:
                x = x.to(self.device)
                y_weak = y_weak.to(self.device)

                if diagnostics is None:
                    diagnostics = self._init_epoch_diagnostics(y_weak.shape[1])

                x_hat, z = self.model(x)
                loss = total_loss(
                    x,
                    x_hat,
                    z,
                    y_weak,
                    alpha=1.0 if hyperparams is None else hyperparams["alpha"],
                    beta=1.0 if hyperparams is None else hyperparams["beta"],
                    gamma=0.1 if hyperparams is None else hyperparams["gamma"],
                    beta_seg_weight=1.0 if hyperparams is None else hyperparams["beta_seg_weight"],
                    delta=0.25 if hyperparams is None else hyperparams["delta"],
                    eta=0.02 if hyperparams is None else hyperparams["eta"],
                    iota=0.15 if hyperparams is None else hyperparams["iota"],
                    theta=0.20 if hyperparams is None else hyperparams["theta"],
                    kappa=0.20 if hyperparams is None else hyperparams["kappa"],
                    channel_weights=self.channel_weights,
                    positive_region_emphasis=2.5 if hyperparams is None else hyperparams["positive_region_emphasis"],
                    sparsity_noise_weight=0.0 if hyperparams is None else hyperparams["sparsity_noise_weight"],
                    structure_threshold=0.08 if hyperparams is None else hyperparams["structure_threshold"],
                    structure_softness=0.04 if hyperparams is None else hyperparams["structure_softness"],
                    occupancy_threshold=0.05 if hyperparams is None else hyperparams["occupancy_threshold"],
                    occupancy_softness=0.02 if hyperparams is None else hyperparams["occupancy_softness"],
                )
                self._update_epoch_diagnostics(diagnostics, z, y_weak)

                total_loss_value += loss.item()
                num_batches += 1

        avg_loss = total_loss_value / max(1, num_batches)
        epoch_diagnostics = self._finalize_epoch_diagnostics(diagnostics, num_batches)
        selection_metrics = self._compute_selection_metrics(avg_loss, epoch_diagnostics)
        return {
            "loss": avg_loss,
            "diagnostics": epoch_diagnostics,
            "selection_metrics": selection_metrics,
        }


if __name__ == "__main__":
    model = OrganelleAutoencoder(in_channels=28, latent_channels=7, base_filters=32)
    model = model.to("cuda")
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    trainer = OrganelleAutoencoderTrainer(model, optimizer, device="cuda")

    print("Model initialized.")
    print(f"Parameter count: {sum(p.numel() for p in model.parameters()):,}")
    print("Input channels: 28")
    print("Latent channels: 7")
    print("Base filters: 32")
