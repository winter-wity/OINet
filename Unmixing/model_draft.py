"""
Cell-organelle interaction autoencoder model.

This file restores the previous training behavior for the unmixing model:
- 28-channel input
- 7-channel latent representation
- 28-channel reconstruction
"""

import os
import sys
import time
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


MODEL_VARIANT = "draft"
LEGACY_DRAFT_ARCHITECTURE_VERSION = "morph_multihead_v1"
SPECTRAL_DRAFT_ARCHITECTURE_VERSION = "morph_spectral_v2"
BASELINE_PLUS_DRAFT_ARCHITECTURE_VERSION = "baseline_plus_v1"
BASELINE_GROUPED_DRAFT_ARCHITECTURE_VERSION = "baseline_grouped_v2"
WEAK_SEMANTIC_TV_DRAFT_ARCHITECTURE_VERSION = "weak_semantic_tv_v1"
DRAFT_ARCHITECTURE_VERSION = WEAK_SEMANTIC_TV_DRAFT_ARCHITECTURE_VERSION
SUPPORTED_DRAFT_ARCHITECTURES = (
    LEGACY_DRAFT_ARCHITECTURE_VERSION,
    SPECTRAL_DRAFT_ARCHITECTURE_VERSION,
    BASELINE_PLUS_DRAFT_ARCHITECTURE_VERSION,
    BASELINE_GROUPED_DRAFT_ARCHITECTURE_VERSION,
    DRAFT_ARCHITECTURE_VERSION,
)
SUPPORTED_NORM_TYPES = ("batch", "group")
DEFAULT_GROUP_NORM_GROUPS = 8
DEFAULT_CHANNEL_NAMES = [
    "lysosome",
    "peroxisome",
    "lipid_droplet",
    "endoplasmic_reticulum",
    "golgi_clustered",
    "mitochondria",
    "noise",
]
DEFAULT_SELECTION_CHANNEL_WEIGHTS = {
    "lysosome": 0.95,
    "peroxisome": 0.95,
    "lipid_droplet": 1.00,
    "endoplasmic_reticulum": 1.90,
    "golgi_clustered": 1.55,
    "mitochondria": 2.00,
}
DEFAULT_TERM_CHANNEL_MULTIPLIERS = {
    "semantic": {
        "lysosome": 1.00,
        "peroxisome": 1.00,
        "lipid_droplet": 1.00,
        "endoplasmic_reticulum": 1.15,
        "golgi_clustered": 1.10,
        "mitochondria": 1.20,
        "noise": 0.35,
    },
    "activity": {
        "lysosome": 0.95,
        "peroxisome": 0.95,
        "lipid_droplet": 1.00,
        "endoplasmic_reticulum": 1.10,
        "golgi_clustered": 1.05,
        "mitochondria": 1.15,
        "noise": 0.40,
    },
    "occupancy": {
        "lysosome": 1.35,
        "peroxisome": 1.35,
        "lipid_droplet": 1.05,
        "endoplasmic_reticulum": 0.28,
        "golgi_clustered": 0.50,
        "mitochondria": 0.24,
    },
    "background": {
        "lysosome": 1.45,
        "peroxisome": 1.45,
        "lipid_droplet": 1.10,
        "endoplasmic_reticulum": 0.18,
        "golgi_clustered": 0.42,
        "mitochondria": 0.15,
    },
    "structure": {
        "lysosome": 0.75,
        "peroxisome": 0.75,
        "lipid_droplet": 0.90,
        "endoplasmic_reticulum": 1.65,
        "golgi_clustered": 1.25,
        "mitochondria": 1.60,
    },
    "contrast": {
        "lysosome": 0.75,
        "peroxisome": 0.75,
        "lipid_droplet": 0.90,
        "endoplasmic_reticulum": 1.45,
        "golgi_clustered": 1.35,
        "mitochondria": 1.55,
    },
    "binary": {
        "lysosome": 1.45,
        "peroxisome": 1.45,
        "lipid_droplet": 1.15,
        "endoplasmic_reticulum": 0.50,
        "golgi_clustered": 0.80,
        "mitochondria": 0.55,
    },
}
DEFAULT_SPARSE_CHANNEL_WEIGHTS = {
    "lysosome": 1.45,
    "peroxisome": 1.45,
    "lipid_droplet": 0.90,
    "endoplasmic_reticulum": 0.05,
    "golgi_clustered": 0.25,
    "mitochondria": 0.02,
    "noise": 0.0,
}
DEFAULT_CHANNEL_PARAMETER_RULES = {
    "semantic_floor": {
        "lysosome": 0.025,
        "peroxisome": 0.025,
        "lipid_droplet": 0.020,
        "endoplasmic_reticulum": 0.010,
        "golgi_clustered": 0.014,
        "mitochondria": 0.010,
        "noise": 0.0,
    },
    "occupancy_threshold": {
        "lysosome": 0.065,
        "peroxisome": 0.065,
        "lipid_droplet": 0.055,
        "endoplasmic_reticulum": 0.035,
        "golgi_clustered": 0.040,
        "mitochondria": 0.040,
    },
    "background_threshold": {
        "lysosome": 0.030,
        "peroxisome": 0.030,
        "lipid_droplet": 0.025,
        "endoplasmic_reticulum": 0.012,
        "golgi_clustered": 0.016,
        "mitochondria": 0.012,
    },
    "background_margin": {
        "lysosome": 0.045,
        "peroxisome": 0.045,
        "lipid_droplet": 0.035,
        "endoplasmic_reticulum": 0.018,
        "golgi_clustered": 0.022,
        "mitochondria": 0.018,
    },
    "structure_threshold": {
        "lysosome": 0.060,
        "peroxisome": 0.060,
        "lipid_droplet": 0.055,
        "endoplasmic_reticulum": 0.045,
        "golgi_clustered": 0.050,
        "mitochondria": 0.048,
    },
}
DISCRETE_CHANNEL_INDICES = (0, 1, 2)
RETICULAR_CHANNEL_INDICES = (3, 5)
CLUSTERED_CHANNEL_INDICES = (4,)
SEMANTIC_CHANNEL_INDICES = (0, 1, 2, 3, 4, 5)
NOISE_CHANNEL_INDEX = 6
DEFAULT_EXCLUSION_PAIRS = (
    (0, 1),
    (0, 2),
    (1, 2),
    (0, 3),
    (0, 4),
    (0, 5),
    (1, 3),
    (1, 4),
    (1, 5),
    (2, 3),
    (2, 4),
    (2, 5),
)
DEFAULT_TV_CHANNEL_WEIGHTS = {
    "lysosome": 0.35,
    "peroxisome": 0.35,
    "lipid_droplet": 0.45,
    "endoplasmic_reticulum": 1.20,
    "golgi_clustered": 0.90,
    "mitochondria": 1.10,
}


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


class ResidualConvBlock(nn.Module):
    """Residual convolution block that preserves high-resolution morphology cues."""

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size=3,
        padding=1,
        dilation=1,
        norm_type: str = "group",
        group_norm_groups: int = DEFAULT_GROUP_NORM_GROUPS,
    ):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size,
            padding=padding,
            dilation=dilation,
        )
        self.norm1 = build_normalization_layer(
            out_channels,
            norm_type=norm_type,
            group_norm_groups=group_norm_groups,
        )
        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size,
            padding=padding,
            dilation=dilation,
        )
        self.norm2 = build_normalization_layer(
            out_channels,
            norm_type=norm_type,
            group_norm_groups=group_norm_groups,
        )
        self.activation = nn.ReLU(inplace=True)
        self.skip = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, kernel_size=1)
        )

    def forward(self, x):
        residual = self.skip(x)
        x = self.activation(self.norm1(self.conv1(x)))
        x = self.norm2(self.conv2(x))
        x = self.activation(x + residual)
        return x


class DilatedContextBlock(nn.Module):
    """Aggregate long-range context for reticular structures such as ER."""

    def __init__(
        self,
        channels,
        dilations=(1, 2, 4, 8),
        norm_type: str = "group",
        group_norm_groups: int = DEFAULT_GROUP_NORM_GROUPS,
    ):
        super().__init__()
        self.branches = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(
                        channels,
                        channels,
                        kernel_size=3,
                        padding=dilation,
                        dilation=dilation,
                    ),
                    build_normalization_layer(
                        channels,
                        norm_type=norm_type,
                        group_norm_groups=group_norm_groups,
                    ),
                    nn.ReLU(inplace=True),
                )
                for dilation in dilations
            ]
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(channels * len(dilations), channels, kernel_size=1),
            build_normalization_layer(
                channels,
                norm_type=norm_type,
                group_norm_groups=group_norm_groups,
            ),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        features = [branch(x) for branch in self.branches]
        return self.fuse(torch.cat(features, dim=1))


class PyramidContextBlock(nn.Module):
    """Fuse multi-scale pooled context for clustered organelle regions."""

    def __init__(
        self,
        channels,
        pool_scales=(1, 2, 4),
        norm_type: str = "group",
        group_norm_groups: int = DEFAULT_GROUP_NORM_GROUPS,
    ):
        super().__init__()
        self.pool_scales = pool_scales
        reduced_channels = max(8, channels // 2)
        self.branches = nn.ModuleList(
            [
                nn.Sequential(
                    nn.AdaptiveAvgPool2d(scale),
                    nn.Conv2d(channels, reduced_channels, kernel_size=1),
                    build_normalization_layer(
                        reduced_channels,
                        norm_type=norm_type,
                        group_norm_groups=group_norm_groups,
                    ),
                    nn.ReLU(inplace=True),
                )
                for scale in pool_scales
            ]
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(channels + reduced_channels * len(pool_scales), channels, kernel_size=1),
            build_normalization_layer(
                channels,
                norm_type=norm_type,
                group_norm_groups=group_norm_groups,
            ),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        spatial_size = x.shape[-2:]
        pooled = [
            F.interpolate(branch(x), size=spatial_size, mode="bilinear", align_corners=False)
            for branch in self.branches
        ]
        return self.fuse(torch.cat([x] + pooled, dim=1))


class LegacyMorphMultiHeadEncoder(nn.Module):
    """Legacy draft encoder retained for backward-compatible checkpoint loading."""

    def __init__(
        self,
        in_channels=32,
        latent_channels=7,
        base_filters=64,
        norm_type: str = "group",
        group_norm_groups: int = DEFAULT_GROUP_NORM_GROUPS,
    ):
        super().__init__()
        if latent_channels != 7:
            raise ValueError("Legacy draft encoder expects 7 latent channels.")

        self.shared_stem = nn.Sequential(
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
                base_filters,
                kernel_size=3,
                padding=1,
                norm_type=norm_type,
                group_norm_groups=group_norm_groups,
            ),
        )

        self.shared_context = nn.Sequential(
            ConvBlock(
                base_filters,
                base_filters * 2,
                kernel_size=3,
                padding=1,
                norm_type=norm_type,
                group_norm_groups=group_norm_groups,
            ),
            ResidualConvBlock(
                base_filters * 2,
                base_filters * 2,
                norm_type=norm_type,
                group_norm_groups=group_norm_groups,
            ),
        )

        self.discrete_context_projection = nn.Conv2d(base_filters * 2, base_filters, kernel_size=1)
        self.discrete_head = nn.Sequential(
            ConvBlock(
                base_filters * 2,
                base_filters,
                kernel_size=3,
                padding=1,
                norm_type=norm_type,
                group_norm_groups=group_norm_groups,
            ),
            ResidualConvBlock(
                base_filters,
                base_filters,
                norm_type=norm_type,
                group_norm_groups=group_norm_groups,
            ),
            nn.Conv2d(base_filters, 3, kernel_size=1),
            nn.Softplus(),
        )

        self.reticular_head = nn.Sequential(
            DilatedContextBlock(
                base_filters * 2,
                dilations=(1, 2, 4, 8),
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
            nn.Conv2d(base_filters, 1, kernel_size=1),
            nn.Softplus(),
        )

        self.clustered_head = nn.Sequential(
            PyramidContextBlock(
                base_filters * 2,
                pool_scales=(1, 2, 4),
                norm_type=norm_type,
                group_norm_groups=group_norm_groups,
            ),
            ResidualConvBlock(
                base_filters * 2,
                base_filters * 2,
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
            nn.Conv2d(base_filters, 2, kernel_size=1),
            nn.Softplus(),
        )

        self.noise_head = nn.Sequential(
            ConvBlock(
                base_filters * 2,
                base_filters,
                kernel_size=3,
                padding=1,
                norm_type=norm_type,
                group_norm_groups=group_norm_groups,
            ),
            nn.Conv2d(base_filters, 1, kernel_size=1),
            nn.Softplus(),
        )

    def forward(self, x):
        shallow_features = self.shared_stem(x)
        context_features = self.shared_context(shallow_features)

        discrete_context = self.discrete_context_projection(context_features)
        discrete_features = torch.cat([shallow_features, discrete_context], dim=1)

        discrete_latent = self.discrete_head(discrete_features)
        reticular_latent = self.reticular_head(context_features)
        clustered_latent = self.clustered_head(context_features)
        noise_latent = self.noise_head(context_features)

        return torch.cat(
            [discrete_latent, reticular_latent, clustered_latent, noise_latent],
            dim=1,
        )


class LegacySpatialDecoder(nn.Module):
    """Legacy spatial decoder retained for backward-compatible checkpoint loading."""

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


class BaselinePlusEncoder(nn.Module):
    """A restrained encoder that keeps baseline stability while separating semantic and noise heads."""

    def __init__(
        self,
        in_channels=32,
        latent_channels=7,
        base_filters=64,
        norm_type: str = "group",
        group_norm_groups: int = DEFAULT_GROUP_NORM_GROUPS,
    ):
        super().__init__()
        if latent_channels != 7:
            raise ValueError("Baseline-plus encoder expects 7 latent channels.")

        self.feature_extractor = nn.Sequential(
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
        )
        self.semantic_head = nn.Conv2d(base_filters * 2, len(SEMANTIC_CHANNEL_INDICES), kernel_size=1)
        self.noise_head = nn.Sequential(
            nn.Conv2d(base_filters * 2, 1, kernel_size=1),
            nn.Softplus(),
        )

    def forward(self, x):
        features = self.feature_extractor(x)
        semantic = torch.sigmoid(self.semantic_head(features))
        noise = self.noise_head(features)
        return torch.cat([semantic, noise], dim=1)


class BaselinePlusDecoder(nn.Module):
    """Baseline-style spatial decoder that reconstructs from sharpened semantic latent maps."""

    def __init__(
        self,
        latent_channels=7,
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


class BaselineGroupedEncoder(nn.Module):
    """Exact baseline-style encoder kept for conservative grouped-loss draft training."""

    def __init__(
        self,
        in_channels=32,
        latent_channels=7,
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


class BaselineGroupedDecoder(nn.Module):
    """Exact baseline-style decoder used by the conservative grouped-loss draft."""

    def __init__(
        self,
        latent_channels=7,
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


class WeakSemanticTVEncoder(nn.Module):
    """Weakly supervised spatial encoder with explicit semantic and residual projections."""

    def __init__(
        self,
        in_channels=32,
        latent_channels=7,
        base_filters=64,
        norm_type: str = "group",
        group_norm_groups: int = DEFAULT_GROUP_NORM_GROUPS,
    ):
        super().__init__()
        if latent_channels != 7:
            raise ValueError("WeakSemanticTVEncoder expects 7 latent channels.")

        self.backbone = nn.Sequential(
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
        )
        self.semantic_projection = nn.Conv2d(
            base_filters * 2,
            len(SEMANTIC_CHANNEL_INDICES),
            kernel_size=1,
        )
        self.noise_projection = nn.Conv2d(base_filters * 2, 1, kernel_size=1)

    def forward(self, x):
        features = self.backbone(x)
        semantic = F.relu(self.semantic_projection(features))
        noise = F.relu(self.noise_projection(features))
        return torch.cat([semantic, noise], dim=1)


class WeakSemanticTVDecoder(nn.Module):
    """Baseline-style spatial decoder for weakly supervised semantic latent maps."""

    def __init__(
        self,
        latent_channels=7,
        out_channels=32,
        base_filters=64,
        norm_type: str = "group",
        group_norm_groups: int = DEFAULT_GROUP_NORM_GROUPS,
    ):
        super().__init__()
        self.reconstruction_blocks = nn.Sequential(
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
        return self.reconstruction_blocks(z)


class MorphologyAwareSpectralEncoder(nn.Module):
    """Encode organelle morphology into bounded semantic channels plus a residual noise branch."""

    def __init__(
        self,
        in_channels=32,
        latent_channels=7,
        base_filters=64,
        norm_type: str = "group",
        group_norm_groups: int = DEFAULT_GROUP_NORM_GROUPS,
    ):
        super().__init__()
        if latent_channels != 7:
            raise ValueError("Morphology-aware spectral encoder expects 7 latent channels.")

        self.shared_stem = nn.Sequential(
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
                base_filters,
                kernel_size=3,
                padding=1,
                norm_type=norm_type,
                group_norm_groups=group_norm_groups,
            ),
        )
        self.shared_context = nn.Sequential(
            ConvBlock(
                base_filters,
                base_filters * 2,
                kernel_size=3,
                padding=1,
                norm_type=norm_type,
                group_norm_groups=group_norm_groups,
            ),
            ResidualConvBlock(
                base_filters * 2,
                base_filters * 2,
                norm_type=norm_type,
                group_norm_groups=group_norm_groups,
            ),
        )

        self.discrete_context_projection = nn.Conv2d(base_filters * 2, base_filters, kernel_size=1)
        self.discrete_head = nn.Sequential(
            ConvBlock(
                base_filters * 2,
                base_filters,
                kernel_size=3,
                padding=1,
                norm_type=norm_type,
                group_norm_groups=group_norm_groups,
            ),
            ResidualConvBlock(
                base_filters,
                base_filters,
                norm_type=norm_type,
                group_norm_groups=group_norm_groups,
            ),
            nn.Conv2d(base_filters, len(DISCRETE_CHANNEL_INDICES), kernel_size=1),
            nn.Sigmoid(),
        )

        self.reticular_head = nn.Sequential(
            DilatedContextBlock(
                base_filters * 2,
                dilations=(1, 2, 4, 8),
                norm_type=norm_type,
                group_norm_groups=group_norm_groups,
            ),
            ResidualConvBlock(
                base_filters * 2,
                base_filters * 2,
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
            nn.Conv2d(base_filters, len(RETICULAR_CHANNEL_INDICES), kernel_size=1),
            nn.Sigmoid(),
        )

        self.clustered_head = nn.Sequential(
            PyramidContextBlock(
                base_filters * 2,
                pool_scales=(1, 2, 4),
                norm_type=norm_type,
                group_norm_groups=group_norm_groups,
            ),
            ResidualConvBlock(
                base_filters * 2,
                base_filters * 2,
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
            nn.Conv2d(base_filters, len(CLUSTERED_CHANNEL_INDICES), kernel_size=1),
            nn.Sigmoid(),
        )

        self.noise_head = nn.Sequential(
            ConvBlock(
                base_filters * 2,
                base_filters,
                kernel_size=3,
                padding=1,
                norm_type=norm_type,
                group_norm_groups=group_norm_groups,
            ),
            nn.Conv2d(base_filters, 1, kernel_size=1),
            nn.Softplus(),
        )

    def forward(self, x):
        shallow_features = self.shared_stem(x)
        context_features = self.shared_context(shallow_features)

        discrete_context = self.discrete_context_projection(context_features)
        discrete_features = torch.cat([shallow_features, discrete_context], dim=1)

        discrete_latent = self.discrete_head(discrete_features)
        reticular_latent = self.reticular_head(context_features)
        clustered_latent = self.clustered_head(context_features)
        noise_latent = self.noise_head(context_features)

        er_latent = reticular_latent[:, 0:1]
        mito_latent = reticular_latent[:, 1:2]
        return torch.cat(
            [discrete_latent, er_latent, clustered_latent, mito_latent, noise_latent],
            dim=1,
        )


class SpectralMixerDecoder(nn.Module):
    """Reconstruct channels with a non-negative spectral mixer plus a weak residual corrector."""

    def __init__(
        self,
        latent_channels=7,
        out_channels=32,
        base_filters=64,
        residual_weight: float = 0.08,
        noise_weight: float = 0.10,
        norm_type: str = "group",
        group_norm_groups: int = DEFAULT_GROUP_NORM_GROUPS,
    ):
        del base_filters, norm_type, group_norm_groups
        super().__init__()
        semantic_channels = latent_channels - 1
        if semantic_channels <= 0:
            raise ValueError("Spectral mixer decoder expects at least one semantic latent channel.")

        self.semantic_channels = semantic_channels
        self.mix_weight = nn.Parameter(torch.randn(out_channels, semantic_channels, 1, 1) * 0.02)
        self.mix_bias = nn.Parameter(torch.zeros(out_channels))
        self.noise_mix_weight = nn.Parameter(torch.randn(out_channels, 1, 1, 1) * 0.01)
        self.semantic_residual = nn.Sequential(
            nn.Conv2d(semantic_channels, semantic_channels, kernel_size=3, padding=1, groups=semantic_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(semantic_channels, out_channels, kernel_size=1),
        )
        self.residual_weight = float(residual_weight)
        self.noise_weight = float(noise_weight)

    def forward(self, z):
        z_semantic = torch.clamp(z[:, : self.semantic_channels], 0.0, 1.0)
        z_noise = F.softplus(z[:, self.semantic_channels : self.semantic_channels + 1])

        mixing_matrix = F.softplus(self.mix_weight)
        noise_matrix = F.softplus(self.noise_mix_weight)

        x_linear = F.conv2d(z_semantic, mixing_matrix, bias=self.mix_bias)
        x_residual = self.semantic_residual(z_semantic)
        x_noise = F.conv2d(z_noise, noise_matrix)
        return torch.sigmoid(x_linear + self.residual_weight * x_residual + self.noise_weight * x_noise)


class OrganelleAutoencoder(nn.Module):
    """
    Organelle autoencoder.

    Architecture:
    - encoder: 28 channels -> 6 semantic latent channels + 1 residual/noise channel
    - decoder: spectral mixer reconstruction back to 28 channels
    """

    def __init__(
        self,
        in_channels=28,
        latent_channels=7,
        base_filters=32,
        norm_type: str = "group",
        group_norm_groups: int = DEFAULT_GROUP_NORM_GROUPS,
        draft_architecture: str = DRAFT_ARCHITECTURE_VERSION,
        binary_temperature: float = 0.08,
        binary_threshold: float = 0.05,
    ):
        super().__init__()
        if norm_type not in SUPPORTED_NORM_TYPES:
            raise ValueError(
                f"Unsupported norm_type {norm_type!r}. Supported values: {SUPPORTED_NORM_TYPES}"
            )
        if draft_architecture not in SUPPORTED_DRAFT_ARCHITECTURES:
            raise ValueError(
                f"Unsupported draft_architecture {draft_architecture!r}. "
                f"Supported values: {SUPPORTED_DRAFT_ARCHITECTURES!r}."
            )

        self.in_channels = in_channels
        self.latent_channels = latent_channels
        self.base_filters = base_filters
        self.norm_type = norm_type
        self.group_norm_groups = int(group_norm_groups)
        self.draft_architecture = draft_architecture
        self.binary_temperature = float(binary_temperature)
        self.binary_threshold = float(binary_threshold)

        if draft_architecture == LEGACY_DRAFT_ARCHITECTURE_VERSION:
            self.encoder = LegacyMorphMultiHeadEncoder(
                in_channels,
                latent_channels,
                base_filters,
                norm_type=norm_type,
                group_norm_groups=group_norm_groups,
            )
            self.decoder = LegacySpatialDecoder(
                latent_channels,
                in_channels,
                base_filters,
                norm_type=norm_type,
                group_norm_groups=group_norm_groups,
            )
        elif draft_architecture == SPECTRAL_DRAFT_ARCHITECTURE_VERSION:
            self.encoder = MorphologyAwareSpectralEncoder(
                in_channels,
                latent_channels,
                base_filters,
                norm_type=norm_type,
                group_norm_groups=group_norm_groups,
            )
            self.decoder = SpectralMixerDecoder(
                latent_channels,
                in_channels,
                base_filters,
                norm_type=norm_type,
                group_norm_groups=group_norm_groups,
            )
        elif draft_architecture == BASELINE_PLUS_DRAFT_ARCHITECTURE_VERSION:
            self.encoder = BaselinePlusEncoder(
                in_channels,
                latent_channels,
                base_filters,
                norm_type=norm_type,
                group_norm_groups=group_norm_groups,
            )
            self.decoder = BaselinePlusDecoder(
                latent_channels,
                in_channels,
                base_filters,
                norm_type=norm_type,
                group_norm_groups=group_norm_groups,
            )
        elif draft_architecture == BASELINE_GROUPED_DRAFT_ARCHITECTURE_VERSION:
            self.encoder = BaselineGroupedEncoder(
                in_channels,
                latent_channels,
                base_filters,
                norm_type=norm_type,
                group_norm_groups=group_norm_groups,
            )
            self.decoder = BaselineGroupedDecoder(
                latent_channels,
                in_channels,
                base_filters,
                norm_type=norm_type,
                group_norm_groups=group_norm_groups,
            )
        else:
            self.encoder = WeakSemanticTVEncoder(
                in_channels,
                latent_channels,
                base_filters,
                norm_type=norm_type,
                group_norm_groups=group_norm_groups,
            )
            self.decoder = WeakSemanticTVDecoder(
                latent_channels,
                in_channels,
                base_filters,
                norm_type=norm_type,
                group_norm_groups=group_norm_groups,
            )

    def set_decoder_binarization(
        self,
        binary_temperature: Optional[float] = None,
        binary_threshold: Optional[float] = None,
    ) -> None:
        if binary_temperature is not None:
            self.binary_temperature = float(binary_temperature)
        if binary_threshold is not None:
            self.binary_threshold = float(binary_threshold)

    def _prepare_decoder_latent(self, z: torch.Tensor) -> torch.Tensor:
        if self.draft_architecture != BASELINE_PLUS_DRAFT_ARCHITECTURE_VERSION:
            return z

        semantic = torch.clamp(z[:, : len(SEMANTIC_CHANNEL_INDICES)], 0.0, 1.0)
        noise = z[:, len(SEMANTIC_CHANNEL_INDICES) : len(SEMANTIC_CHANNEL_INDICES) + 1]
        temperature = max(self.binary_temperature, 1e-4)
        threshold = self.binary_threshold
        semantic_binary = torch.sigmoid((semantic - threshold) / temperature)
        noise_decoder = torch.sigmoid(noise)
        return torch.cat([semantic_binary, noise_decoder], dim=1)

    def forward(self, x):
        z = self.encoder(x)
        x_hat = self.decoder(self._prepare_decoder_latent(z))
        return x_hat, z

    def get_config(self) -> Dict[str, Any]:
        """Return the model architecture config for checkpointing."""
        return {
            "in_channels": self.in_channels,
            "latent_channels": self.latent_channels,
            "base_filters": self.base_filters,
            "norm_type": self.norm_type,
            "group_norm_groups": self.group_norm_groups,
            "draft_architecture": self.draft_architecture,
            "binary_temperature": self.binary_temperature,
            "binary_threshold": self.binary_threshold,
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
    if any(key.startswith("encoder.semantic_projection") for key in state_dict):
        first_conv_weight = state_dict.get("encoder.backbone.0.block.0.weight")
        has_batch_stats = any(
            key.endswith("running_mean") or key.endswith("running_var")
            for key in state_dict
        )
        return {
            "in_channels": int(first_conv_weight.shape[1]) if first_conv_weight is not None else 28,
            "latent_channels": 7,
            "base_filters": int(first_conv_weight.shape[0]) if first_conv_weight is not None else 32,
            "norm_type": "batch" if has_batch_stats else "group",
            "group_norm_groups": int(default_group_norm_groups),
            "draft_architecture": DRAFT_ARCHITECTURE_VERSION,
            "binary_temperature": 0.08,
            "binary_threshold": 0.05,
        }

    if any(key.startswith("encoder.feature_extractor") for key in state_dict):
        first_conv_weight = state_dict.get("encoder.feature_extractor.0.block.0.weight")
        has_batch_stats = any(
            key.endswith("running_mean") or key.endswith("running_var")
            for key in state_dict
        )
        return {
            "in_channels": int(first_conv_weight.shape[1]) if first_conv_weight is not None else 28,
            "latent_channels": 7,
            "base_filters": int(first_conv_weight.shape[0]) if first_conv_weight is not None else 32,
            "norm_type": "batch" if has_batch_stats else "group",
            "group_norm_groups": int(default_group_norm_groups),
            "draft_architecture": BASELINE_PLUS_DRAFT_ARCHITECTURE_VERSION,
            "binary_temperature": 0.08,
            "binary_threshold": 0.05,
        }

    if any(key.startswith("decoder.mix_weight") for key in state_dict):
        first_conv_weight = state_dict.get("encoder.shared_stem.0.block.0.weight")
        has_batch_stats = any(
            key.endswith("running_mean") or key.endswith("running_var")
            for key in state_dict
        )
        return {
            "in_channels": int(first_conv_weight.shape[1]) if first_conv_weight is not None else 28,
            "latent_channels": 7,
            "base_filters": int(first_conv_weight.shape[0]) if first_conv_weight is not None else 32,
            "norm_type": "batch" if has_batch_stats else "group",
            "group_norm_groups": int(default_group_norm_groups),
            "draft_architecture": SPECTRAL_DRAFT_ARCHITECTURE_VERSION,
            "binary_temperature": 0.08,
            "binary_threshold": 0.05,
        }

    if any(key.startswith("encoder.shared_stem") for key in state_dict):
        first_conv_weight = state_dict.get("encoder.shared_stem.0.block.0.weight")
        has_batch_stats = any(
            key.endswith("running_mean") or key.endswith("running_var")
            for key in state_dict
        )
        return {
            "in_channels": int(first_conv_weight.shape[1]) if first_conv_weight is not None else 28,
            "latent_channels": 7,
            "base_filters": int(first_conv_weight.shape[0]) if first_conv_weight is not None else 32,
            "norm_type": "batch" if has_batch_stats else "group",
            "group_norm_groups": int(default_group_norm_groups),
            "draft_architecture": LEGACY_DRAFT_ARCHITECTURE_VERSION,
            "binary_temperature": 0.08,
            "binary_threshold": 0.05,
        }

    first_conv_weight = state_dict.get("encoder.conv_blocks.0.block.0.weight")
    latent_projection_weight = state_dict.get("encoder.conv_blocks.4.weight")

    if first_conv_weight is None or latent_projection_weight is None:
        return {
            "in_channels": 28,
            "latent_channels": 7,
            "base_filters": 32,
            "norm_type": "batch",
            "group_norm_groups": default_group_norm_groups,
            "draft_architecture": DRAFT_ARCHITECTURE_VERSION,
            "binary_temperature": 0.08,
            "binary_threshold": 0.05,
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
        "draft_architecture": BASELINE_GROUPED_DRAFT_ARCHITECTURE_VERSION,
        "binary_temperature": 0.08,
        "binary_threshold": 0.05,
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
        if torch.is_tensor(channel_weights):
            weights = channel_weights.detach().to(device=device, dtype=dtype).flatten()
        else:
            try:
                normalized_weights = []
                for value in channel_weights:
                    if torch.is_tensor(value):
                        if value.numel() != 1:
                            raise ValueError(
                                "channel_weights contains a tensor with more than one element"
                            )
                        normalized_weights.append(float(value.detach().cpu().item()))
                    elif hasattr(value, "item"):
                        normalized_weights.append(float(value.item()))
                    else:
                        normalized_weights.append(float(value))
            except TypeError:
                scalar_value = channel_weights
                if torch.is_tensor(scalar_value):
                    if scalar_value.numel() != 1:
                        raise ValueError(
                            "channel_weights tensor scalar path received more than one element"
                        )
                    normalized_weights = [float(scalar_value.detach().cpu().item())]
                elif hasattr(scalar_value, "item"):
                    normalized_weights = [float(scalar_value.item())]
                else:
                    normalized_weights = [float(scalar_value)]

            weights = torch.tensor(normalized_weights, device=device, dtype=dtype)
        if weights.numel() != num_channels:
            raise ValueError(
                f"channel_weights length {weights.numel()} does not match num_channels {num_channels}. "
                f"Received type={type(channel_weights).__name__}, value={channel_weights!r}"
            )

    weights = torch.clamp(weights, min=1e-6)
    return weights / weights.mean()


def _prepare_term_channel_weights(
    channel_weights,
    num_channels,
    device,
    dtype,
    term_name: Optional[str] = None,
):
    weights = _prepare_channel_weights(channel_weights, num_channels, device, dtype)
    if not term_name:
        return weights

    term_rules = DEFAULT_TERM_CHANNEL_MULTIPLIERS.get(term_name, {})
    multipliers = torch.ones(num_channels, device=device, dtype=dtype)
    for idx, channel_name in enumerate(DEFAULT_CHANNEL_NAMES[:num_channels]):
        multipliers[idx] = float(term_rules.get(channel_name, 1.0))

    weights = weights * multipliers
    return weights / weights.mean().clamp_min(1e-6)


def _select_channel_weights(channel_weights, indices):
    if channel_weights is None:
        return None
    return [channel_weights[idx] for idx in indices]


def _prepare_channel_parameter_tensor(
    base_value,
    num_channels,
    device,
    dtype,
    parameter_name: Optional[str] = None,
):
    values = torch.full((num_channels,), float(base_value), device=device, dtype=dtype)
    if not parameter_name:
        return values.view(1, num_channels, 1, 1)

    parameter_rules = DEFAULT_CHANNEL_PARAMETER_RULES.get(parameter_name, {})
    for idx, channel_name in enumerate(DEFAULT_CHANNEL_NAMES[:num_channels]):
        if channel_name in parameter_rules:
            values[idx] = float(parameter_rules[channel_name])

    return values.view(1, num_channels, 1, 1)


def _prepare_weak_semantic_target(
    y_weak: torch.Tensor,
    semantic_floor: float = 0.02,
    semantic_confidence_softness: float = 0.02,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Clean weak supervision into a softer, more trustworthy target."""
    y_clamped = torch.clamp(y_weak, 0.0, 1.0)
    floors = _prepare_channel_parameter_tensor(
        semantic_floor,
        y_clamped.shape[1],
        y_clamped.device,
        y_clamped.dtype,
        parameter_name="semantic_floor",
    )
    cleaned_target = torch.clamp(y_clamped - floors, min=0.0)
    cleaned_target = cleaned_target / (1.0 - floors).clamp_min(1e-6)
    confidence = torch.sigmoid(
        (y_clamped - floors) / max(float(semantic_confidence_softness), 1e-6)
    )
    return cleaned_target, confidence, floors


def semantic_anchoring_loss(
    z,
    y_weak,
    weight=1.0,
    channel_weights=None,
    positive_region_emphasis=2.0,
    semantic_floor=0.02,
    semantic_confidence_softness=0.02,
    low_confidence_weight=0.12,
    clean_weak_targets=True,
):
    """Align latent channels to the weak supervision channels."""
    z_clamped = torch.clamp(z, 0.0, 1.0)
    target = torch.clamp(y_weak, 0.0, 1.0)
    confidence = torch.ones_like(target)

    if clean_weak_targets:
        target, confidence, _ = _prepare_weak_semantic_target(
            y_weak,
            semantic_floor=semantic_floor,
            semantic_confidence_softness=semantic_confidence_softness,
        )

    low_confidence_weight = float(min(max(low_confidence_weight, 0.0), 1.0))
    confidence = low_confidence_weight + (1.0 - low_confidence_weight) * confidence
    diff = (z_clamped - target) ** 2

    if positive_region_emphasis > 0:
        diff = diff * (1.0 + positive_region_emphasis * target)

    diff = diff * confidence

    per_channel_loss = diff.mean(dim=(0, 2, 3))
    weights = _prepare_term_channel_weights(
        channel_weights, per_channel_loss.numel(), per_channel_loss.device, per_channel_loss.dtype
        , term_name="semantic"
    )
    return weight * torch.sum(per_channel_loss * weights)


def latent_activity_alignment_loss(z, y_weak, channel_weights=None, mean_weight=1.0, energy_weight=0.5):
    """Align per-channel activation statistics between prediction and target."""
    z_mean = z.mean(dim=(0, 2, 3))
    y_mean = y_weak.mean(dim=(0, 2, 3))

    z_energy = torch.sqrt(torch.mean(z ** 2, dim=(0, 2, 3)) + 1e-8)
    y_energy = torch.sqrt(torch.mean(y_weak ** 2, dim=(0, 2, 3)) + 1e-8)

    weights = _prepare_term_channel_weights(
        channel_weights,
        z_mean.numel(),
        z_mean.device,
        z_mean.dtype,
        term_name="activity",
    )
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

    occupancy_thresholds = _prepare_channel_parameter_tensor(
        occupancy_threshold,
        z_clamped.shape[1],
        z_clamped.device,
        z_clamped.dtype,
        parameter_name="occupancy_threshold",
    )

    pred_occupancy = torch.sigmoid((z_clamped - occupancy_thresholds) / softness)
    target_occupancy = torch.sigmoid((y_clamped - occupancy_thresholds) / softness)

    pred_ratio = pred_occupancy.mean(dim=(0, 2, 3))
    target_ratio = target_occupancy.mean(dim=(0, 2, 3))

    weights = _prepare_term_channel_weights(
        channel_weights,
        pred_ratio.numel(),
        pred_ratio.device,
        pred_ratio.dtype,
        term_name="occupancy",
    )
    return torch.sum(((pred_ratio - target_ratio) ** 2) * weights)


def latent_sparsity_loss(
    z,
    sparse_channels=None,
    noise_channel_index=-1,
    noise_weight=0.0,
    sparse_channel_weights=None,
):
    """Encourage only punctate channels to stay sparse while leaving reticular structures freer."""
    num_channels = z.shape[1]
    resolved_noise_index = noise_channel_index % max(1, num_channels)

    if sparse_channels is None:
        sparse_channels = list(range(num_channels))
        if num_channels > 0:
            sparse_channels = [idx for idx in sparse_channels if idx != resolved_noise_index]

    if not sparse_channels:
        return z.new_tensor(0.0)

    weight_rules = dict(DEFAULT_SPARSE_CHANNEL_WEIGHTS)
    if sparse_channel_weights:
        weight_rules.update(sparse_channel_weights)

    sparse_weights = []
    for channel_index in sparse_channels:
        channel_name = (
            DEFAULT_CHANNEL_NAMES[channel_index]
            if channel_index < len(DEFAULT_CHANNEL_NAMES)
            else f"channel_{channel_index}"
        )
        sparse_weights.append(float(weight_rules.get(channel_name, 1.0)))

    sparse_weights = torch.tensor(sparse_weights, device=z.device, dtype=z.dtype)
    if num_channels > 0 and resolved_noise_index in sparse_channels:
        sparse_weights[sparse_channels.index(resolved_noise_index)] = float(noise_weight)

    sparse_term = torch.clamp(z[:, sparse_channels], 0.0, 1.0).mean(dim=(0, 2, 3))
    sparse_weights = sparse_weights / sparse_weights.sum().clamp_min(1e-6)
    return torch.sum(sparse_term * sparse_weights)


def total_variation_loss(
    z,
    channel_indices=SEMANTIC_CHANNEL_INDICES,
    channel_weights=None,
):
    """Encourage weakly supervised semantic channels to stay spatially coherent."""
    valid_indices = [idx for idx in channel_indices if idx < z.shape[1]]
    if not valid_indices:
        return z.new_tensor(0.0)

    semantic = torch.clamp(z[:, valid_indices], 0.0, 1.0)
    vertical = torch.abs(semantic[:, :, 1:, :] - semantic[:, :, :-1, :]).mean(dim=(0, 2, 3))
    horizontal = torch.abs(semantic[:, :, :, 1:] - semantic[:, :, :, :-1]).mean(dim=(0, 2, 3))
    per_channel_tv = vertical + horizontal

    base_weights = []
    for idx in valid_indices:
        channel_name = (
            DEFAULT_CHANNEL_NAMES[idx]
            if idx < len(DEFAULT_CHANNEL_NAMES)
            else f"channel_{idx}"
        )
        base_weights.append(float(DEFAULT_TV_CHANNEL_WEIGHTS.get(channel_name, 1.0)))

    weights = torch.tensor(base_weights, device=z.device, dtype=z.dtype)
    if channel_weights is not None:
        selected_channel_weights = _select_channel_weights(channel_weights, valid_indices)
        selected_channel_weights = _prepare_channel_weights(
            selected_channel_weights,
            len(valid_indices),
            z.device,
            z.dtype,
        )
        weights = weights * selected_channel_weights

    weights = weights / weights.mean().clamp_min(1e-6)
    return torch.sum(per_channel_tv * weights)


def differentiable_binarization_penalty(
    z,
    channel_weights=None,
    semantic_indices=SEMANTIC_CHANNEL_INDICES,
    ambiguous_low=0.2,
    ambiguous_high=0.8,
    ambiguous_softness=0.05,
):
    """Penalize semantic activations that stay in the ambiguous mid-range instead of committing to foreground/background."""
    valid_indices = [idx for idx in semantic_indices if idx < z.shape[1]]
    if not valid_indices:
        return z.new_tensor(0.0)

    pred = torch.clamp(z[:, valid_indices], 0.0, 1.0)
    softness = max(float(ambiguous_softness), 1e-6)
    lower_gate = torch.sigmoid((pred - ambiguous_low) / softness)
    upper_gate = torch.sigmoid((ambiguous_high - pred) / softness)
    ambiguous_mask = lower_gate * upper_gate
    per_channel_penalty = ambiguous_mask.mean(dim=(0, 2, 3))

    weights = _prepare_term_channel_weights(
        _select_channel_weights(channel_weights, valid_indices),
        len(valid_indices),
        pred.device,
        pred.dtype,
        term_name="binary",
    )
    return torch.sum(per_channel_penalty * weights)


def mutual_exclusion_loss(
    z,
    channel_weights=None,
    exclusion_pairs=DEFAULT_EXCLUSION_PAIRS,
    support_threshold=0.03,
    support_softness=0.02,
    pixel_budget=1.35,
    pair_weight=0.75,
    budget_weight=0.25,
):
    """Suppress biologically implausible crosstalk, especially among discrete organelles and between discrete/structural channels."""
    if z.shape[1] <= 1:
        return z.new_tensor(0.0)

    semantic = torch.clamp(z[:, : len(SEMANTIC_CHANNEL_INDICES)], 0.0, 1.0)
    softness = max(float(support_softness), 1e-6)
    support = torch.sigmoid((semantic - support_threshold) / softness)

    pair_terms = []
    pair_weights = []
    for idx_a, idx_b in exclusion_pairs:
        if idx_a >= support.shape[1] or idx_b >= support.shape[1]:
            continue
        overlap = (support[:, idx_a] * support[:, idx_b]).mean()
        pair_terms.append(overlap)

        channel_name_a = DEFAULT_CHANNEL_NAMES[idx_a]
        channel_name_b = DEFAULT_CHANNEL_NAMES[idx_b]
        weight_a = DEFAULT_SELECTION_CHANNEL_WEIGHTS.get(channel_name_a, 1.0)
        weight_b = DEFAULT_SELECTION_CHANNEL_WEIGHTS.get(channel_name_b, 1.0)
        pair_weights.append(0.5 * float(weight_a + weight_b))

    if pair_terms:
        pair_terms_tensor = torch.stack(pair_terms)
        pair_weights_tensor = torch.tensor(pair_weights, device=z.device, dtype=z.dtype)
        pair_weights_tensor = pair_weights_tensor / pair_weights_tensor.mean().clamp_min(1e-6)
        pair_penalty = torch.sum(pair_terms_tensor * pair_weights_tensor) / max(1, pair_terms_tensor.numel())
    else:
        pair_penalty = z.new_tensor(0.0)

    active_budget = support.sum(dim=1)
    budget_penalty = F.relu(active_budget - pixel_budget).mean()
    return pair_weight * pair_penalty + budget_weight * budget_penalty


def background_suppression_loss(
    z,
    y_weak,
    channel_weights=None,
    background_threshold=0.02,
    background_softness=0.02,
    background_margin=0.03,
    exclude_last_channel=True,
):
    """Suppress latent haze in regions that are background in weak supervision."""
    if exclude_last_channel and z.shape[1] > 1:
        z = z[:, :-1]
        y_weak = y_weak[:, :-1]

    z_clamped = torch.clamp(z, 0.0, 1.0)
    y_clamped = torch.clamp(y_weak, 0.0, 1.0)
    softness = max(float(background_softness), 1e-6)

    background_thresholds = _prepare_channel_parameter_tensor(
        background_threshold,
        z_clamped.shape[1],
        z_clamped.device,
        z_clamped.dtype,
        parameter_name="background_threshold",
    )
    background_margins = _prepare_channel_parameter_tensor(
        background_margin,
        z_clamped.shape[1],
        z_clamped.device,
        z_clamped.dtype,
        parameter_name="background_margin",
    )

    background_mask = torch.sigmoid((background_thresholds - y_clamped) / softness)
    latent_excess = F.relu(z_clamped - background_margins)
    per_channel_penalty = (background_mask * (latent_excess ** 2)).mean(dim=(0, 2, 3))

    weights = _prepare_term_channel_weights(
        channel_weights,
        per_channel_penalty.numel(),
        per_channel_penalty.device,
        per_channel_penalty.dtype,
        term_name="background",
    )
    return torch.sum(per_channel_penalty * weights)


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

    structure_thresholds = _prepare_channel_parameter_tensor(
        structure_threshold,
        z_clamped.shape[1],
        z_clamped.device,
        z_clamped.dtype,
        parameter_name="structure_threshold",
    )

    pred_structure = torch.sigmoid((z_clamped - structure_thresholds) / max(structure_softness, 1e-6))
    target_structure = torch.sigmoid((y_clamped - structure_thresholds) / max(structure_softness, 1e-6))

    weights = _prepare_term_channel_weights(
        channel_weights,
        pred_structure.shape[1],
        pred_structure.device,
        pred_structure.dtype,
        term_name="structure",
    )

    bce = F.binary_cross_entropy(pred_structure, target_structure, reduction="none")
    bce = bce.mean(dim=(0, 2, 3))

    intersection = (pred_structure * target_structure).sum(dim=(0, 2, 3))
    denominator = pred_structure.sum(dim=(0, 2, 3)) + target_structure.sum(dim=(0, 2, 3))
    dice = 1.0 - ((2.0 * intersection + 1e-6) / (denominator + 1e-6))

    return torch.sum((bce_weight * bce + dice_weight * dice) * weights)


def channel_contrast_alignment_loss(
    z,
    y_weak,
    channel_weights=None,
    exclude_last_channel=True,
    max_weight=1.0,
    std_weight=0.5,
):
    """Align per-channel contrast so continuous structures do not collapse into low-amplitude haze."""
    if exclude_last_channel and z.shape[1] > 1:
        z = z[:, :-1]
        y_weak = y_weak[:, :-1]

    z_clamped = torch.clamp(z, 0.0, 1.0)
    y_clamped = torch.clamp(y_weak, 0.0, 1.0)

    z_max = z_clamped.amax(dim=(0, 2, 3))
    y_max = y_clamped.amax(dim=(0, 2, 3))
    z_std = z_clamped.std(dim=(0, 2, 3), unbiased=False)
    y_std = y_clamped.std(dim=(0, 2, 3), unbiased=False)

    weights = _prepare_term_channel_weights(
        channel_weights,
        z_max.numel(),
        z_max.device,
        z_max.dtype,
        term_name="contrast",
    )
    contrast_error = max_weight * ((z_max - y_max) ** 2) + std_weight * ((z_std - y_std) ** 2)
    return torch.sum(contrast_error * weights)


def discrete_peak_repulsion_loss(
    z,
    y_weak,
    channel_weights=None,
    discrete_indices=(0, 1, 2),
    peak_threshold=0.05,
    peak_softness=0.02,
    peak_weight=0.6,
    repulsion_weight=0.4,
):
    """Preserve sharp puncta while discouraging overlap among discrete organelles."""
    valid_indices = [idx for idx in discrete_indices if idx < z.shape[1] and idx < y_weak.shape[1]]
    if not valid_indices:
        return z.new_tensor(0.0)

    pred = torch.clamp(z[:, valid_indices], 0.0, 1.0)
    target = torch.clamp(y_weak[:, valid_indices], 0.0, 1.0)

    pred_local = F.avg_pool2d(pred, kernel_size=3, stride=1, padding=1)
    target_local = F.avg_pool2d(target, kernel_size=3, stride=1, padding=1)
    pred_peakness = F.relu(pred - pred_local)
    target_peakness = F.relu(target - target_local)

    weights = _prepare_term_channel_weights(
        _select_channel_weights(channel_weights, valid_indices),
        len(valid_indices),
        pred.device,
        pred.dtype,
        term_name="occupancy",
    )
    peak_alignment = ((pred_peakness - target_peakness) ** 2).mean(dim=(0, 2, 3))
    peak_loss = torch.sum(peak_alignment * weights)

    softness = max(float(peak_softness), 1e-6)
    pred_support = torch.sigmoid((pred - peak_threshold) / softness)
    target_support = torch.sigmoid((target - peak_threshold) / softness)

    repulsion_terms = []
    for idx_a in range(len(valid_indices)):
        for idx_b in range(idx_a + 1, len(valid_indices)):
            pred_overlap = (pred_support[:, idx_a] * pred_support[:, idx_b]).mean()
            target_overlap = (target_support[:, idx_a] * target_support[:, idx_b]).mean()
            repulsion_terms.append(F.relu(pred_overlap - target_overlap))

    repulsion_loss = (
        torch.stack(repulsion_terms).mean()
        if repulsion_terms
        else pred.new_tensor(0.0)
    )
    return peak_weight * peak_loss + repulsion_weight * repulsion_loss


def _sobel_gradient_components(tensor: torch.Tensor):
    channels = tensor.shape[1]
    kernel_x = tensor.new_tensor(
        [[1.0, 0.0, -1.0], [2.0, 0.0, -2.0], [1.0, 0.0, -1.0]]
    ).view(1, 1, 3, 3)
    kernel_y = tensor.new_tensor(
        [[1.0, 2.0, 1.0], [0.0, 0.0, 0.0], [-1.0, -2.0, -1.0]]
    ).view(1, 1, 3, 3)
    kernel_x = kernel_x.repeat(channels, 1, 1, 1)
    kernel_y = kernel_y.repeat(channels, 1, 1, 1)
    grad_x = F.conv2d(tensor, kernel_x, padding=1, groups=channels)
    grad_y = F.conv2d(tensor, kernel_y, padding=1, groups=channels)
    grad_mag = torch.sqrt(grad_x ** 2 + grad_y ** 2 + 1e-8)
    return grad_x, grad_y, grad_mag


def boundary_alignment_loss(
    z,
    y_weak,
    channel_weights=None,
    structural_indices=CLUSTERED_CHANNEL_INDICES,
    edge_weight=1.0,
    direction_weight=0.35,
):
    """Align edge sharpness and gradient direction for structural channels."""
    valid_indices = [idx for idx in structural_indices if idx < z.shape[1] and idx < y_weak.shape[1]]
    if not valid_indices:
        return z.new_tensor(0.0)

    pred = torch.clamp(z[:, valid_indices], 0.0, 1.0)
    target = torch.clamp(y_weak[:, valid_indices], 0.0, 1.0)
    pred_gx, pred_gy, pred_mag = _sobel_gradient_components(pred)
    target_gx, target_gy, target_mag = _sobel_gradient_components(target)

    weights = _prepare_term_channel_weights(
        _select_channel_weights(channel_weights, valid_indices),
        len(valid_indices),
        pred.device,
        pred.dtype,
        term_name="structure",
    )
    edge_loss = ((pred_mag - target_mag) ** 2).mean(dim=(0, 2, 3))
    direction_loss = (
        (pred_gx - target_gx) ** 2 + (pred_gy - target_gy) ** 2
    ).mean(dim=(0, 2, 3))
    return torch.sum((edge_weight * edge_loss + direction_weight * direction_loss) * weights)


def _soft_erode(img: torch.Tensor) -> torch.Tensor:
    p1 = -F.max_pool2d(-img, kernel_size=(3, 1), stride=1, padding=(1, 0))
    p2 = -F.max_pool2d(-img, kernel_size=(1, 3), stride=1, padding=(0, 1))
    return torch.min(p1, p2)


def _soft_dilate(img: torch.Tensor) -> torch.Tensor:
    return F.max_pool2d(img, kernel_size=3, stride=1, padding=1)


def _soft_open(img: torch.Tensor) -> torch.Tensor:
    return _soft_dilate(_soft_erode(img))


def _soft_skeletonize(img: torch.Tensor, iterations: int = 3) -> torch.Tensor:
    img = torch.clamp(img, 0.0, 1.0)
    skeleton = F.relu(img - _soft_open(img))
    current = img
    for _ in range(max(1, int(iterations))):
        current = _soft_erode(current)
        delta = F.relu(current - _soft_open(current))
        skeleton = skeleton + F.relu(delta - skeleton * delta)
    return skeleton


def reticular_cldice_loss(
    z,
    y_weak,
    channel_weights=None,
    reticular_indices=RETICULAR_CHANNEL_INDICES,
    skeleton_iterations: int = 3,
    exclude_last_channel=True,
):
    """Preserve connectivity for ER and mitochondria via a soft clDice surrogate."""
    if exclude_last_channel and z.shape[1] > 1:
        z = z[:, :-1]
        y_weak = y_weak[:, :-1]

    valid_indices = [idx for idx in reticular_indices if idx < z.shape[1] and idx < y_weak.shape[1]]
    if not valid_indices:
        return z.new_tensor(0.0)

    pred = torch.clamp(z[:, valid_indices], 0.0, 1.0)
    target = torch.clamp(y_weak[:, valid_indices], 0.0, 1.0)

    pred_skeleton = _soft_skeletonize(pred, iterations=skeleton_iterations)
    target_skeleton = _soft_skeletonize(target, iterations=skeleton_iterations)

    topological_precision = (pred_skeleton * target).sum(dim=(0, 2, 3)) / (
        pred_skeleton.sum(dim=(0, 2, 3)) + 1e-6
    )
    topological_sensitivity = (target_skeleton * pred).sum(dim=(0, 2, 3)) / (
        target_skeleton.sum(dim=(0, 2, 3)) + 1e-6
    )
    cldice = 1.0 - (
        (2.0 * topological_precision * topological_sensitivity + 1e-6)
        / (topological_precision + topological_sensitivity + 1e-6)
    )

    weights = _prepare_term_channel_weights(
        _select_channel_weights(channel_weights, valid_indices),
        len(valid_indices),
        pred.device,
        pred.dtype,
        term_name="structure",
    )
    return torch.sum(cldice * weights)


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


def spatial_decoupling_loss(
    z,
    lambda_decouple=1.0,
    exclude_last_channel=True,
    channel_pairs=None,
):
    """
    Penalize overlap between latent channels.

    The draft spectral model only applies global repulsion to punctate channels.
    Structural channels are handled by targeted separation and topology losses.
    """
    if exclude_last_channel and z.shape[1] > 1:
        z = z[:, :-1]

    batch_size, num_channels, h, w = z.shape
    if num_channels <= 1:
        return z.new_tensor(0.0)

    z_flat = z.view(batch_size, num_channels, -1)
    channel_norm = torch.linalg.norm(z_flat, dim=2, keepdim=True).clamp_min(1e-6)
    normalized = z_flat / channel_norm

    if channel_pairs is None:
        valid_discrete = [idx for idx in DISCRETE_CHANNEL_INDICES if idx < num_channels]
        channel_pairs = [
            (valid_discrete[i], valid_discrete[j])
            for i in range(len(valid_discrete))
            for j in range(i + 1, len(valid_discrete))
        ]

    overlap_terms = []
    for i, j in channel_pairs:
        if i >= num_channels or j >= num_channels:
            continue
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
    zeta=0.18,
    rho=0.16,
    tau=0.14,
    upsilon=0.22,
    background_penalty_weight=0.12,
    channel_weights=None,
    positive_region_emphasis=2.0,
    exclude_noise_channel_from_decouple=True,
    sparsity_noise_weight=0.0,
    structure_threshold=0.08,
    structure_softness=0.04,
    occupancy_threshold=0.05,
    occupancy_softness=0.02,
    background_threshold=0.02,
    background_softness=0.02,
    background_margin=0.03,
    semantic_floor=0.02,
    semantic_confidence_softness=0.02,
    semantic_low_confidence_weight=0.12,
    return_components=False,
):
    """Weakly supervised constrained autoencoder objective."""
    l_rec = reconstruction_loss(x, x_hat)
    l_seg = semantic_anchoring_loss(
        z,
        y_weak,
        weight=beta_seg_weight,
        channel_weights=channel_weights,
        positive_region_emphasis=positive_region_emphasis,
        semantic_floor=semantic_floor,
        semantic_confidence_softness=semantic_confidence_softness,
        low_confidence_weight=semantic_low_confidence_weight,
    )

    sparse_indices = [idx for idx in (0, 1, 2, 4) if idx < z.shape[1]]
    l_sparse = latent_sparsity_loss(
        z,
        sparse_channels=sparse_indices,
        noise_channel_index=-1,
        noise_weight=sparsity_noise_weight,
    )
    l_tv = total_variation_loss(z, channel_weights=channel_weights)
    l_binary = differentiable_binarization_penalty(z, channel_weights=channel_weights)
    l_exclusion = mutual_exclusion_loss(z, channel_weights=channel_weights)

    zero_term = z.new_tensor(0.0)

    total = (
        alpha * l_rec
        + beta * l_seg
        + eta * l_sparse
        + theta * l_tv
        + rho * l_binary
        + tau * l_exclusion
    )

    if return_components:
        return total, {
            "reconstruction": l_rec.detach(),
            "semantic": l_seg.detach(),
            "decouple": zero_term.detach(),
            "activity": zero_term.detach(),
            "sparsity": l_sparse.detach(),
            "occupancy": zero_term.detach(),
            "structure": l_tv.detach(),
            "targeted_separation": zero_term.detach(),
            "tv": l_tv.detach(),
            "binary": l_binary.detach(),
            "exclusion": l_exclusion.detach(),
        }

    return total


class OrganelleAutoencoderTrainer:
    """Trainer for the weakly supervised constrained draft autoencoder."""

    def __init__(
        self,
        model,
        optimizer,
        device="cuda",
        channel_weights=None,
        latent_nonzero_threshold=5e-2,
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
        zero_scalar = torch.tensor(0.0, dtype=torch.float32)
        return {
            "pred_mean": zeros.clone(),
            "pred_max": zeros.clone(),
            "pred_nonzero": zeros.clone(),
            "pred_peak_density": zeros.clone(),
            "pred_edge_density": zeros.clone(),
            "target_mean": zeros.clone(),
            "target_max": zeros.clone(),
            "target_nonzero": zeros.clone(),
            "target_peak_density": zeros.clone(),
            "target_edge_density": zeros.clone(),
            "pred_ambiguous_ratio": zero_scalar.clone(),
            "pred_exclusion_overlap": zero_scalar.clone(),
        }

    def _compute_peak_density(
        self,
        tensor: torch.Tensor,
        activation_threshold: float = 0.05,
        contrast_threshold: float = 0.01,
    ) -> torch.Tensor:
        tensor = torch.clamp(tensor, 0.0, 1.0)
        local_max = F.max_pool2d(tensor, kernel_size=3, stride=1, padding=1)
        local_avg = F.avg_pool2d(tensor, kernel_size=3, stride=1, padding=1)
        peak_mask = (
            (tensor >= (local_max - 1e-6))
            & (tensor > activation_threshold)
            & ((tensor - local_avg) > contrast_threshold)
        )
        return peak_mask.float().mean(dim=(0, 2, 3))

    def _compute_edge_density(self, tensor: torch.Tensor) -> torch.Tensor:
        tensor = torch.clamp(tensor, 0.0, 1.0)
        dx = torch.abs(tensor[:, :, :, 1:] - tensor[:, :, :, :-1]).mean(dim=(0, 2, 3))
        dy = torch.abs(tensor[:, :, 1:, :] - tensor[:, :, :-1, :]).mean(dim=(0, 2, 3))
        return 0.5 * (dx + dy)

    def _compute_ambiguous_ratio(
        self,
        tensor: torch.Tensor,
        semantic_indices=SEMANTIC_CHANNEL_INDICES,
        low: float = 0.2,
        high: float = 0.8,
    ) -> torch.Tensor:
        valid_indices = [idx for idx in semantic_indices if idx < tensor.shape[1]]
        if not valid_indices:
            return tensor.new_tensor(0.0)
        semantic = torch.clamp(tensor[:, valid_indices], 0.0, 1.0)
        return ((semantic > low) & (semantic < high)).float().mean()

    def _compute_exclusion_overlap(
        self,
        tensor: torch.Tensor,
        support_threshold: float = 0.03,
        support_softness: float = 0.02,
        exclusion_pairs=DEFAULT_EXCLUSION_PAIRS,
    ) -> torch.Tensor:
        semantic = torch.clamp(tensor[:, : len(SEMANTIC_CHANNEL_INDICES)], 0.0, 1.0)
        if semantic.shape[1] == 0:
            return tensor.new_tensor(0.0)
        support = torch.sigmoid((semantic - support_threshold) / max(support_softness, 1e-6))
        overlaps = []
        for idx_a, idx_b in exclusion_pairs:
            if idx_a >= support.shape[1] or idx_b >= support.shape[1]:
                continue
            overlaps.append((support[:, idx_a] * support[:, idx_b]).mean())
        if not overlaps:
            return tensor.new_tensor(0.0)
        return torch.stack(overlaps).mean()

    def _update_epoch_diagnostics(self, diagnostics, z, y_weak):
        cleaned_target, _, _ = _prepare_weak_semantic_target(y_weak)
        diagnostics["pred_mean"] += z.mean(dim=(0, 2, 3)).detach().cpu()
        diagnostics["pred_max"] += z.amax(dim=(0, 2, 3)).detach().cpu()
        diagnostics["pred_nonzero"] += (
            (z > self.latent_nonzero_threshold).float().mean(dim=(0, 2, 3)).detach().cpu()
        )
        diagnostics["pred_peak_density"] += self._compute_peak_density(z).detach().cpu()
        diagnostics["pred_edge_density"] += self._compute_edge_density(z).detach().cpu()
        diagnostics["target_mean"] += cleaned_target.mean(dim=(0, 2, 3)).detach().cpu()
        diagnostics["target_max"] += cleaned_target.amax(dim=(0, 2, 3)).detach().cpu()
        diagnostics["target_nonzero"] += (
            (cleaned_target > self.latent_nonzero_threshold).float().mean(dim=(0, 2, 3)).detach().cpu()
        )
        diagnostics["target_peak_density"] += self._compute_peak_density(cleaned_target).detach().cpu()
        diagnostics["target_edge_density"] += self._compute_edge_density(cleaned_target).detach().cpu()
        diagnostics["pred_ambiguous_ratio"] += self._compute_ambiguous_ratio(z).detach().cpu()
        diagnostics["pred_exclusion_overlap"] += self._compute_exclusion_overlap(z).detach().cpu()

    def _finalize_epoch_diagnostics(self, diagnostics, num_batches):
        if diagnostics is None:
            return {
                "pred_mean": [],
                "pred_max": [],
                "pred_nonzero": [],
                "pred_peak_density": [],
                "pred_edge_density": [],
                "target_mean": [],
                "target_max": [],
                "target_nonzero": [],
                "target_peak_density": [],
                "target_edge_density": [],
                "pred_ambiguous_ratio": 0.0,
                "pred_exclusion_overlap": 0.0,
            }
        result = {}
        for key, value in diagnostics.items():
            result[key] = (value / max(1, num_batches)).tolist()
        return result

    def _format_channel_values(self, values):
        return " | ".join(f"c{idx}={value:.3f}" for idx, value in enumerate(values))

    def _render_progress_bar(self, stage, current, total, running_loss, start_time):
        if total <= 0:
            return

        ratio = min(max(current / max(1, total), 0.0), 1.0)
        bar_width = 28
        filled = int(round(bar_width * ratio))
        bar = "#" * filled + "-" * max(0, bar_width - filled)

        elapsed = max(0.0, time.perf_counter() - start_time)
        avg_loss = running_loss / max(1, current)
        items_per_second = current / elapsed if elapsed > 1e-6 else 0.0
        eta_seconds = (total - current) / items_per_second if items_per_second > 1e-6 else 0.0

        total_updates = 12
        update_interval = max(1, total // total_updates)
        should_print = current == 1 or current == total or current % update_interval == 0
        if not should_print:
            return

        message = (
            f"  {stage}: [{bar}] "
            f"{current:>3}/{total:<3} "
            f"{ratio * 100:5.1f}% "
            f"avg_loss={avg_loss:.4f} "
            f"eta={eta_seconds:5.1f}s"
        )
        print(message, flush=True)

    def _get_selection_channel_weights(self, num_channels: int):
        if num_channels <= 0:
            return []
        channel_names = DEFAULT_CHANNEL_NAMES[:num_channels]
        weights = [
            float(DEFAULT_SELECTION_CHANNEL_WEIGHTS.get(name, 1.0))
            for name in channel_names
        ]
        normalization = sum(weights) / max(1, len(weights))
        return [weight / max(normalization, 1e-6) for weight in weights]

    def get_hyperparameters(self, epoch, total_epochs):
        """Choose a simple weak-supervision schedule for the current epoch."""
        phase_ratio = epoch / max(1, total_epochs)
        from_scratch = bool(self.training_config.get("from_scratch", False))
        alpha = 1.0
        beta_seg_weight = 1.0

        if self.schedule_mode == "legacy" and not from_scratch:
            if phase_ratio < 0.20:
                beta = 0.30
                eta = 0.008
                theta = 0.006
                rho = 0.004
                tau = 0.002
                positive_region_emphasis = 1.2
                semantic_floor = 0.024
                semantic_low_confidence_weight = 0.06
            elif phase_ratio < 0.60:
                beta = 0.56
                eta = 0.010
                theta = 0.008
                rho = 0.008
                tau = 0.006
                positive_region_emphasis = 1.6
                semantic_floor = 0.021
                semantic_low_confidence_weight = 0.10
            else:
                beta = 0.76
                eta = 0.012
                theta = 0.012
                positive_region_emphasis = 2.0
                rho = 0.012
                tau = 0.010
                semantic_floor = 0.018
                semantic_low_confidence_weight = 0.14
        else:
            if from_scratch:
                if phase_ratio < 0.20:
                    beta = 0.20
                    eta = 0.008
                    theta = 0.005
                    rho = 0.003
                    tau = 0.002
                    positive_region_emphasis = 1.0
                    semantic_floor = 0.024
                    semantic_low_confidence_weight = 0.05
                    binary_temperature = 0.14
                elif phase_ratio < 0.55:
                    beta = 0.44
                    eta = 0.010
                    theta = 0.008
                    rho = 0.008
                    tau = 0.006
                    positive_region_emphasis = 1.5
                    semantic_floor = 0.021
                    semantic_low_confidence_weight = 0.09
                    binary_temperature = 0.11
                else:
                    beta = 0.70
                    eta = 0.012
                    theta = 0.012
                    positive_region_emphasis = 2.0
                    rho = 0.014
                    tau = 0.010
                    semantic_floor = 0.018
                    semantic_low_confidence_weight = 0.14
                    binary_temperature = 0.08
            else:
                if phase_ratio < 0.20:
                    beta = 0.28
                    eta = 0.008
                    theta = 0.005
                    rho = 0.004
                    tau = 0.002
                    positive_region_emphasis = 1.2
                    semantic_floor = 0.023
                    semantic_low_confidence_weight = 0.06
                    binary_temperature = 0.12
                elif phase_ratio < 0.60:
                    beta = 0.52
                    eta = 0.010
                    theta = 0.008
                    rho = 0.008
                    tau = 0.006
                    positive_region_emphasis = 1.6
                    semantic_floor = 0.020
                    semantic_low_confidence_weight = 0.10
                    binary_temperature = 0.10
                else:
                    beta = 0.74
                    eta = 0.012
                    theta = 0.012
                    positive_region_emphasis = 2.0
                    rho = 0.012
                    tau = 0.010
                    semantic_floor = 0.018
                    semantic_low_confidence_weight = 0.14
                    binary_temperature = 0.08

        if "binary_temperature" not in locals():
            binary_temperature = 0.08

        return {
            "alpha": alpha,
            "beta": beta,
            "gamma": 0.0,
            "beta_seg_weight": beta_seg_weight,
            "delta": 0.0,
            "eta": eta,
            "iota": 0.0,
            "zeta": 0.0,
            "rho": rho,
            "tau": tau,
            "upsilon": 0.0,
            "background_penalty_weight": 0.0,
            "theta": theta,
            "kappa": 0.0,
            "positive_region_emphasis": positive_region_emphasis,
            "sparsity_noise_weight": 0.0,
            "structure_threshold": 0.08,
            "structure_softness": 0.04,
            "occupancy_threshold": 0.05,
            "occupancy_softness": 0.02,
            "background_threshold": 0.02,
            "background_softness": 0.02,
            "background_margin": 0.03,
            "semantic_floor": semantic_floor,
            "semantic_confidence_softness": 0.02,
            "semantic_low_confidence_weight": semantic_low_confidence_weight,
            "binary_temperature": binary_temperature,
            "binary_threshold": 0.05,
        }

    def _compute_selection_metrics(self, val_loss: float, diagnostics: Dict[str, Any]) -> Dict[str, float]:
        """Build a simple selection metric aligned with weak semantic supervision."""
        pred_mean = diagnostics.get("pred_mean", [])
        pred_nonzero = diagnostics.get("pred_nonzero", [])
        target_mean = diagnostics.get("target_mean", [])
        target_nonzero = diagnostics.get("target_nonzero", [])

        organelle_channels = max(0, len(pred_mean) - 1)
        organelle_pred_mean = pred_mean[:organelle_channels] if organelle_channels else pred_mean
        organelle_target_mean = target_mean[:organelle_channels] if organelle_channels else target_mean

        semantic_indices = [idx for idx in range(organelle_channels)]

        if semantic_indices:
            occupancy_gap = sum(
                abs(float(pred_nonzero[idx]) - float(target_nonzero[idx]))
                for idx in semantic_indices
            ) / max(1, len(semantic_indices))
            diffuse_penalty = sum(
                max(0.0, float(pred_nonzero[idx]) - float(target_nonzero[idx]))
                for idx in semantic_indices
            ) / max(1, len(semantic_indices))
        else:
            occupancy_gap = 0.0
            diffuse_penalty = 0.0

        if semantic_indices:
            channel_mean_gap = sum(
                abs(float(organelle_pred_mean[idx]) - float(organelle_target_mean[idx]))
                for idx in semantic_indices
            ) / max(1, len(semantic_indices))
        else:
            channel_mean_gap = 0.0

        if organelle_pred_mean:
            organelle_mean = sum(float(value) for value in organelle_pred_mean) / max(1, len(organelle_pred_mean))
        else:
            organelle_mean = 0.0

        noise_mean = float(pred_mean[-1]) if pred_mean else 0.0
        noise_dominance_penalty = max(0.0, noise_mean - 1.15 * organelle_mean)
        ambiguous_penalty = float(diagnostics.get("pred_ambiguous_ratio", 0.0))
        exclusion_penalty = float(diagnostics.get("pred_exclusion_overlap", 0.0))

        selection_loss = (
            float(val_loss)
            + 0.60 * occupancy_gap
            + 0.30 * diffuse_penalty
            + 0.40 * channel_mean_gap
            + 0.25 * noise_dominance_penalty
            + 0.10 * ambiguous_penalty
            + 0.08 * exclusion_penalty
        )

        return {
            "selection_loss": float(selection_loss),
            "occupancy_gap": float(occupancy_gap),
            "diffuse_penalty": float(diffuse_penalty),
            "channel_mean_gap": float(channel_mean_gap),
            "noise_dominance_penalty": float(noise_dominance_penalty),
            "ambiguous_penalty": float(ambiguous_penalty),
            "exclusion_penalty": float(exclusion_penalty),
        }

    def train_epoch(self, train_loader, epoch, total_epochs):
        self.model.train()
        total_loss_value = 0.0
        num_batches = 0
        hyperparams = self.get_hyperparameters(epoch, total_epochs)
        if hasattr(self.model, "set_decoder_binarization"):
            self.model.set_decoder_binarization(
                binary_temperature=hyperparams.get("binary_temperature"),
                binary_threshold=hyperparams.get("binary_threshold"),
            )
        diagnostics = None
        total_batches = len(train_loader)
        progress_start_time = time.perf_counter()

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
                zeta=hyperparams["zeta"],
                rho=hyperparams["rho"],
                tau=hyperparams["tau"],
                upsilon=hyperparams["upsilon"],
                background_penalty_weight=hyperparams["background_penalty_weight"],
                theta=hyperparams["theta"],
                kappa=hyperparams["kappa"],
                channel_weights=self.channel_weights,
                positive_region_emphasis=hyperparams["positive_region_emphasis"],
                sparsity_noise_weight=hyperparams["sparsity_noise_weight"],
                structure_threshold=hyperparams["structure_threshold"],
                structure_softness=hyperparams["structure_softness"],
                occupancy_threshold=hyperparams["occupancy_threshold"],
                occupancy_softness=hyperparams["occupancy_softness"],
                background_threshold=hyperparams["background_threshold"],
                background_softness=hyperparams["background_softness"],
                background_margin=hyperparams["background_margin"],
                semantic_floor=hyperparams["semantic_floor"],
                semantic_confidence_softness=hyperparams["semantic_confidence_softness"],
                semantic_low_confidence_weight=hyperparams["semantic_low_confidence_weight"],
            )
            loss.backward()
            if self.grad_clip_norm is not None and self.grad_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip_norm)
            self.optimizer.step()

            self._update_epoch_diagnostics(diagnostics, z, y_weak)
            total_loss_value += loss.item()
            num_batches += 1
            self._render_progress_bar(
                stage=f"train e{epoch+1}",
                current=num_batches,
                total=total_batches,
                running_loss=total_loss_value,
                start_time=progress_start_time,
            )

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
                f"channel_mean_gap={selection_metrics['channel_mean_gap']:.4f}, "
                f"noise_penalty={selection_metrics['noise_dominance_penalty']:.4f}, "
                f"ambiguous_penalty={selection_metrics['ambiguous_penalty']:.4f}, "
                f"exclusion_penalty={selection_metrics['exclusion_penalty']:.4f}"
            )

            if self.scheduler is not None:
                try:
                    self.scheduler.step(val_loss)
                except TypeError:
                    self.scheduler.step()

            if best_selection_loss - selection_loss > self.early_stopping_min_delta:
                best_selection_loss = selection_loss
                best_epoch = epoch + 1
                epochs_without_improvement = 0
                if checkpoint_dir is not None:
                    best_model_path = os.path.join(checkpoint_dir, f"{active_model_slot}_model.pth")
                    checkpoint_payload = build_training_checkpoint(
                        self.model,
                        optimizer=self.optimizer,
                        scheduler=self.scheduler,
                        epoch=epoch + 1,
                        history={
                            "train_loss": list(self.loss_history),
                            "val_loss": list(self.val_loss_history),
                            "selection_loss": list(selection_loss_history),
                            "lr_history": list(self.lr_history),
                        },
                        training_config=self.training_config,
                        extra_metadata={
                            "best_selection_loss": float(best_selection_loss),
                            "best_val_loss": float(best_val_loss),
                            "selection_metrics": dict(selection_metrics),
                        },
                    )
                    torch.save(checkpoint_payload, best_model_path)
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

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                if checkpoint_dir is not None:
                    best_val_model_path = os.path.join(
                        checkpoint_dir,
                        f"{active_model_slot}_best_val_model.pth",
                    )
                    checkpoint_payload = build_training_checkpoint(
                        self.model,
                        optimizer=self.optimizer,
                        scheduler=self.scheduler,
                        epoch=epoch + 1,
                        history={
                            "train_loss": list(self.loss_history),
                            "val_loss": list(self.val_loss_history),
                            "selection_loss": list(selection_loss_history),
                            "lr_history": list(self.lr_history),
                        },
                        training_config=self.training_config,
                        extra_metadata={
                            "best_selection_loss": float(best_selection_loss),
                            "best_val_loss": float(best_val_loss),
                            "selection_metrics": dict(selection_metrics),
                        },
                    )
                    torch.save(checkpoint_payload, best_val_model_path)
                    print(f"  Updated {active_model_slot} best-val model (val loss: {val_loss:.6f})")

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
        if hasattr(self.model, "set_decoder_binarization"):
            self.model.set_decoder_binarization(
                binary_temperature=None if hyperparams is None else hyperparams.get("binary_temperature"),
                binary_threshold=None if hyperparams is None else hyperparams.get("binary_threshold"),
            )
        total_loss_value = 0.0
        num_batches = 0
        diagnostics = None
        total_batches = len(val_loader)
        progress_start_time = time.perf_counter()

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
                    zeta=0.18 if hyperparams is None else hyperparams["zeta"],
                    rho=0.16 if hyperparams is None else hyperparams["rho"],
                    tau=0.14 if hyperparams is None else hyperparams["tau"],
                    upsilon=0.22 if hyperparams is None else hyperparams["upsilon"],
                    background_penalty_weight=0.12 if hyperparams is None else hyperparams["background_penalty_weight"],
                    theta=0.20 if hyperparams is None else hyperparams["theta"],
                    kappa=0.20 if hyperparams is None else hyperparams["kappa"],
                    channel_weights=self.channel_weights,
                    positive_region_emphasis=2.5 if hyperparams is None else hyperparams["positive_region_emphasis"],
                    sparsity_noise_weight=0.0 if hyperparams is None else hyperparams["sparsity_noise_weight"],
                    structure_threshold=0.08 if hyperparams is None else hyperparams["structure_threshold"],
                    structure_softness=0.04 if hyperparams is None else hyperparams["structure_softness"],
                    occupancy_threshold=0.05 if hyperparams is None else hyperparams["occupancy_threshold"],
                    occupancy_softness=0.02 if hyperparams is None else hyperparams["occupancy_softness"],
                    background_threshold=0.02 if hyperparams is None else hyperparams["background_threshold"],
                    background_softness=0.02 if hyperparams is None else hyperparams["background_softness"],
                    background_margin=0.03 if hyperparams is None else hyperparams["background_margin"],
                    semantic_floor=0.02 if hyperparams is None else hyperparams["semantic_floor"],
                    semantic_confidence_softness=0.02 if hyperparams is None else hyperparams["semantic_confidence_softness"],
                    semantic_low_confidence_weight=0.12 if hyperparams is None else hyperparams["semantic_low_confidence_weight"],
                )
                self._update_epoch_diagnostics(diagnostics, z, y_weak)

                total_loss_value += loss.item()
                num_batches += 1
                self._render_progress_bar(
                    stage="val",
                    current=num_batches,
                    total=total_batches,
                    running_loss=total_loss_value,
                    start_time=progress_start_time,
                )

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
