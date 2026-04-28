"""
连绵型细胞器分割器

用于分割内质网、细胞骨架等连绵型细胞器。
优先使用已训练的U-Net；如果没有可用权重，则回退到传统阈值方法。
"""

from typing import Any, Dict, List

import cv2
import numpy as np
from skimage import filters, measure, morphology
from skimage.morphology import skeletonize, thin

from .segmentation_strategy import SegmentationStrategy
from ..utils.image_utils import ImageUtils

try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("Warning: PyTorch not available. Using fallback methods for continuous segmentation.")


if TORCH_AVAILABLE:
    class SimpleUNet(nn.Module):
        """简化的U-Net模型用于语义分割。"""

        def __init__(self, in_channels: int = 1, out_channels: int = 1, features: int = 64):
            super().__init__()

            self.encoder1 = self._conv_block(in_channels, features)
            self.pool1 = nn.MaxPool2d(2)
            self.encoder2 = self._conv_block(features, features * 2)
            self.pool2 = nn.MaxPool2d(2)
            self.encoder3 = self._conv_block(features * 2, features * 4)
            self.pool3 = nn.MaxPool2d(2)

            self.bottleneck = self._conv_block(features * 4, features * 8)

            self.upconv3 = nn.ConvTranspose2d(features * 8, features * 4, 2, stride=2)
            self.decoder3 = self._conv_block(features * 8, features * 4)
            self.upconv2 = nn.ConvTranspose2d(features * 4, features * 2, 2, stride=2)
            self.decoder2 = self._conv_block(features * 4, features * 2)
            self.upconv1 = nn.ConvTranspose2d(features * 2, features, 2, stride=2)
            self.decoder1 = self._conv_block(features * 2, features)

            self.conv_out = nn.Conv2d(features, out_channels, 1)

        def _conv_block(self, in_channels: int, out_channels: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 3, padding=1),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_channels, out_channels, 3, padding=1),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            enc1 = self.encoder1(x)
            enc2 = self.encoder2(self.pool1(enc1))
            enc3 = self.encoder3(self.pool2(enc2))

            bottleneck = self.bottleneck(self.pool3(enc3))

            dec3 = self.upconv3(bottleneck)
            dec3 = torch.cat((dec3, enc3), dim=1)
            dec3 = self.decoder3(dec3)

            dec2 = self.upconv2(dec3)
            dec2 = torch.cat((dec2, enc2), dim=1)
            dec2 = self.decoder2(dec2)

            dec1 = self.upconv1(dec2)
            dec1 = torch.cat((dec1, enc1), dim=1)
            dec1 = self.decoder1(dec1)

            return torch.sigmoid(self.conv_out(dec1))
else:
    class SimpleUNet:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs):
            raise RuntimeError("PyTorch is required to use SimpleUNet")


class ContinuousOrganelleSegmenter(SegmentationStrategy):
    """连绵型细胞器分割器。"""

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)

        params = config.get('parameters', {})

        self.unet_model_path = ImageUtils.resolve_optional_path(params.get('unet_model_path'))
        self.threshold = params.get('threshold', 0.5)
        self.use_gpu = params.get('use_gpu', False)

        self.skeleton_method = params.get('skeleton_method', 'zhang')
        self.apply_skeleton = params.get('apply_skeleton', True)

        self.morphology_kernel_size = params.get('morphology_kernel_size', 3)
        self.apply_opening = params.get('apply_opening', True)
        self.apply_closing = params.get('apply_closing', True)

        self.min_area = params.get('min_area', 50)
        self.connectivity = params.get('connectivity', 8)
        self.fallback_method = config.get('fallback_method', 'threshold')
        self.last_used_method = None
        self.tubeness_sigma_min = params.get('tubeness_sigma_min', 1.0)
        self.tubeness_sigma_max = params.get('tubeness_sigma_max', 5.0)
        self.tubeness_sigma_step = params.get('tubeness_sigma_step', 1.0)
        self.tubeness_threshold = params.get('tubeness_threshold', 0.08)
        self.tubeness_percentile = params.get('tubeness_percentile', 85.0)
        self.tubeness_intensity_weight = params.get('tubeness_intensity_weight', 0.25)
        self.tubeness_support_threshold = params.get('tubeness_support_threshold', 0.03)
        self.tubeness_support_threshold_method = params.get('tubeness_support_threshold_method', 'manual')
        self.tubeness_support_threshold_scale = params.get('tubeness_support_threshold_scale', 1.0)
        self.tubeness_closing_radius = params.get('tubeness_closing_radius', 2)
        self.tubeness_dilation_radius = params.get('tubeness_dilation_radius', 1)
        self.background_subtraction = params.get('background_subtraction', False)
        self.background_sigma = params.get('background_sigma', 24.0)
        self.semantic_mask = params.get('semantic_mask', False)

        self.unet_model = None
        self.device = None

        if TORCH_AVAILABLE:
            self.device = torch.device('cuda' if self.use_gpu and torch.cuda.is_available() else 'cpu')

            if self.unet_model_path and self.unet_model_path.exists():
                try:
                    self.unet_model = SimpleUNet()
                    self.unet_model.load_state_dict(torch.load(self.unet_model_path, map_location=self.device))
                    self.unet_model.to(self.device)
                    self.unet_model.eval()
                except Exception as e:
                    print(f"Warning: Failed to load U-Net model: {e}")
                    print("Using fallback segmentation method.")
            else:
                print("Warning: No trained U-Net model found. Using fallback segmentation method.")

    def segment(self, image: np.ndarray) -> np.ndarray:
        if not self.validate_input(image):
            raise ValueError("Invalid input image")

        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

        image_normalized = self._normalize_image(image)

        try:
            if self.unet_model is not None and TORCH_AVAILABLE:
                mask = self._segment_with_unet(image_normalized)
                self.last_used_method = 'unet'
            else:
                mask = self._segment_with_fallback(image_normalized)
        except Exception as e:
            print(f"U-Net segmentation failed: {e}. Using fallback method.")
            mask = self._segment_with_fallback(image_normalized)

        if self.semantic_mask and self.last_used_method == 'tubeness':
            return mask

        mask = self._postprocess_mask(mask)

        if self.apply_skeleton:
            _ = self._extract_skeleton(mask)

        return mask

    def _normalize_image(self, image: np.ndarray) -> np.ndarray:
        if image.dtype == np.uint8:
            return image.astype(np.float32) / 255.0
        if image.dtype == np.uint16:
            return image.astype(np.float32) / 65535.0

        img_min, img_max = image.min(), image.max()
        if img_max > img_min:
            return (image - img_min) / (img_max - img_min)
        return image.astype(np.float32)

    def _segment_with_unet(self, image: np.ndarray) -> np.ndarray:
        if not TORCH_AVAILABLE or self.unet_model is None:
            raise RuntimeError("U-Net model not available")

        padded_image, original_shape = ImageUtils.pad_to_multiple(image, multiple=8)
        input_tensor = torch.from_numpy(padded_image).float().unsqueeze(0).unsqueeze(0).to(self.device)

        with torch.no_grad():
            output = self.unet_model(input_tensor)
            probability_map = output.squeeze().cpu().numpy()

        probability_map = ImageUtils.crop_to_shape(probability_map, original_shape)
        binary_mask = probability_map > self.threshold
        return ImageUtils.label_binary_mask(binary_mask, connectivity=self.connectivity)

    def _segment_with_fallback(self, image: np.ndarray) -> np.ndarray:
        if self.fallback_method == 'tubeness':
            self.last_used_method = 'tubeness'
            return self._tubeness_segmentation(image)
        if self.fallback_method == 'adaptive':
            self.last_used_method = 'adaptive'
            return self._adaptive_threshold_segmentation(image)
        self.last_used_method = 'threshold'
        return self._threshold_segmentation(image)

    def _threshold_segmentation(self, image: np.ndarray) -> np.ndarray:
        threshold = filters.threshold_otsu(image)
        binary_mask = image > threshold
        return ImageUtils.label_binary_mask(binary_mask, connectivity=self.connectivity)

    def _adaptive_threshold_segmentation(self, image: np.ndarray) -> np.ndarray:
        image_uint8 = (image * 255).astype(np.uint8)
        binary_mask = cv2.adaptiveThreshold(
            image_uint8, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 11, 2
        ) > 0
        return ImageUtils.label_binary_mask(binary_mask, connectivity=self.connectivity)

    def _tubeness_segmentation(self, image: np.ndarray) -> np.ndarray:
        sigmas = np.arange(
            self.tubeness_sigma_min,
            self.tubeness_sigma_max + 0.5 * self.tubeness_sigma_step,
            self.tubeness_sigma_step,
        )
        sigmas = sigmas[sigmas > 0]
        if sigmas.size == 0:
            sigmas = np.array([1.0], dtype=np.float32)

        work_image = self._subtract_background(image) if self.background_subtraction else image

        smoothed = filters.gaussian(work_image, sigma=0.7, preserve_range=True)
        response = filters.frangi(smoothed, sigmas=sigmas, black_ridges=False)
        response = np.nan_to_num(response, nan=0.0, posinf=0.0, neginf=0.0)
        response = self._normalize_image(response.astype(np.float32))

        if self.tubeness_intensity_weight > 0:
            response = (
                (1.0 - self.tubeness_intensity_weight) * response
                + self.tubeness_intensity_weight * work_image
            )
            response = self._normalize_image(response.astype(np.float32))

        positive = response[response > 0]
        if positive.size > 0:
            percentile_threshold = np.percentile(positive, self.tubeness_percentile)
            threshold = max(float(self.tubeness_threshold), float(percentile_threshold))
        else:
            threshold = float(self.tubeness_threshold)

        binary_mask = response > threshold
        support_threshold = self._resolve_support_threshold(work_image)
        if support_threshold > 0:
            binary_mask &= work_image > support_threshold

        if self.tubeness_closing_radius > 0:
            binary_mask = morphology.binary_closing(
                binary_mask, morphology.disk(self.tubeness_closing_radius)
            )
        if self.tubeness_dilation_radius > 0:
            binary_mask = morphology.binary_dilation(
                binary_mask, morphology.disk(self.tubeness_dilation_radius)
            )

        binary_mask = morphology.remove_small_objects(
            binary_mask,
            min_size=max(1, int(self.min_area)),
            connectivity=ImageUtils.normalize_connectivity(self.connectivity, 2),
        )
        if self.semantic_mask:
            semantic_mask = np.zeros_like(binary_mask, dtype=np.uint16)
            semantic_mask[binary_mask] = 1
            return semantic_mask
        return ImageUtils.label_binary_mask(binary_mask, connectivity=self.connectivity)

    def _subtract_background(self, image: np.ndarray) -> np.ndarray:
        """Remove broad diffuse fluorescence before ridge enhancement."""
        sigma = max(1.0, float(self.background_sigma))
        background = filters.gaussian(image, sigma=sigma, preserve_range=True)
        foreground = np.clip(image - background, 0, None)
        return self._normalize_image(foreground.astype(np.float32))

    def _resolve_support_threshold(self, image: np.ndarray) -> float:
        """Resolve the auxiliary intensity support threshold."""
        method = self.tubeness_support_threshold_method
        positive = image[image > 0]
        auto_threshold = 0.0
        if positive.size > 0:
            if method == 'mean':
                auto_threshold = float(positive.mean())
            elif method == 'otsu':
                auto_threshold = float(filters.threshold_otsu(image))
            elif method == 'triangle':
                auto_threshold = float(filters.threshold_triangle(image))

        scaled_threshold = auto_threshold * float(self.tubeness_support_threshold_scale)
        return max(float(self.tubeness_support_threshold), scaled_threshold)

    def _postprocess_mask(self, mask: np.ndarray) -> np.ndarray:
        if mask.max() == 0:
            return mask

        binary_mask = mask > 0

        if self.apply_opening:
            kernel = morphology.disk(self.morphology_kernel_size)
            binary_mask = morphology.opening(binary_mask, kernel)

        if self.apply_closing:
            kernel = morphology.disk(self.morphology_kernel_size)
            binary_mask = morphology.closing(binary_mask, kernel)

        labeled_mask = ImageUtils.label_binary_mask(binary_mask, connectivity=self.connectivity)
        labeled_mask = self._filter_by_size(labeled_mask)
        labeled_mask = self._relabel_mask(labeled_mask)
        return labeled_mask

    def _filter_by_size(self, mask: np.ndarray) -> np.ndarray:
        if mask.max() == 0:
            return mask

        filtered_mask = np.zeros_like(mask)
        for region in measure.regionprops(mask):
            if region.area >= self.min_area:
                coords = region.coords
                filtered_mask[coords[:, 0], coords[:, 1]] = region.label
        return filtered_mask

    def _relabel_mask(self, mask: np.ndarray) -> np.ndarray:
        if mask.max() == 0:
            return mask

        relabeled_mask = np.zeros_like(mask)
        unique_labels = np.unique(mask)
        unique_labels = unique_labels[unique_labels > 0]

        for new_label, old_label in enumerate(unique_labels, 1):
            relabeled_mask[mask == old_label] = new_label
        return relabeled_mask

    def _extract_skeleton(self, mask: np.ndarray) -> np.ndarray:
        if mask.max() == 0:
            return np.zeros_like(mask, dtype=np.uint8)

        binary_mask = mask > 0
        if self.skeleton_method == 'zhang':
            skeleton = skeletonize(binary_mask, method='zhang')
        elif self.skeleton_method == 'lee':
            skeleton = skeletonize(binary_mask, method='lee')
        else:
            skeleton = thin(binary_mask)
        return skeleton.astype(np.uint8)

    def get_skeleton(self, mask: np.ndarray) -> np.ndarray:
        return self._extract_skeleton(mask)

    def get_required_preprocessing(self) -> List[str]:
        return ['denoising', 'enhancement']

    def get_segmentation_info(self) -> Dict[str, Any]:
        return {
            'strategy_type': 'continuous',
            'primary_method': 'unet',
            'fallback_method': self.fallback_method,
            'torch_available': TORCH_AVAILABLE,
            'model_loaded': self.unet_model is not None,
            'device': str(self.device) if self.device else None,
            'threshold': self.threshold,
            'skeleton_method': self.skeleton_method,
            'postprocessing': {
                'min_area': self.min_area,
                'morphology_kernel_size': self.morphology_kernel_size,
                'apply_skeleton': self.apply_skeleton,
            },
        }
