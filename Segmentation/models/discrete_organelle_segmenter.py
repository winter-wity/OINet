"""
离散型细胞器分割器

用于分割溶酶体、过氧化物酶体、脂滴等离散型细胞器。
采用Cellpose模型或LoG检测器进行初始分割，然后应用阈值分割和连通域分析进行后处理。
"""

from typing import List, Dict, Any, Optional, Tuple
import numpy as np
import cv2
from scipy import ndimage
from skimage import filters, measure, morphology, segmentation
from skimage.feature import blob_log, peak_local_max
from .segmentation_strategy import SegmentationStrategy
from ..utils.image_utils import ImageUtils

try:
    from cellpose import models
    CELLPOSE_AVAILABLE = True
except ImportError:
    CELLPOSE_AVAILABLE = False
    print("Warning: Cellpose not available. Using LoG detection as fallback.")


class DiscreteOrganelleSegmenter(SegmentationStrategy):
    """离散型细胞器分割器"""
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化离散型分割器
        
        Args:
            config: 分割配置参数
        """
        super().__init__(config)
        
        # 获取配置参数
        params = config.get('parameters', {})
        
        # Cellpose配置
        self.cellpose_model_type = params.get('cellpose_model_type', 'cyto')
        self.cellpose_diameter = params.get('cellpose_diameter', 30)
        self.use_gpu = params.get('use_gpu', False)
        
        # LoG检测器配置
        self.log_sigma_min = params.get('log_sigma_min', 1)
        self.log_sigma_max = params.get('log_sigma_max', 16)
        self.log_num_sigma = params.get('log_num_sigma', 10)
        self.log_threshold = params.get('log_threshold', 0.1)
        self.fast_blob_mode = params.get('fast_blob_mode', False)
        self.force_exact_log = params.get('force_exact_log', False)
        self.fast_blob_max_pixels = params.get('fast_blob_max_pixels', 512 * 512)
        self.peak_sigma = params.get('peak_sigma', 1.2)
        self.peak_min_distance = params.get('peak_min_distance', 4)
        self.peak_threshold_abs = params.get('peak_threshold_abs', 0.05)
        self.peak_threshold_rel = params.get('peak_threshold_rel', 0.0)
        self.peak_max_peaks = params.get('peak_max_peaks', 4000)
        self.peak_radius = params.get('peak_radius', 4)

        # 检测前增强配置：优先用于像 lysosome 这类“亮点 + 背景颗粒”场景
        self.background_subtraction = params.get('background_subtraction', False)
        self.background_sigma = params.get('background_sigma', 12.0)
        self.white_tophat_radius = params.get('white_tophat_radius', 0)
        self.detection_floor_quantile = params.get('detection_floor_quantile', 0.0)
        
        # 阈值分割配置
        self.threshold_method = params.get('threshold_method', 'otsu')
        self.manual_threshold = params.get('manual_threshold', None)
        
        # 连通域分析配置
        self.min_area = params.get('min_area', 10)
        self.max_area = params.get('max_area', 10000)
        self.connectivity = params.get('connectivity', 8)
        self.min_foreground_pixels_for_cellpose = params.get(
            'min_foreground_pixels_for_cellpose',
            max(1, self.min_area)
        )
        self.min_objects_count_for_cellpose = params.get(
            'min_objects_count_for_cellpose',
            8
        )
        self.min_mask_coverage_ratio_for_cellpose = params.get(
            'min_mask_coverage_ratio_for_cellpose',
            5e-4
        )
        self.refine_with_watershed = params.get('refine_with_watershed', False)
        self.watershed_seed_dilation = params.get('watershed_seed_dilation', 0)
        self.max_watershed_markers = params.get('max_watershed_markers', 800)
        self.max_watershed_foreground_pixels = params.get(
            'max_watershed_foreground_pixels',
            150000
        )
        self.component_min_mean_intensity = params.get(
            'component_min_mean_intensity',
            0.0
        )
        self.component_min_integrated_intensity = params.get(
            'component_min_integrated_intensity',
            0.0
        )
        
        # 形态学操作配置
        self.morphology_kernel_size = params.get('morphology_kernel_size', 3)
        self.apply_opening = params.get('apply_opening', True)
        self.apply_closing = params.get('apply_closing', True)
        
        # 主要方法和备选方法
        self.primary_method = config.get('primary_method', 'cellpose')
        self.fallback_method = config.get('fallback_method', 'log')
        self.last_used_method = None
        self._last_log_variant = 'log'
        
        # 初始化Cellpose模型
        self.cellpose_model = None
        if CELLPOSE_AVAILABLE and self.primary_method == 'cellpose':
            try:
                if hasattr(models, 'Cellpose'):
                    self.cellpose_model = models.Cellpose(
                        gpu=self.use_gpu,
                        model_type=self.cellpose_model_type
                    )
                elif hasattr(models, 'CellposeModel'):
                    self.cellpose_model = models.CellposeModel(
                        gpu=self.use_gpu,
                        model_type=self.cellpose_model_type
                    )
                else:
                    raise RuntimeError('No compatible Cellpose model class found')
            except Exception as e:
                print(f"Warning: Failed to initialize Cellpose model: {e}")
                print("Falling back to LoG detection.")
                
    def segment(self, image: np.ndarray) -> np.ndarray:
        """
        执行离散型细胞器分割
        
        分割流程:
        1. 尝试使用主要方法（Cellpose或LoG）
        2. 如果主要方法失败，使用备选方法
        3. 应用阈值分割
        4. 连通域分析和后处理
        
        Args:
            image: 输入图像，形状为 (H, W) 或 (H, W, C)
            
        Returns:
            分割掩码，形状为 (H, W)，值为0（背景）或正整数（不同实例）
        """
        if not self.validate_input(image):
            raise ValueError("Invalid input image")
        
        # 确保图像是2D灰度图像
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        
        # 归一化图像到0-1范围
        image_normalized = self._normalize_image(image)
        detection_image = self._prepare_detection_image(image_normalized)

        if image_normalized.max() <= 0 or detection_image.max() <= 0:
            self.last_used_method = 'empty'
            return np.zeros(image_normalized.shape, dtype=np.uint16)

        nonzero_pixels = int(np.count_nonzero(detection_image > 0))
        if nonzero_pixels == 0:
            self.last_used_method = 'empty'
            return np.zeros(image_normalized.shape, dtype=np.uint16)
        
        used_method = self.primary_method
        try:
            # 尝试主要分割方法
            if self.primary_method == 'cellpose' and self.cellpose_model is not None:
                if nonzero_pixels < self.min_foreground_pixels_for_cellpose:
                    mask = self._segment_with_log(detection_image)
                    used_method = self._last_log_variant
                else:
                    mask = self._segment_with_cellpose(detection_image)
                    if self.fallback_method == 'log':
                        mask, used_method = self._maybe_fallback_from_cellpose(
                            detection_image,
                            cellpose_mask=mask
                        )
                if mask.max() == 0 and self.fallback_method == 'log':
                    mask = self._segment_with_log(detection_image)
                    used_method = self._last_log_variant
            elif self.primary_method == 'log':
                mask = self._segment_with_log(detection_image)
                used_method = self._last_log_variant
            else:
                # 如果主要方法不可用，直接使用备选方法
                mask = self._segment_with_fallback(detection_image)
                used_method = self.fallback_method or 'fallback'
                
        except Exception as e:
            print(f"Primary method failed: {e}. Using fallback method.")
            mask = self._segment_with_fallback(detection_image)
            used_method = self.fallback_method or 'fallback'
        
        # 阈值细化只保留给手工检测器。对 Cellpose 的实例掩码再做阈值，
        # 往往会把结果打散成噪声二值图。
        if used_method != 'cellpose':
            mask = self._apply_threshold_segmentation(detection_image, mask)
        
        # 连通域分析和后处理
        mask = self._postprocess_mask(mask)
        mask = self._filter_by_intensity(mask, image_normalized)
        self.last_used_method = used_method
        
        return mask

    def _prepare_detection_image(self, image: np.ndarray) -> np.ndarray:
        """在检测前做轻量背景扣除和斑点增强。"""
        prepared = image.astype(np.float32, copy=True)

        if self.background_subtraction:
            background = filters.gaussian(
                prepared,
                sigma=max(0.1, float(self.background_sigma)),
                preserve_range=True,
            )
            prepared = np.clip(prepared - background, 0.0, None)

        if self.white_tophat_radius and self.white_tophat_radius > 0:
            footprint = morphology.disk(int(self.white_tophat_radius))
            prepared = morphology.white_tophat(prepared, footprint)

        if self.detection_floor_quantile and self.detection_floor_quantile > 0:
            floor = float(np.quantile(prepared, self.detection_floor_quantile))
            prepared = np.clip(prepared - floor, 0.0, None)

        prepared = prepared.astype(np.float32, copy=False)
        max_val = float(prepared.max())
        if max_val > 0:
            prepared /= max_val
        return prepared
    
    def _normalize_image(self, image: np.ndarray) -> np.ndarray:
        """归一化图像到0-1范围"""
        if image.dtype == np.uint8:
            return image.astype(np.float32) / 255.0
        elif image.dtype == np.uint16:
            return image.astype(np.float32) / 65535.0
        else:
            # 已经是浮点数，进行min-max归一化
            img_min, img_max = image.min(), image.max()
            if img_max > img_min:
                return (image - img_min) / (img_max - img_min)
            else:
                return image
    
    def _segment_with_cellpose(self, image: np.ndarray) -> np.ndarray:
        """??Cellpose????"""
        if self.cellpose_model is None:
            raise RuntimeError("Cellpose model not available")

        # Cellpose??0-255?????
        image_uint8 = (image * 255).astype(np.uint8)

        # ????
        result = self.cellpose_model.eval(
            image_uint8,
            diameter=self.cellpose_diameter,
            channels=[0, 0]  # ????
        )

        if len(result) == 4:
            masks, flows, styles, diams = result
        elif len(result) == 3:
            masks, flows, styles = result
            diams = None
        else:
            raise RuntimeError(f"Unexpected Cellpose eval output length: {len(result)}")

        return masks.astype(np.uint16)
    
    def _segment_with_log(self, image: np.ndarray) -> np.ndarray:
        """使用LoG检测器进行分割"""
        if self.fast_blob_mode:
            self._last_log_variant = 'log-fast'
            return self._segment_with_fast_peaks(image)

        if (
            not self.force_exact_log
            and image.size > max(1, int(self.fast_blob_max_pixels))
        ):
            self._last_log_variant = 'log-fast'
            return self._segment_with_fast_peaks(image)

        self._last_log_variant = 'log'

        # 使用LoG检测斑点
        blobs = blob_log(
            image,
            min_sigma=self.log_sigma_min,
            max_sigma=self.log_sigma_max,
            num_sigma=self.log_num_sigma,
            threshold=self.log_threshold
        )
        
        # 创建分割掩码
        mask = np.zeros(image.shape, dtype=np.uint16)
        
        if len(blobs) > 0:
            for i, blob in enumerate(blobs):
                y, x, r = blob
                # 创建圆形区域
                rr, cc = np.ogrid[:image.shape[0], :image.shape[1]]
                circle_mask = (rr - y) ** 2 + (cc - x) ** 2 <= r ** 2
                mask[circle_mask] = i + 1
        
        return mask

    def _segment_with_fast_peaks(self, image: np.ndarray) -> np.ndarray:
        """使用平滑 + 局部极大值实现更快的离散斑点检测。"""
        smoothed = filters.gaussian(
            image,
            sigma=max(0.1, float(self.peak_sigma)),
            preserve_range=True,
        )
        threshold_abs = max(float(self.log_threshold), float(self.peak_threshold_abs))
        peaks = peak_local_max(
            smoothed,
            min_distance=max(1, int(self.peak_min_distance)),
            threshold_abs=threshold_abs,
            threshold_rel=float(self.peak_threshold_rel),
            exclude_border=False,
            num_peaks=max(1, int(self.peak_max_peaks)),
        )

        mask = np.zeros(image.shape, dtype=np.uint16)
        radius = max(1, int(self.peak_radius))
        if len(peaks) == 0:
            return mask

        rr, cc = np.ogrid[:image.shape[0], :image.shape[1]]
        for i, (y, x) in enumerate(peaks, start=1):
            circle_mask = (rr - y) ** 2 + (cc - x) ** 2 <= radius ** 2
            mask[circle_mask] = i

        return mask
    
    def _segment_with_fallback(self, image: np.ndarray) -> np.ndarray:
        """使用备选方法进行分割"""
        if self.fallback_method == 'log':
            return self._segment_with_log(image)
        elif self.fallback_method == 'cellpose' and self.cellpose_model is not None:
            return self._segment_with_cellpose(image)
        else:
            # 最后的备选：简单阈值分割
            return self._simple_threshold_segmentation(image)

    def _maybe_fallback_from_cellpose(
        self,
        image: np.ndarray,
        cellpose_mask: np.ndarray
    ) -> Tuple[np.ndarray, str]:
        """
        对 Cellpose 结果做最小质量检查，明显漏检时回退到 LoG。

        当前离散通道的 latent 仍有一定串扰。Cellpose 有时不会完全失败，
        但会把整张图只切成极少数对象；这种情况下不能仅靠 `mask.max() == 0`
        来触发回退。
        """
        cellpose_count = int(cellpose_mask.max())
        cellpose_coverage = float(np.mean(cellpose_mask > 0))

        if (
            cellpose_count >= self.min_objects_count_for_cellpose
            and cellpose_coverage >= self.min_mask_coverage_ratio_for_cellpose
        ):
            return cellpose_mask, 'cellpose'

        log_mask = self._segment_with_log(image)
        log_count = int(log_mask.max())
        log_coverage = float(np.mean(log_mask > 0))

        if log_count > cellpose_count and log_coverage >= cellpose_coverage:
            return log_mask, self._last_log_variant

        if log_count >= self.min_objects_count_for_cellpose and cellpose_count < self.min_objects_count_for_cellpose:
            return log_mask, self._last_log_variant

        if log_coverage >= self.min_mask_coverage_ratio_for_cellpose and cellpose_coverage < self.min_mask_coverage_ratio_for_cellpose:
            return log_mask, self._last_log_variant

        return cellpose_mask, 'cellpose'
    
    def _simple_threshold_segmentation(self, image: np.ndarray) -> np.ndarray:
        """简单阈值分割作为最后备选"""
        # 应用阈值
        if self.manual_threshold is not None:
            threshold = self.manual_threshold
        else:
            threshold = filters.threshold_otsu(image)
        
        binary_mask = image > threshold
        
        # 标记连通域
        return ImageUtils.label_binary_mask(binary_mask, connectivity=self.connectivity)
    
    def _apply_threshold_segmentation(self, image: np.ndarray, initial_mask: np.ndarray) -> np.ndarray:
        """应用阈值分割进一步优化分割结果"""
        if initial_mask.max() == 0:
            # 如果初始掩码为空，直接进行阈值分割
            return self._simple_threshold_segmentation(image)
        
        # 计算阈值
        if self.manual_threshold is not None:
            threshold = self.manual_threshold
        else:
            # 只在有分割区域的地方计算阈值
            foreground_pixels = image[initial_mask > 0]
            if len(foreground_pixels) > 0:
                threshold = filters.threshold_otsu(foreground_pixels)
            else:
                threshold = filters.threshold_otsu(image)
        
        # 应用阈值到原始图像
        binary_mask = image > threshold
        
        # 与初始掩码结合
        combined_mask = np.logical_and(binary_mask, initial_mask > 0)

        if self.refine_with_watershed:
            watershed_mask = self._refine_with_seeded_watershed(combined_mask, initial_mask)
            if watershed_mask.max() > 0:
                return watershed_mask

        # 重新标记连通域
        return ImageUtils.label_binary_mask(combined_mask, connectivity=self.connectivity)
    
    def _postprocess_mask(self, mask: np.ndarray) -> np.ndarray:
        """后处理分割掩码"""
        if mask.max() == 0:
            return mask

        # 对带标签的实例图直接做灰度形态学，会把标签值当成灰度，
        # 导致小目标被擦掉或实例边界被意外合并。这里先转成前景二值图，
        # 完成开闭运算后再重新连通域标记。
        binary_mask = mask > 0

        if self.apply_opening:
            kernel = morphology.disk(self.morphology_kernel_size)
            binary_mask = morphology.opening(binary_mask, kernel)

        if self.apply_closing:
            kernel = morphology.disk(self.morphology_kernel_size)
            binary_mask = morphology.closing(binary_mask, kernel)

        relabeled_mask = ImageUtils.label_binary_mask(binary_mask, connectivity=self.connectivity)
        relabeled_mask = self._filter_by_size(relabeled_mask)
        relabeled_mask = self._relabel_mask(relabeled_mask)

        return relabeled_mask

    def _refine_with_seeded_watershed(self,
                                      foreground_mask: np.ndarray,
                                      seed_mask: np.ndarray) -> np.ndarray:
        """Use detected seed instances to split touching discrete blobs."""
        if np.max(seed_mask) == 0 or not np.any(foreground_mask):
            return np.zeros_like(seed_mask, dtype=np.uint16)

        foreground_pixels = int(np.count_nonzero(foreground_mask))
        if foreground_pixels > self.max_watershed_foreground_pixels:
            return np.zeros_like(seed_mask, dtype=np.uint16)

        markers = self._relabel_mask(seed_mask.astype(np.uint16))
        marker_count = int(np.max(markers))
        if marker_count > self.max_watershed_markers:
            return np.zeros_like(seed_mask, dtype=np.uint16)

        if self.watershed_seed_dilation > 0:
            expanded_markers = np.zeros_like(markers, dtype=np.uint16)
            kernel = morphology.disk(self.watershed_seed_dilation)
            for label_id in np.unique(markers):
                if label_id <= 0:
                    continue
                region = morphology.binary_dilation(markers == label_id, kernel)
                expanded_markers[region] = label_id
            markers = expanded_markers

        markers = self._relabel_mask(markers)
        if np.max(markers) == 0:
            return np.zeros_like(seed_mask, dtype=np.uint16)

        distance = ndimage.distance_transform_edt(foreground_mask)
        watershed_mask = segmentation.watershed(
            -distance,
            markers=markers,
            mask=foreground_mask
        )
        return watershed_mask.astype(np.uint16)
    
    def _filter_by_size(self, mask: np.ndarray) -> np.ndarray:
        """根据面积过滤连通域"""
        if mask.max() == 0:
            return mask
        
        # 获取区域属性
        regions = measure.regionprops(mask)
        
        # 创建新掩码
        filtered_mask = np.zeros_like(mask)
        
        for region in regions:
            if self.min_area <= region.area <= self.max_area:
                # 保留符合尺寸要求的区域
                coords = region.coords
                filtered_mask[coords[:, 0], coords[:, 1]] = region.label
        
        return filtered_mask

    def _filter_by_intensity(self, mask: np.ndarray, image: np.ndarray) -> np.ndarray:
        """Remove dim components after geometric cleanup."""
        if mask.max() == 0:
            return mask

        if (
            self.component_min_mean_intensity <= 0
            and self.component_min_integrated_intensity <= 0
        ):
            return mask

        filtered_mask = np.zeros_like(mask)
        next_label = 1
        for region in measure.regionprops(mask, intensity_image=image):
            mean_intensity = float(region.mean_intensity)
            integrated_intensity = mean_intensity * float(region.area)
            if mean_intensity < self.component_min_mean_intensity:
                continue
            if integrated_intensity < self.component_min_integrated_intensity:
                continue
            coords = region.coords
            filtered_mask[coords[:, 0], coords[:, 1]] = next_label
            next_label += 1

        return filtered_mask
    
    def _relabel_mask(self, mask: np.ndarray) -> np.ndarray:
        """重新标记掩码以确保连续的标签"""
        if mask.max() == 0:
            return mask
        
        # 获取所有唯一标签（除了背景0）
        unique_labels = np.unique(mask)
        unique_labels = unique_labels[unique_labels > 0]
        
        # 创建新掩码
        relabeled_mask = np.zeros_like(mask)
        
        for new_label, old_label in enumerate(unique_labels, 1):
            relabeled_mask[mask == old_label] = new_label
        
        return relabeled_mask
    
    def get_required_preprocessing(self) -> List[str]:
        """获取所需的预处理步骤"""
        return ['denoising', 'enhancement']
    
    def get_segmentation_info(self) -> Dict[str, Any]:
        """获取分割器信息"""
        return {
            'strategy_type': 'discrete',
            'primary_method': self.primary_method,
            'fallback_method': self.fallback_method,
            'cellpose_available': CELLPOSE_AVAILABLE,
            'cellpose_model_type': self.cellpose_model_type,
            'cellpose_diameter': self.cellpose_diameter,
            'log_parameters': {
                'sigma_min': self.log_sigma_min,
                'sigma_max': self.log_sigma_max,
                'num_sigma': self.log_num_sigma,
                'threshold': self.log_threshold,
                'fast_blob_mode': self.fast_blob_mode,
                'force_exact_log': self.force_exact_log,
                'fast_blob_max_pixels': self.fast_blob_max_pixels,
                'peak_sigma': self.peak_sigma,
                'peak_min_distance': self.peak_min_distance,
                'peak_threshold_abs': self.peak_threshold_abs,
                'peak_threshold_rel': self.peak_threshold_rel,
                'peak_max_peaks': self.peak_max_peaks,
                'peak_radius': self.peak_radius,
                'background_subtraction': self.background_subtraction,
                'background_sigma': self.background_sigma,
                'white_tophat_radius': self.white_tophat_radius,
                'detection_floor_quantile': self.detection_floor_quantile,
            },
            'postprocessing': {
                'min_area': self.min_area,
                'max_area': self.max_area,
                'morphology_kernel_size': self.morphology_kernel_size,
                'min_foreground_pixels_for_cellpose': self.min_foreground_pixels_for_cellpose,
                'min_objects_count_for_cellpose': self.min_objects_count_for_cellpose,
                'min_mask_coverage_ratio_for_cellpose': self.min_mask_coverage_ratio_for_cellpose,
                'refine_with_watershed': self.refine_with_watershed,
                'watershed_seed_dilation': self.watershed_seed_dilation,
                'max_watershed_markers': self.max_watershed_markers,
                'max_watershed_foreground_pixels': self.max_watershed_foreground_pixels,
                'component_min_mean_intensity': self.component_min_mean_intensity,
                'component_min_integrated_intensity': self.component_min_integrated_intensity
            }
        }
