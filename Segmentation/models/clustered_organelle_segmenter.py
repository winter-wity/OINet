"""
团块型细胞器分割器

用于分割高尔基体、部分核结构等团块型细胞器。
采用阈值分割和形态学操作作为主要方法，U-Net作为备选方法。
"""

from typing import List, Dict, Any, Optional, Tuple
import numpy as np
import cv2
from scipy import ndimage
from skimage import filters, measure, morphology, segmentation
from .segmentation_strategy import SegmentationStrategy
from ..utils.image_utils import ImageUtils

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from .continuous_organelle_segmenter import SimpleUNet
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("Warning: PyTorch not available. Using threshold-only methods for clustered segmentation.")


class ClusteredOrganelleSegmenter(SegmentationStrategy):
    """团块型细胞器分割器"""
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化团块型分割器
        
        Args:
            config: 分割配置参数
        """
        super().__init__(config)
        
        # 获取配置参数
        params = config.get('parameters', {})
        
        # 阈值分割配置
        self.threshold_method = params.get('threshold_method', 'otsu')
        self.manual_threshold = params.get('manual_threshold', None)
        self.adaptive_block_size = params.get('adaptive_block_size', 11)
        self.adaptive_c = params.get('adaptive_c', 2)
        
        # 形态学操作配置
        self.morphology_kernel_size = params.get('morphology_kernel_size', 5)
        self.opening_iterations = params.get('opening_iterations', 1)
        self.closing_iterations = params.get('closing_iterations', 2)
        self.apply_opening = params.get('apply_opening', True)
        self.apply_closing = params.get('apply_closing', True)
        
        # 连通域分析配置
        self.min_area = params.get('min_area', 100)
        self.max_area = params.get('max_area', 50000)
        self.connectivity = params.get('connectivity', 8)
        self.max_objects = params.get('max_objects', None)
        self.border_margin = params.get('border_margin', 0)
        self.min_component_mean_intensity = params.get('min_component_mean_intensity', 0.0)
        self.min_component_integrated_intensity = params.get('min_component_integrated_intensity', 0.0)
        
        # U-Net备选方法配置
        self.unet_model_path = ImageUtils.resolve_optional_path(params.get('unet_model_path', None))
        self.unet_threshold = params.get('unet_threshold', 0.5)
        self.use_gpu = params.get('use_gpu', False)
        
        # 质量评估配置
        self.quality_threshold = params.get('quality_threshold', 0.3)  # 用于判断是否启用备选方法
        self.min_objects_count = params.get('min_objects_count', 1)
        
        # 主要方法和备选方法
        self.primary_method = config.get('primary_method', 'threshold')
        self.fallback_method = config.get('fallback_method', 'unet')
        self.last_used_method = None
        
        # 初始化U-Net模型（备选方法）
        self.unet_model = None
        self.device = None
        
        if TORCH_AVAILABLE and self.fallback_method == 'unet':
            self.device = torch.device('cuda' if self.use_gpu and torch.cuda.is_available() else 'cpu')
            
            if self.unet_model_path and self.unet_model_path.exists():
                try:
                    self.unet_model = SimpleUNet()
                    self.unet_model.load_state_dict(torch.load(self.unet_model_path, map_location=self.device))
                    self.unet_model.to(self.device)
                    self.unet_model.eval()
                except Exception as e:
                    print(f"Warning: Failed to load U-Net model: {e}")
            else:
                print("Warning: No trained fallback U-Net found. Using threshold-only segmentation.")
        
    def segment(self, image: np.ndarray) -> np.ndarray:
        """
        执行团块型细胞器分割
        
        分割流程:
        1. 尝试阈值分割 + 形态学操作
        2. 评估分割质量
        3. 如果质量不佳，使用U-Net备选方法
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
        
        # 尝试主要方法（阈值分割）
        try:
            mask = self._segment_with_threshold(image_normalized)
            self.last_used_method = self.threshold_method or 'threshold'
            
            # 评估分割质量
            quality_score = self._evaluate_segmentation_quality(image_normalized, mask)
            
            # 如果质量不佳且有备选方法，使用备选方法
            if quality_score < self.quality_threshold and self.fallback_method == 'unet':
                print(f"Primary method quality score: {quality_score:.3f}. Using fallback method.")
                mask = self._segment_with_unet(image_normalized)
                self.last_used_method = 'unet'
                
        except Exception as e:
            print(f"Primary method failed: {e}. Using fallback method.")
            if self.fallback_method == 'unet':
                mask = self._segment_with_unet(image_normalized)
                self.last_used_method = 'unet'
            else:
                # 使用简化的阈值方法
                mask = self._simple_threshold_segmentation(image_normalized)
                self.last_used_method = 'threshold'
        
        # 后处理
        mask = self._postprocess_mask(mask)
        mask = self._filter_by_intensity_and_rank(mask, image_normalized)
        
        return mask
    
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
    
    def _segment_with_threshold(self, image: np.ndarray) -> np.ndarray:
        """使用阈值分割和形态学操作进行分割"""
        # 应用阈值
        if self.manual_threshold is not None:
            threshold = self.manual_threshold
            binary_mask = image > threshold
        elif self.threshold_method == 'otsu':
            threshold = filters.threshold_otsu(image)
            binary_mask = image > threshold
        elif self.threshold_method == 'adaptive':
            # 转换为uint8用于OpenCV
            image_uint8 = (image * 255).astype(np.uint8)
            binary_mask = cv2.adaptiveThreshold(
                image_uint8, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                cv2.THRESH_BINARY, self.adaptive_block_size, self.adaptive_c
            )
            binary_mask = binary_mask > 0
        elif self.threshold_method == 'triangle':
            threshold = filters.threshold_triangle(image)
            binary_mask = image > threshold
        else:
            # 默认使用Otsu
            threshold = filters.threshold_otsu(image)
            binary_mask = image > threshold
        
        # 应用形态学操作
        binary_mask = self._apply_morphology_operations(binary_mask)
        
        # 标记连通域
        return ImageUtils.label_binary_mask(binary_mask, connectivity=self.connectivity)
    
    def _apply_morphology_operations(self, binary_mask: np.ndarray) -> np.ndarray:
        """应用形态学操作"""
        kernel = morphology.disk(self.morphology_kernel_size)
        
        # 开运算：去除小噪声
        if self.apply_opening:
            for _ in range(self.opening_iterations):
                binary_mask = morphology.opening(binary_mask, kernel)
        
        # 闭运算：填充空洞
        if self.apply_closing:
            for _ in range(self.closing_iterations):
                binary_mask = morphology.closing(binary_mask, kernel)
        
        return binary_mask
    
    def _segment_with_unet(self, image: np.ndarray) -> np.ndarray:
        """使用U-Net进行分割（备选方法）"""
        if not TORCH_AVAILABLE or self.unet_model is None:
            print("U-Net not available, using simple threshold segmentation.")
            return self._simple_threshold_segmentation(image)
        
        try:
            padded_image, original_shape = ImageUtils.pad_to_multiple(image, multiple=8)

            # 准备输入张量
            input_tensor = torch.from_numpy(padded_image).float().unsqueeze(0).unsqueeze(0).to(self.device)
            
            # 执行推理
            with torch.no_grad():
                output = self.unet_model(input_tensor)
                probability_map = output.squeeze().cpu().numpy()

            probability_map = ImageUtils.crop_to_shape(probability_map, original_shape)
            
            # 应用阈值
            binary_mask = probability_map > self.unet_threshold
            
            # 应用形态学操作
            binary_mask = self._apply_morphology_operations(binary_mask)
            
            # 标记连通域
            return ImageUtils.label_binary_mask(binary_mask, connectivity=self.connectivity)
            
        except Exception as e:
            print(f"U-Net segmentation failed: {e}. Using simple threshold.")
            return self._simple_threshold_segmentation(image)
    
    def _simple_threshold_segmentation(self, image: np.ndarray) -> np.ndarray:
        """简单阈值分割作为最后备选"""
        threshold = filters.threshold_otsu(image)
        binary_mask = image > threshold
        
        # 简单的形态学操作
        kernel = morphology.disk(3)
        binary_mask = morphology.opening(binary_mask, kernel)
        binary_mask = morphology.closing(binary_mask, kernel)
        
        # 标记连通域
        return ImageUtils.label_binary_mask(binary_mask, connectivity=self.connectivity)
    
    def _evaluate_segmentation_quality(self, image: np.ndarray, mask: np.ndarray) -> float:
        """
        评估分割质量
        
        Args:
            image: 原始图像
            mask: 分割掩码
            
        Returns:
            质量分数 (0-1)，越高越好
        """
        if mask.max() == 0:
            return 0.0
        
        # 计算多个质量指标
        scores = []
        
        # 1. 对象数量合理性
        num_objects = len(np.unique(mask)) - 1  # 减去背景
        if num_objects >= self.min_objects_count:
            object_score = min(1.0, num_objects / 10.0)  # 假设理想数量为10
        else:
            object_score = 0.0
        scores.append(object_score)
        
        # 2. 面积分布合理性
        if num_objects > 0:
            regions = measure.regionprops(mask)
            areas = [region.area for region in regions]
            
            # 检查面积是否在合理范围内
            valid_areas = [area for area in areas if self.min_area <= area <= self.max_area]
            area_score = len(valid_areas) / len(areas) if areas else 0.0
        else:
            area_score = 0.0
        scores.append(area_score)
        
        # 3. 对比度质量
        binary_mask = mask > 0
        if np.any(binary_mask):
            foreground_mean = np.mean(image[binary_mask])
            background_mean = np.mean(image[~binary_mask])
            contrast_score = abs(foreground_mean - background_mean)
        else:
            contrast_score = 0.0
        scores.append(contrast_score)
        
        # 综合评分
        return np.mean(scores)
    
    def _postprocess_mask(self, mask: np.ndarray) -> np.ndarray:
        """后处理分割掩码"""
        if mask.max() == 0:
            return mask
        
        # 尺寸过滤
        mask = self._filter_by_size(mask)
        
        # 重新标记以确保连续的标签
        mask = self._relabel_mask(mask)
        
        return mask
    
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

    def _filter_by_intensity_and_rank(self, mask: np.ndarray, image: np.ndarray) -> np.ndarray:
        """Keep the strongest Golgi-like connected components and drop weak speckles."""
        if mask.max() == 0:
            return mask

        regions = measure.regionprops(mask, intensity_image=image)
        candidates = []
        for region in regions:
            min_row, min_col, max_row, max_col = region.bbox
            height, width = mask.shape
            border_margin = int(self.border_margin)
            touches_border = (
                min_row < border_margin
                or min_col < border_margin
                or max_row > height - border_margin
                or max_col > width - border_margin
            )
            if border_margin > 0 and touches_border:
                continue

            mean_intensity = float(region.mean_intensity)
            integrated_intensity = mean_intensity * float(region.area)
            if mean_intensity < self.min_component_mean_intensity:
                continue
            if integrated_intensity < self.min_component_integrated_intensity:
                continue
            candidates.append((integrated_intensity, region.label))

        if not candidates:
            return np.zeros_like(mask)

        candidates.sort(reverse=True)
        if self.max_objects is not None and int(self.max_objects) > 0:
            candidates = candidates[:int(self.max_objects)]

        kept_labels = {label for _, label in candidates}
        filtered_mask = np.zeros_like(mask)
        for old_label in kept_labels:
            filtered_mask[mask == old_label] = old_label

        return self._relabel_mask(filtered_mask)
    
    def get_required_preprocessing(self) -> List[str]:
        """获取所需的预处理步骤"""
        return ['denoising', 'enhancement']
    
    def get_segmentation_info(self) -> Dict[str, Any]:
        """获取分割器信息"""
        return {
            'strategy_type': 'clustered',
            'primary_method': self.primary_method,
            'fallback_method': self.fallback_method,
            'threshold_method': self.threshold_method,
            'torch_available': TORCH_AVAILABLE,
            'unet_model_loaded': self.unet_model is not None,
            'device': str(self.device) if self.device else None,
            'quality_threshold': self.quality_threshold,
            'morphology_params': {
                'kernel_size': self.morphology_kernel_size,
                'opening_iterations': self.opening_iterations,
                'closing_iterations': self.closing_iterations
            },
            'size_filter': {
                'min_area': self.min_area,
                'max_area': self.max_area
            }
        }
