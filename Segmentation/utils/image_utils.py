"""
图像处理工具函数

提供通用的图像处理和验证功能。
"""

from pathlib import Path
from typing import Optional, Tuple, Union

import cv2
import numpy as np
from skimage import measure, morphology


class ImageUtils:
    """图像处理工具类"""

    @staticmethod
    def normalize_connectivity(connectivity: Optional[int], ndim: int) -> int:
        """
        将习惯性的4/8连通写法规范化为skimage可接受的值。
        """
        if connectivity is None:
            return ndim
        if connectivity <= 1:
            return 1
        return min(int(connectivity), ndim)

    @staticmethod
    def label_binary_mask(binary_mask: np.ndarray,
                          connectivity: int = 8,
                          dtype: np.dtype = np.uint16) -> np.ndarray:
        """对二值掩码执行连通域标记。"""
        connectivity = ImageUtils.normalize_connectivity(connectivity, binary_mask.ndim)
        labeled = measure.label(binary_mask, connectivity=connectivity)
        return labeled.astype(dtype)

    @staticmethod
    def resolve_optional_path(path_value: Optional[Union[str, Path]]) -> Optional[Path]:
        """将配置中的可选路径安全转换为Path对象。"""
        if path_value in (None, "", "null"):
            return None
        return Path(path_value)

    @staticmethod
    def pad_to_multiple(image: np.ndarray,
                        multiple: int = 8,
                        mode: str = 'reflect') -> Tuple[np.ndarray, Tuple[int, int]]:
        """将2D图像填充到给定倍数，便于U-Net稳定推理。"""
        height, width = image.shape[:2]
        target_h = ((height + multiple - 1) // multiple) * multiple
        target_w = ((width + multiple - 1) // multiple) * multiple

        if target_h == height and target_w == width:
            return image, (height, width)

        pad_h = target_h - height
        pad_w = target_w - width
        pad_top = pad_h // 2
        pad_bottom = pad_h - pad_top
        pad_left = pad_w // 2
        pad_right = pad_w - pad_left

        padded = np.pad(
            image,
            ((pad_top, pad_bottom), (pad_left, pad_right)),
            mode=mode
        )
        return padded, (height, width)

    @staticmethod
    def crop_to_shape(image: np.ndarray, shape: Tuple[int, int]) -> np.ndarray:
        """将填充图像裁剪回原始尺寸。"""
        target_h, target_w = shape
        height, width = image.shape[:2]
        start_y = max((height - target_h) // 2, 0)
        start_x = max((width - target_w) // 2, 0)
        return image[start_y:start_y + target_h, start_x:start_x + target_w]
    
    @staticmethod
    def normalize_image(image: np.ndarray, 
                       target_dtype: np.dtype = np.float32) -> np.ndarray:
        """
        归一化图像到指定数据类型
        
        Args:
            image: 输入图像
            target_dtype: 目标数据类型
            
        Returns:
            归一化后的图像
        """
        if image.dtype == target_dtype:
            return image
        
        # 获取图像的最小值和最大值
        img_min = image.min()
        img_max = image.max()
        
        if img_max == img_min:
            return np.zeros_like(image, dtype=target_dtype)
        
        # 归一化到0-1范围
        normalized = (image - img_min) / (img_max - img_min)
        
        # 转换到目标数据类型
        if target_dtype == np.uint8:
            return (normalized * 255).astype(np.uint8)
        elif target_dtype == np.uint16:
            return (normalized * 65535).astype(np.uint16)
        else:
            return normalized.astype(target_dtype)
    
    @staticmethod
    def resize_image(image: np.ndarray, 
                    target_size: Tuple[int, int],
                    interpolation: int = cv2.INTER_LINEAR) -> np.ndarray:
        """
        调整图像尺寸
        
        Args:
            image: 输入图像
            target_size: 目标尺寸 (width, height)
            interpolation: 插值方法
            
        Returns:
            调整尺寸后的图像
        """
        return cv2.resize(image, target_size, interpolation=interpolation)
    
    @staticmethod
    def pad_image(image: np.ndarray, 
                 target_size: Tuple[int, int],
                 mode: str = 'constant',
                 constant_value: float = 0) -> np.ndarray:
        """
        填充图像到目标尺寸
        
        Args:
            image: 输入图像
            target_size: 目标尺寸 (height, width)
            mode: 填充模式
            constant_value: 常数填充值
            
        Returns:
            填充后的图像
        """
        h, w = image.shape[:2]
        target_h, target_w = target_size
        
        if h >= target_h and w >= target_w:
            return image
        
        pad_h = max(0, target_h - h)
        pad_w = max(0, target_w - w)
        
        pad_top = pad_h // 2
        pad_bottom = pad_h - pad_top
        pad_left = pad_w // 2
        pad_right = pad_w - pad_left
        
        if len(image.shape) == 2:
            padding = ((pad_top, pad_bottom), (pad_left, pad_right))
        else:
            padding = ((pad_top, pad_bottom), (pad_left, pad_right), (0, 0))
        
        return np.pad(image, padding, mode=mode, constant_values=constant_value)
    
    @staticmethod
    def crop_image(image: np.ndarray, 
                  bbox: Tuple[int, int, int, int]) -> np.ndarray:
        """
        裁剪图像
        
        Args:
            image: 输入图像
            bbox: 边界框 (x, y, width, height)
            
        Returns:
            裁剪后的图像
        """
        x, y, w, h = bbox
        return image[y:y+h, x:x+w]
    
    @staticmethod
    def get_connected_components(mask: np.ndarray, 
                               connectivity: int = 8,
                               min_size: int = 0) -> Tuple[np.ndarray, int]:
        """
        获取连通域
        
        Args:
            mask: 二值掩码
            connectivity: 连通性
            min_size: 最小连通域尺寸
            
        Returns:
            标记图像和连通域数量
        """
        connectivity = ImageUtils.normalize_connectivity(connectivity, mask.ndim)

        # 使用skimage的label函数
        labeled = measure.label(mask, connectivity=connectivity)
        
        if min_size > 0:
            # 移除小的连通域
            labeled = morphology.remove_small_objects(
                labeled, min_size=min_size
            )
            # 重新标记
            labeled = measure.label(labeled > 0, connectivity=connectivity)
        
        num_components = labeled.max()
        return labeled, num_components
    
    @staticmethod
    def calculate_region_properties(labeled_image: np.ndarray) -> list:
        """
        计算区域属性
        
        Args:
            labeled_image: 标记图像
            
        Returns:
            区域属性列表
        """
        return measure.regionprops(labeled_image)
    
    @staticmethod
    def apply_morphological_operations(mask: np.ndarray,
                                     operation: str,
                                     kernel_size: int = 3,
                                     iterations: int = 1) -> np.ndarray:
        """
        应用形态学操作
        
        Args:
            mask: 输入掩码
            operation: 操作类型 ('opening', 'closing', 'erosion', 'dilation')
            kernel_size: 核大小
            iterations: 迭代次数
            
        Returns:
            处理后的掩码
        """
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (kernel_size, kernel_size)
        )
        
        if operation == 'opening':
            return cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=iterations)
        elif operation == 'closing':
            return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=iterations)
        elif operation == 'erosion':
            return cv2.erode(mask, kernel, iterations=iterations)
        elif operation == 'dilation':
            return cv2.dilate(mask, kernel, iterations=iterations)
        else:
            raise ValueError(f"Unknown morphological operation: {operation}")
    
    @staticmethod
    def validate_image_shape(image: np.ndarray, 
                           expected_dims: int = None,
                           min_size: Tuple[int, int] = None) -> bool:
        """
        验证图像形状
        
        Args:
            image: 输入图像
            expected_dims: 期望的维度数
            min_size: 最小尺寸 (height, width)
            
        Returns:
            是否有效
        """
        if image is None or image.size == 0:
            return False
        
        if expected_dims is not None and len(image.shape) != expected_dims:
            return False
        
        if min_size is not None:
            h, w = image.shape[:2]
            min_h, min_w = min_size
            if h < min_h or w < min_w:
                return False
        
        return True
