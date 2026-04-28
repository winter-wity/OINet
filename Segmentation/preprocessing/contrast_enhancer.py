"""
对比度增强器

提供多种对比度增强方法。
"""

from typing import Dict, Any
import numpy as np
import cv2
from skimage import exposure


class ContrastEnhancer:
    """对比度增强器类"""
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化增强器
        
        Args:
            config: 增强配置参数
        """
        self.config = config
        self.method = config.get('method', 'clahe')
        
    def enhance(self, image: np.ndarray, method: str = None) -> np.ndarray:
        """
        对图像进行对比度增强
        
        Args:
            image: 输入图像
            method: 增强方法，如果为None则使用配置中的方法
            
        Returns:
            增强后的图像
        """
        if method is None:
            method = self.method
            
        if method == 'clahe':
            return self._clahe_enhance(image)
        elif method == 'histogram_equalization':
            return self._histogram_equalization(image)
        elif method == 'adaptive_histogram':
            return self._adaptive_histogram_enhance(image)
        elif method == 'gamma_correction':
            return self._gamma_correction(image)
        elif method == 'none':
            return image.copy()
        else:
            raise ValueError(f"Unknown enhancement method: {method}")
    
    def _clahe_enhance(self, image: np.ndarray) -> np.ndarray:
        """CLAHE对比度限制自适应直方图均衡化"""
        clip_limit = self.config.get('clahe_clip_limit', 2.0)
        tile_grid_size = self.config.get('clahe_tile_grid_size', (8, 8))
        
        # 确保图像是uint8格式
        if image.dtype != np.uint8:
            image_uint8 = ((image - image.min()) / 
                          (image.max() - image.min()) * 255).astype(np.uint8)
        else:
            image_uint8 = image
            
        clahe = cv2.createCLAHE(clipLimit=clip_limit, 
                               tileGridSize=tile_grid_size)
        enhanced = clahe.apply(image_uint8)
        
        # 转换回原始数据类型
        if image.dtype != np.uint8:
            enhanced = enhanced.astype(image.dtype)
            
        return enhanced
    
    def _histogram_equalization(self, image: np.ndarray) -> np.ndarray:
        """直方图均衡化"""
        return exposure.equalize_hist(image)
    
    def _adaptive_histogram_enhance(self, image: np.ndarray) -> np.ndarray:
        """自适应直方图增强"""
        return exposure.equalize_adapthist(image)
    
    def _gamma_correction(self, image: np.ndarray) -> np.ndarray:
        """伽马校正"""
        gamma = self.config.get('gamma', 1.0)
        return exposure.adjust_gamma(image, gamma)