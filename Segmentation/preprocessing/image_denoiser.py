"""
图像去噪器

提供多种图像去噪方法。
"""

from typing import Dict, Any
import numpy as np
import cv2
from scipy import ndimage


class ImageDenoiser:
    """图像去噪器类"""
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化去噪器
        
        Args:
            config: 去噪配置参数
        """
        self.config = config
        self.method = config.get('method', 'gaussian')
        
    def denoise(self, image: np.ndarray, method: str = None) -> np.ndarray:
        """
        对图像进行去噪
        
        Args:
            image: 输入图像
            method: 去噪方法，如果为None则使用配置中的方法
            
        Returns:
            去噪后的图像
        """
        if method is None:
            method = self.method
            
        if method == 'gaussian':
            return self._gaussian_denoise(image)
        elif method == 'bilateral':
            return self._bilateral_denoise(image)
        elif method == 'median':
            return self._median_denoise(image)
        elif method == 'none':
            return image.copy()
        else:
            raise ValueError(f"Unknown denoising method: {method}")
    
    def _gaussian_denoise(self, image: np.ndarray) -> np.ndarray:
        """高斯去噪"""
        sigma = self.config.get('gaussian_sigma', 1.0)
        return ndimage.gaussian_filter(image, sigma=sigma)
    
    def _bilateral_denoise(self, image: np.ndarray) -> np.ndarray:
        """双边滤波去噪"""
        d = self.config.get('bilateral_d', 9)
        sigma_color = self.config.get('bilateral_sigma_color', 75)
        sigma_space = self.config.get('bilateral_sigma_space', 75)
        
        # 确保图像是uint8格式
        if image.dtype != np.uint8:
            image_uint8 = ((image - image.min()) / 
                          (image.max() - image.min()) * 255).astype(np.uint8)
        else:
            image_uint8 = image
            
        denoised = cv2.bilateralFilter(image_uint8, d, sigma_color, sigma_space)
        
        # 转换回原始数据类型
        if image.dtype != np.uint8:
            denoised = denoised.astype(image.dtype)
            
        return denoised
    
    def _median_denoise(self, image: np.ndarray) -> np.ndarray:
        """中值滤波去噪"""
        kernel_size = self.config.get('median_kernel_size', 3)
        return ndimage.median_filter(image, size=kernel_size)