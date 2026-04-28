"""
预处理管道

协调图像去噪和对比度增强等预处理操作。
"""

from typing import Dict, Any
import numpy as np
from .image_denoiser import ImageDenoiser
from .contrast_enhancer import ContrastEnhancer


class PreprocessingPipeline:
    """预处理管道类"""

    DISCRETE_CHANNELS = {"lysosome", "peroxisome", "lipid_droplet"}
    NETWORK_CHANNELS = {"endoplasmic_reticulum", "mitochondria"}
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化预处理管道
        
        Args:
            config: 预处理配置，包含denoising和enhancement参数
        """
        self.config = config
        self.denoiser = ImageDenoiser(config.get('denoising', {}))
        self.enhancer = ContrastEnhancer(config.get('enhancement', {}))
        
    def process(self, channels: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """
        预处理7个细胞器通道
        
        Args:
            channels: 细胞器通道字典，键为通道名，值为图像数组
            
        Returns:
            预处理后的通道字典
        """
        processed_channels = {}
        
        for channel_name, image in channels.items():
            # 验证输入
            if not self._validate_image(image):
                raise ValueError(f"Invalid image for channel {channel_name}")

            if channel_name in self.DISCRETE_CHANNELS or channel_name in self.NETWORK_CHANNELS:
                # 离散型通道更依赖点状/实例边界，直接做增强会把很多
                # 小峰值和噪声一起放大，导致 Cellpose/LoG 不稳定。
                processed_channels[channel_name] = image.copy()
            else:
                # 去噪
                denoised = self.denoiser.denoise(image)
                
                # 对比度增强
                enhanced = self.enhancer.enhance(denoised)
                
                processed_channels[channel_name] = enhanced
            
        return processed_channels
    
    def process_single_channel(self, image: np.ndarray, 
                             steps: list = None) -> np.ndarray:
        """
        处理单个通道
        
        Args:
            image: 输入图像
            steps: 指定的处理步骤列表，如果为None则执行所有步骤
            
        Returns:
            处理后的图像
        """
        if not self._validate_image(image):
            raise ValueError("Invalid input image")
            
        result = image.copy()
        
        if steps is None:
            steps = ['denoising', 'enhancement']
            
        if 'denoising' in steps:
            result = self.denoiser.denoise(result)
            
        if 'enhancement' in steps:
            result = self.enhancer.enhance(result)
            
        return result
    
    def _validate_image(self, image: np.ndarray) -> bool:
        """验证图像有效性"""
        if image is None or image.size == 0:
            return False
            
        if len(image.shape) not in [2, 3]:
            return False
            
        return True
