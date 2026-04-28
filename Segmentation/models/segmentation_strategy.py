"""
分割策略抽象基类

定义所有分割算法的通用接口。
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Any
import numpy as np


class SegmentationStrategy(ABC):
    """分割策略抽象基类"""
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化分割策略
        
        Args:
            config: 分割策略配置参数
        """
        self.config = config
        
    @abstractmethod
    def segment(self, image: np.ndarray) -> np.ndarray:
        """
        执行分割操作
        
        Args:
            image: 输入图像，形状为 (H, W) 或 (H, W, C)
            
        Returns:
            分割掩码，形状为 (H, W)，值为0（背景）或正整数（不同实例）
        """
        pass
    
    @abstractmethod
    def get_required_preprocessing(self) -> List[str]:
        """
        获取所需的预处理步骤
        
        Returns:
            预处理步骤列表，如 ['denoising', 'enhancement']
        """
        pass
    
    def validate_input(self, image: np.ndarray) -> bool:
        """
        验证输入图像的有效性
        
        Args:
            image: 输入图像
            
        Returns:
            是否有效
        """
        if image is None or image.size == 0:
            return False
            
        if len(image.shape) not in [2, 3]:
            return False
            
        if image.dtype not in [np.uint8, np.uint16, np.float32, np.float64]:
            return False
            
        return True
    
    def get_strategy_type(self) -> str:
        """
        获取策略类型
        
        Returns:
            策略类型字符串
        """
        return self.__class__.__name__.lower().replace('organellesegmenter', '')