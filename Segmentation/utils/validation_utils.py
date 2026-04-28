"""
验证工具函数

提供各种数据验证功能。
"""

import numpy as np
from typing import Dict, Any, List, Union
from pathlib import Path


class ValidationUtils:
    """验证工具类"""
    
    @staticmethod
    def validate_channels(channels: Dict[str, np.ndarray]) -> bool:
        """
        验证细胞器通道数据
        
        Args:
            channels: 通道字典
            
        Returns:
            是否有效
        """
        if not isinstance(channels, dict):
            return False
        
        if len(channels) == 0:
            return False
        
        # 检查每个通道
        reference_shape = None
        for channel_name, image in channels.items():
            if not isinstance(channel_name, str):
                return False
            
            if not ValidationUtils.validate_image(image):
                return False
            
            # 检查所有通道是否具有相同的形状
            if reference_shape is None:
                reference_shape = image.shape
            elif image.shape != reference_shape:
                return False
        
        return True
    
    @staticmethod
    def validate_image(image: np.ndarray) -> bool:
        """
        验证单个图像
        
        Args:
            image: 输入图像
            
        Returns:
            是否有效
        """
        if image is None:
            return False
        
        if not isinstance(image, np.ndarray):
            return False
        
        if image.size == 0:
            return False
        
        if len(image.shape) not in [2, 3]:
            return False
        
        if image.dtype not in [np.uint8, np.uint16, np.float32, np.float64]:
            return False
        
        return True
    
    @staticmethod
    def validate_mask(mask: np.ndarray) -> bool:
        """
        验证分割掩码
        
        Args:
            mask: 分割掩码
            
        Returns:
            是否有效
        """
        if not ValidationUtils.validate_image(mask):
            return False
        
        # 掩码应该是2D的
        if len(mask.shape) != 2:
            return False
        
        # 掩码值应该是非负整数
        if mask.dtype not in [np.uint8, np.uint16, np.uint32, np.int32]:
            return False
        
        if np.any(mask < 0):
            return False
        
        return True
    
    @staticmethod
    def validate_config_dict(config_dict: Dict[str, Any]) -> List[str]:
        """
        验证配置字典
        
        Args:
            config_dict: 配置字典
            
        Returns:
            错误信息列表，空列表表示无错误
        """
        errors = []
        
        # 检查必需的顶级键
        required_keys = ['preprocessing', 'segmentation', 'postprocessing', 
                        'metrics', 'visualization']
        
        for key in required_keys:
            if key not in config_dict:
                errors.append(f"Missing required key: {key}")
        
        # 验证预处理配置
        if 'preprocessing' in config_dict:
            preprocessing = config_dict['preprocessing']
            if not isinstance(preprocessing, dict):
                errors.append("preprocessing must be a dictionary")
            else:
                # 验证去噪配置
                if 'denoising' in preprocessing:
                    denoising = preprocessing['denoising']
                    if not isinstance(denoising, dict):
                        errors.append("preprocessing.denoising must be a dictionary")
                
                # 验证增强配置
                if 'enhancement' in preprocessing:
                    enhancement = preprocessing['enhancement']
                    if not isinstance(enhancement, dict):
                        errors.append("preprocessing.enhancement must be a dictionary")
        
        # 验证分割配置
        if 'segmentation' in config_dict:
            segmentation = config_dict['segmentation']
            if not isinstance(segmentation, dict):
                errors.append("segmentation must be a dictionary")
            else:
                for strategy_name, strategy_config in segmentation.items():
                    if not isinstance(strategy_config, dict):
                        errors.append(f"segmentation.{strategy_name} must be a dictionary")
                        continue
                    
                    # 检查必需字段
                    if 'strategy_type' not in strategy_config:
                        errors.append(f"segmentation.{strategy_name} missing strategy_type")
                    
                    if 'primary_method' not in strategy_config:
                        errors.append(f"segmentation.{strategy_name} missing primary_method")
        
        return errors
    
    @staticmethod
    def validate_file_path(file_path: Union[str, Path], 
                          must_exist: bool = True,
                          expected_extensions: List[str] = None) -> bool:
        """
        验证文件路径
        
        Args:
            file_path: 文件路径
            must_exist: 文件是否必须存在
            expected_extensions: 期望的文件扩展名列表
            
        Returns:
            是否有效
        """
        try:
            path = Path(file_path)
        except (TypeError, ValueError):
            return False
        
        if must_exist and not path.exists():
            return False
        
        if expected_extensions:
            if path.suffix.lower() not in [ext.lower() for ext in expected_extensions]:
                return False
        
        return True
    
    @staticmethod
    def validate_organelle_name(organelle_name: str) -> bool:
        """
        验证细胞器名称
        
        Args:
            organelle_name: 细胞器名称
            
        Returns:
            是否有效
        """
        from ..configs.organelle_mapping import ORGANELLE_TYPE_MAPPING
        
        return organelle_name in ORGANELLE_TYPE_MAPPING
    
    @staticmethod
    def validate_strategy_type(strategy_type: str) -> bool:
        """
        验证策略类型
        
        Args:
            strategy_type: 策略类型
            
        Returns:
            是否有效
        """
        valid_types = ['discrete', 'continuous', 'clustered', 'variable']
        return strategy_type in valid_types
    
    @staticmethod
    def validate_metrics_dict(metrics: Dict[str, Any]) -> List[str]:
        """
        验证指标字典
        
        Args:
            metrics: 指标字典
            
        Returns:
            错误信息列表
        """
        errors = []
        
        if not isinstance(metrics, dict):
            errors.append("metrics must be a dictionary")
            return errors
        
        # 检查基础指标
        if 'count' in metrics:
            if not isinstance(metrics['count'], (int, np.integer)):
                errors.append("count must be an integer")
            elif metrics['count'] < 0:
                errors.append("count must be non-negative")
        
        if 'total_area' in metrics:
            if not isinstance(metrics['total_area'], (int, float, np.number)):
                errors.append("total_area must be a number")
            elif metrics['total_area'] < 0:
                errors.append("total_area must be non-negative")
        
        # 检查列表类型的指标
        list_metrics = ['areas', 'diameters', 'perimeters', 'compactness']
        for metric_name in list_metrics:
            if metric_name in metrics:
                metric_value = metrics[metric_name]
                if not isinstance(metric_value, (list, np.ndarray)):
                    errors.append(f"{metric_name} must be a list or array")
                elif len(metric_value) > 0:
                    if not all(isinstance(x, (int, float, np.number)) for x in metric_value):
                        errors.append(f"{metric_name} must contain only numbers")
        
        return errors