"""
配置管理器

负责配置文件的加载、保存和验证。
"""

import json
import yaml
from pathlib import Path
from typing import Dict, Any, Union
from .segmentation_config import SegmentationConfig
from .organelle_mapping import ORGANELLE_TYPE_MAPPING


class ConfigManager:
    """配置管理器类"""
    
    @staticmethod
    def load_config(config_path: Union[str, Path]) -> SegmentationConfig:
        """
        从文件加载配置
        
        Args:
            config_path: 配置文件路径，支持JSON和YAML格式
            
        Returns:
            分割配置对象
            
        Raises:
            FileNotFoundError: 配置文件不存在
            ValueError: 配置格式错误
        """
        config_path = Path(config_path)
        
        if not config_path.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")
        
        # 根据文件扩展名选择解析器
        if config_path.suffix.lower() in ['.json']:
            with open(config_path, 'r', encoding='utf-8') as f:
                config_dict = json.load(f)
        elif config_path.suffix.lower() in ['.yaml', '.yml']:
            with open(config_path, 'r', encoding='utf-8') as f:
                config_dict = yaml.safe_load(f)
        else:
            raise ValueError(f"Unsupported config file format: {config_path.suffix}")
        
        # 验证配置
        ConfigManager.validate_config(config_dict)
        
        # 转换为配置对象
        return ConfigManager._dict_to_config(config_dict)
    
    @staticmethod
    def save_config(config: SegmentationConfig, 
                   config_path: Union[str, Path],
                   format: str = 'yaml') -> None:
        """
        保存配置到文件
        
        Args:
            config: 分割配置对象
            config_path: 保存路径
            format: 保存格式，'json' 或 'yaml'
        """
        config_path = Path(config_path)
        config_dict = ConfigManager._config_to_dict(config)
        
        # 确保目录存在
        config_path.parent.mkdir(parents=True, exist_ok=True)
        
        if format.lower() == 'json':
            with open(config_path, 'w', encoding='utf-8') as f:
                json.dump(config_dict, f, indent=2, ensure_ascii=False)
        elif format.lower() in ['yaml', 'yml']:
            with open(config_path, 'w', encoding='utf-8') as f:
                yaml.dump(config_dict, f, default_flow_style=False, 
                         allow_unicode=True, indent=2)
        else:
            raise ValueError(f"Unsupported format: {format}")
    
    @staticmethod
    def validate_config(config_dict: Dict[str, Any]) -> bool:
        """
        验证配置字典的有效性
        
        Args:
            config_dict: 配置字典
            
        Returns:
            是否有效
            
        Raises:
            ValueError: 配置无效时抛出异常
        """
        required_sections = ['preprocessing', 'segmentation', 'postprocessing', 
                           'metrics', 'visualization']
        
        for section in required_sections:
            if section not in config_dict:
                raise ValueError(f"Missing required section: {section}")
        
        # 验证分割策略配置
        segmentation_config = config_dict.get('segmentation', {})
        for strategy_name, strategy_config in segmentation_config.items():
            if 'strategy_type' not in strategy_config:
                raise ValueError(f"Missing strategy_type in {strategy_name}")
            
            if 'primary_method' not in strategy_config:
                raise ValueError(f"Missing primary_method in {strategy_name}")
        
        return True
    
    @staticmethod
    def create_default_config() -> SegmentationConfig:
        """
        创建默认配置
        
        Returns:
            默认分割配置对象
        """
        return SegmentationConfig()
    
    @staticmethod
    def _dict_to_config(config_dict: Dict[str, Any]) -> SegmentationConfig:
        """将字典转换为配置对象"""
        config = SegmentationConfig()
        
        # 更新各个部分的配置
        if 'preprocessing' in config_dict:
            preprocessing_dict = config_dict['preprocessing']
            if 'denoising' in preprocessing_dict:
                config.preprocessing.denoising.update(preprocessing_dict['denoising'])
            if 'enhancement' in preprocessing_dict:
                config.preprocessing.enhancement.update(preprocessing_dict['enhancement'])
        
        # 更新分割策略配置
        if 'segmentation' in config_dict:
            for strategy_name, strategy_dict in config_dict['segmentation'].items():
                from .segmentation_config import SegmentationStrategyConfig
                config.segmentation[strategy_name] = SegmentationStrategyConfig(
                    strategy_type=strategy_dict['strategy_type'],
                    primary_method=strategy_dict['primary_method'],
                    fallback_method=strategy_dict.get('fallback_method'),
                    parameters=strategy_dict.get('parameters', {})
                )

        if 'postprocessing' in config_dict:
            postprocessing_dict = config_dict['postprocessing']
            if 'morphology' in postprocessing_dict:
                config.postprocessing.morphology.update(postprocessing_dict['morphology'])
            if 'connected_components' in postprocessing_dict:
                config.postprocessing.connected_components.update(
                    postprocessing_dict['connected_components']
                )
            if 'size_filter' in postprocessing_dict:
                config.postprocessing.size_filter.update(postprocessing_dict['size_filter'])

        if 'metrics' in config_dict:
            metrics_dict = config_dict['metrics']
            if 'basic_metrics' in metrics_dict:
                config.metrics.basic_metrics.update(metrics_dict['basic_metrics'])
            if 'topology_metrics' in metrics_dict:
                config.metrics.topology_metrics.update(metrics_dict['topology_metrics'])
            if 'shape_metrics' in metrics_dict:
                config.metrics.shape_metrics.update(metrics_dict['shape_metrics'])

        if 'visualization' in config_dict:
            visualization_dict = config_dict['visualization']
            if 'overlay' in visualization_dict:
                config.visualization.overlay.update(visualization_dict['overlay'])
            if 'plotting' in visualization_dict:
                config.visualization.plotting.update(visualization_dict['plotting'])
        
        return config
    
    @staticmethod
    def _config_to_dict(config: SegmentationConfig) -> Dict[str, Any]:
        """将配置对象转换为字典"""
        # 简化实现，实际应该使用dataclasses.asdict()并处理特殊类型
        return {
            'preprocessing': {
                'denoising': config.preprocessing.denoising,
                'enhancement': config.preprocessing.enhancement
            },
            'segmentation': {
                name: {
                    'strategy_type': strategy.strategy_type,
                    'primary_method': strategy.primary_method,
                    'fallback_method': strategy.fallback_method,
                    'parameters': strategy.parameters
                }
                for name, strategy in config.segmentation.items()
            },
            'postprocessing': {
                'morphology': config.postprocessing.morphology,
                'connected_components': config.postprocessing.connected_components,
                'size_filter': config.postprocessing.size_filter
            },
            'metrics': {
                'basic_metrics': config.metrics.basic_metrics,
                'topology_metrics': config.metrics.topology_metrics,
                'shape_metrics': config.metrics.shape_metrics
            },
            'visualization': {
                'overlay': config.visualization.overlay,
                'plotting': config.visualization.plotting
            }
        }
