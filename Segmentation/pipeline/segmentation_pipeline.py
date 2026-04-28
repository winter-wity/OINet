"""
细胞器分割主管道

协调所有模块完成完整的分割流程。
"""

from dataclasses import asdict, is_dataclass
from typing import Dict, Any, Union, Optional
from pathlib import Path
import numpy as np
import time

from ..configs.config_manager import ConfigManager
from ..configs.segmentation_config import SegmentationConfig
from ..configs.organelle_mapping import get_organelle_type
from ..preprocessing.preprocessing_pipeline import PreprocessingPipeline
from ..postprocessing.postprocessing_pipeline import PostprocessingPipeline
from ..metrics.morphology_metrics_extractor import MorphologyMetricsExtractor
from ..visualization.visualization_manager import VisualizationManager
from ..utils.validation_utils import ValidationUtils
from ..utils.logging_utils import get_logger


class OrganelleSegmentationPipeline:
    """细胞器分割主管道类"""

    DEFAULT_LATENT_CHANNEL_MAPPING = {
        0: 'lysosome',
        1: 'peroxisome',
        2: 'lipid_droplet',
        3: 'endoplasmic_reticulum',
        4: 'golgi_clustered',
        5: 'mitochondria',
    }
    
    def __init__(self, config: Union[SegmentationConfig, str, Path]):
        """
        初始化分割管道
        
        Args:
            config: 分割配置对象或配置文件路径
        """
        # 加载配置
        if isinstance(config, (str, Path)):
            self.config = ConfigManager.load_config(config)
        elif isinstance(config, SegmentationConfig):
            self.config = config
        else:
            raise ValueError("config must be SegmentationConfig or file path")
        
        # 初始化日志记录器
        self.logger = get_logger()
        
        # 初始化各个模块
        self.preprocessor = PreprocessingPipeline(
            self.config.preprocessing.__dict__
        )
        
        # 分割器将在需要时动态创建
        self.segmenters = {}
        
        self.postprocessor = PostprocessingPipeline(
            self.config.postprocessing.__dict__
        )
        
        self.metrics_extractor = MorphologyMetricsExtractor(
            self.config.metrics.__dict__
        )
        
        self.visualizer = VisualizationManager(
            self.config.visualization.__dict__
        )
        
        self.logger.logger.info("分割管道初始化完成")
    
    def process_channels(self, channels: Dict[str, np.ndarray]) -> Dict[str, Any]:
        """
        处理所有细胞器通道
        
        Args:
            channels: 细胞器通道字典，键为通道名，值为图像数组
            
        Returns:
            处理结果字典，包含每个通道的分割结果、指标和可视化
        """
        start_time = time.time()
        
        # 验证输入
        if not ValidationUtils.validate_channels(channels):
            raise ValueError("Invalid input channels")
        
        self.logger.log_processing_start(
            list(channels.keys()), 
            f"配置: {len(self.config.segmentation)} 个分割策略"
        )
        
        results = {}
        
        try:
            # 预处理
            self.logger.preprocessing_logger.info("开始预处理")
            preprocessed = self.preprocessor.process(channels)
            
            # 处理每个通道
            for channel_name, image in preprocessed.items():
                channel_start_time = time.time()
                
                try:
                    result = self.process_single_channel(channel_name, image)
                    results[channel_name] = result
                    
                    channel_duration = time.time() - channel_start_time
                    self.logger.log_performance(
                        f"通道 {channel_name} 处理", 
                        channel_duration,
                        {'objects_count': result.get('metrics', {}).get('count', 0)}
                    )
                    
                except Exception as e:
                    self.logger.log_error(e, f"处理通道 {channel_name} 时出错")
                    # 继续处理其他通道
                    results[channel_name] = {
                        'error': str(e),
                        'mask': None,
                        'masks': None,
                        'metrics': None,
                        'overlay': None
                    }
            
            # 记录处理完成
            total_duration = time.time() - start_time
            self.logger.log_performance("完整管道处理", total_duration)
            
            # 生成结果摘要
            results_summary = {}
            for channel, result in results.items():
                if 'error' in result:
                    results_summary[channel] = f"错误: {result['error']}"
                else:
                    metrics = result.get('metrics', {})
                    count = metrics.get('count', 0) if metrics else 0
                    results_summary[channel] = f"检测到 {count} 个对象"
            
            self.logger.log_processing_complete(results_summary)
            
        except Exception as e:
            self.logger.log_error(e, "管道处理过程中出现严重错误")
            raise
        
        return results

    def process_latent_tensor(self,
                              latent: np.ndarray,
                              channel_mapping: Optional[Dict[int, str]] = None) -> Dict[str, Any]:
        """
        直接处理解混后的latent输出。

        支持输入:
        - (7, H, W)
        - (1, 7, H, W)
        """
        if latent is None:
            raise ValueError("latent cannot be None")

        latent_array = np.asarray(latent)
        if latent_array.ndim == 4:
            if latent_array.shape[0] != 1:
                raise ValueError("Only batch size 1 is supported for latent processing")
            latent_array = latent_array.squeeze(0)

        if latent_array.ndim != 3:
            raise ValueError("latent must have shape (C, H, W) or (1, C, H, W)")

        mapping = channel_mapping or self.DEFAULT_LATENT_CHANNEL_MAPPING
        channels = self._latent_to_channels(latent_array, mapping)
        return self.process_channels(channels)

    def _latent_to_channels(self,
                            latent: np.ndarray,
                            channel_mapping: Dict[int, str]) -> Dict[str, np.ndarray]:
        """将latent张量转换为分割管道可处理的单通道字典。"""
        channels: Dict[str, np.ndarray] = {}

        for channel_idx, organelle_name in channel_mapping.items():
            if channel_idx >= latent.shape[0]:
                continue

            channel_data = latent[channel_idx]
            channel_min = float(channel_data.min())
            channel_max = float(channel_data.max())

            if channel_max > channel_min:
                normalized = (channel_data - channel_min) / (channel_max - channel_min)
                channels[organelle_name] = (normalized * 255).astype(np.uint8)
            else:
                channels[organelle_name] = np.zeros_like(channel_data, dtype=np.uint8)

        return channels
    
    def process_single_channel(self, channel_name: str, 
                             image: np.ndarray) -> Dict[str, Any]:
        """
        处理单个细胞器通道
        
        Args:
            channel_name: 通道名称
            image: 预处理后的图像
            
        Returns:
            单个通道的处理结果
        """
        # 获取细胞器类型和对应的分割策略
        try:
            organelle_type = get_organelle_type(channel_name)
        except ValueError:
            # 如果通道名不在映射中，尝试从配置中推断
            self.logger.log_warning(
                f"未知的细胞器通道: {channel_name}，使用默认策略"
            )
            organelle_type = 'discrete'  # 默认使用离散型策略
        
        # 获取或创建分割器
        segmenter = self._get_segmenter(organelle_type, channel_name)
        
        # 执行分割
        self.logger.segmentation_logger.info(
            f"使用 {organelle_type} 策略分割 {channel_name}"
        )
        mask = segmenter.segment(image)

        used_method = getattr(segmenter, 'last_used_method', None)
        semantic_tubeness_mask = used_method == 'tubeness' and mask.max() <= 1

        # Discrete segmenters already return an instance mask that has been
        # cleaned locally. The tubeness path returns a binary semantic network
        # mask; the global instance postprocessor can over-dilate it.
        if organelle_type == 'discrete' or semantic_tubeness_mask:
            processed_mask = mask
        else:
            # postprocessing
            self.logger.postprocessing_logger.info(f"postprocess {channel_name}")
            processed_mask = self.postprocessor.process(mask, organelle_type)
        
        # 提取指标
        self.logger.metrics_logger.info(f"提取 {channel_name} 的形态学指标")
        metrics = self.metrics_extractor.extract_metrics(
            processed_mask, 
            organelle_type=organelle_type
        )
        skeleton = None
        if organelle_type in {'continuous', 'variable'} and hasattr(segmenter, 'get_skeleton'):
            skeleton = segmenter.get_skeleton(processed_mask)
        
        # 生成可视化
        self.logger.visualization_logger.info(f"生成 {channel_name} 的可视化")
        overlay = self.visualizer.generate_segmentation_overlay(
            image, processed_mask, skeleton=skeleton
        )
        
        return {
            'mask': processed_mask,
            'masks': processed_mask,
            'skeleton': skeleton,
            'metrics': metrics.to_dict() if metrics else None,
            'overlay': overlay,
            'organelle_type': organelle_type,
            'segmentation_strategy': segmenter.get_strategy_type(),
            'segmentation_method': getattr(segmenter, 'last_used_method', None),
            'configured_primary_method': getattr(segmenter, 'primary_method', None),
            'configured_fallback_method': getattr(segmenter, 'fallback_method', None)
        }
    
    def _get_segmenter(self, organelle_type: str, channel_name: Optional[str] = None):
        """
        获取或创建分割器
        
        Args:
            organelle_type: 细胞器类型
            channel_name: 通道名称，用于应用按细胞器的策略覆盖
            
        Returns:
            对应的分割器实例
        """
        cache_key = organelle_type
        config = None

        if organelle_type == 'discrete':
            base_config = self._normalize_strategy_config(
                self.config.segmentation.get('discrete', {})
            )
            config = self._apply_channel_strategy_overrides(base_config, channel_name)
            if channel_name:
                cache_key = f"{organelle_type}:{channel_name}"

        if cache_key not in self.segmenters:
            # 动态导入和创建分割器
            if organelle_type == 'discrete':
                from ..models.discrete_organelle_segmenter import DiscreteOrganelleSegmenter
                self.segmenters[cache_key] = DiscreteOrganelleSegmenter(config or {})
                
            elif organelle_type == 'continuous':
                from ..models.continuous_organelle_segmenter import ContinuousOrganelleSegmenter
                config = self._normalize_strategy_config(
                    self.config.segmentation.get('continuous', {})
                )
                self.segmenters[cache_key] = ContinuousOrganelleSegmenter(config)
                
            elif organelle_type == 'clustered':
                from ..models.clustered_organelle_segmenter import ClusteredOrganelleSegmenter
                config = self._normalize_strategy_config(
                    self.config.segmentation.get('clustered', {})
                )
                self.segmenters[cache_key] = ClusteredOrganelleSegmenter(config)
                
            elif organelle_type == 'variable':
                from ..models.variable_organelle_segmenter import VariableOrganelleSegmenter
                config = self._normalize_strategy_config(
                    self.config.segmentation.get('variable', {})
                )
                self.segmenters[cache_key] = VariableOrganelleSegmenter(config)
                
            else:
                raise ValueError(f"Unknown organelle type: {organelle_type}")
        
        return self.segmenters[cache_key]

    def _normalize_strategy_config(self, config: Any) -> Dict[str, Any]:
        """将dataclass配置对象统一转换为segmenter需要的字典格式。"""
        if config is None:
            return {}
        if isinstance(config, dict):
            return config
        if is_dataclass(config):
            return asdict(config)
        if hasattr(config, '__dict__'):
            return dict(config.__dict__)
        raise TypeError(f"Unsupported strategy config type: {type(config)!r}")

    def _apply_channel_strategy_overrides(self,
                                          config: Dict[str, Any],
                                          channel_name: Optional[str]) -> Dict[str, Any]:
        """
        将按细胞器定义的方法覆盖应用到策略配置。

        目前主要用于离散型细胞器，让 lysosome / peroxisome / lipid_droplet
        可以分别选择不同的主分割方法。
        """
        if not channel_name:
            return dict(config)

        merged = dict(config)
        merged_parameters = dict(merged.get('parameters', {}))
        overrides = merged_parameters.get('organelle_method_overrides', {})
        channel_override = overrides.get(channel_name)

        if not channel_override:
            merged['parameters'] = merged_parameters
            return merged

        if 'primary_method' in channel_override:
            merged['primary_method'] = channel_override['primary_method']
        if 'fallback_method' in channel_override:
            merged['fallback_method'] = channel_override['fallback_method']

        override_parameters = channel_override.get('parameters', {})
        if override_parameters:
            merged_parameters.update(override_parameters)

        merged_parameters['organelle_method_overrides'] = overrides
        merged['parameters'] = merged_parameters
        return merged
    
    def get_config(self) -> SegmentationConfig:
        """获取当前配置"""
        return self.config
    
    def update_config(self, new_config: Union[SegmentationConfig, Dict[str, Any]]):
        """
        更新配置
        
        Args:
            new_config: 新的配置对象或配置字典
        """
        if isinstance(new_config, dict):
            # 更新现有配置的部分内容
            # 这里简化实现，实际应该深度合并
            pass
        else:
            self.config = new_config
            
        # 重新初始化模块
        self._reinitialize_modules()
    
    def _reinitialize_modules(self):
        """重新初始化所有模块"""
        self.preprocessor = PreprocessingPipeline(
            self.config.preprocessing.__dict__
        )
        
        # 清除缓存的分割器
        self.segmenters.clear()
        
        self.postprocessor = PostprocessingPipeline(
            self.config.postprocessing.__dict__
        )
        
        self.metrics_extractor = MorphologyMetricsExtractor(
            self.config.metrics.__dict__
        )
        
        self.visualizer = VisualizationManager(
            self.config.visualization.__dict__
        )
