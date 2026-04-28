"""
分割系统配置数据结构

定义所有配置相关的数据类。
"""

from dataclasses import dataclass, field
from typing import Dict, Any, Optional


@dataclass
class PreprocessingConfig:
    """预处理配置"""
    denoising: Dict[str, Any] = field(default_factory=lambda: {
        'method': 'gaussian',
        'gaussian_sigma': 1.0,
        'bilateral_d': 9,
        'bilateral_sigma_color': 75,
        'bilateral_sigma_space': 75,
        'median_kernel_size': 3
    })
    enhancement: Dict[str, Any] = field(default_factory=lambda: {
        'method': 'clahe',
        'clahe_clip_limit': 2.0,
        'clahe_tile_grid_size': (8, 8),
        'gamma': 1.0
    })


@dataclass
class SegmentationStrategyConfig:
    """分割策略配置"""
    strategy_type: str  # 'discrete', 'continuous', 'clustered', 'variable'
    primary_method: str
    fallback_method: Optional[str] = None
    parameters: Dict[str, Any] = field(default_factory=dict)


@dataclass
class PostprocessingConfig:
    """后处理配置"""
    morphology: Dict[str, Any] = field(default_factory=lambda: {
        'opening_kernel_size': 3,
        'closing_kernel_size': 3,
        'iterations': 1
    })
    connected_components: Dict[str, Any] = field(default_factory=lambda: {
        'connectivity': 8,
        'min_size': 10
    })
    size_filter: Dict[str, Any] = field(default_factory=lambda: {
        'min_area': 10,
        'max_area': 10000
    })


@dataclass
class MetricsConfig:
    """指标提取配置"""
    basic_metrics: Dict[str, Any] = field(default_factory=lambda: {
        'calculate_area': True,
        'calculate_perimeter': True,
        'calculate_diameter': True
    })
    topology_metrics: Dict[str, Any] = field(default_factory=lambda: {
        'calculate_skeleton': True,
        'calculate_branches': True,
        'calculate_network_density': True
    })
    shape_metrics: Dict[str, Any] = field(default_factory=lambda: {
        'calculate_compactness': True,
        'calculate_fragmentation_index': True,
        'calculate_position_preference': True
    })


@dataclass
class VisualizationConfig:
    """可视化配置"""
    overlay: Dict[str, Any] = field(default_factory=lambda: {
        'alpha': 0.5,
        'colormap': 'viridis',
        'show_labels': False,
        'max_labels': 200
    })
    plotting: Dict[str, Any] = field(default_factory=lambda: {
        'figure_size': (10, 8),
        'dpi': 300,
        'save_format': 'png'
    })


@dataclass
class SegmentationConfig:
    """完整的分割系统配置"""
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    segmentation: Dict[str, SegmentationStrategyConfig] = field(default_factory=dict)
    postprocessing: PostprocessingConfig = field(default_factory=PostprocessingConfig)
    metrics: MetricsConfig = field(default_factory=MetricsConfig)
    visualization: VisualizationConfig = field(default_factory=VisualizationConfig)
    
    def __post_init__(self):
        """初始化后设置默认分割策略"""
        if not self.segmentation:
            self.segmentation = self._get_default_segmentation_strategies()
    
    def _get_default_segmentation_strategies(self) -> Dict[str, SegmentationStrategyConfig]:
        """获取默认分割策略配置"""
        return {
            'discrete': SegmentationStrategyConfig(
                strategy_type='discrete',
                primary_method='cellpose',
                fallback_method='log',
                parameters={
                    'cellpose_model_type': 'cyto',
                    'cellpose_diameter': 30,
                    'min_foreground_pixels_for_cellpose': 32,
                    'min_objects_count_for_cellpose': 8,
                    'min_mask_coverage_ratio_for_cellpose': 5e-4,
                    'log_sigma_min': 1,
                    'log_sigma_max': 16,
                    'log_num_sigma': 10,
                    'threshold_method': 'otsu'
                }
            ),
            'continuous': SegmentationStrategyConfig(
                strategy_type='continuous',
                primary_method='unet',
                parameters={
                    'unet_model_path': None,
                    'threshold': 0.5,
                    'skeleton_method': 'zhang'
                }
            ),
            'clustered': SegmentationStrategyConfig(
                strategy_type='clustered',
                primary_method='threshold',
                fallback_method='unet',
                parameters={
                    'threshold_method': 'otsu',
                    'morphology_kernel_size': 5,
                    'unet_model_path': None
                }
            ),
            'variable': SegmentationStrategyConfig(
                strategy_type='variable',
                primary_method='adaptive',
                parameters={
                    'fragmentation_threshold': 0.5,
                    'discrete_params': {
                        'cellpose_diameter': 20
                    },
                    'continuous_params': {
                        'threshold': 0.3
                    }
                }
            )
        }
