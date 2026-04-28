"""
细胞器分割系统

基于深度学习和传统图像处理技术的模块化分割管道，
用于处理解混后的7通道细胞器数据。
"""

__version__ = "1.0.0"
__author__ = "OINet Team"

from .pipeline.segmentation_pipeline import OrganelleSegmentationPipeline
from .models.segmentation_strategy import SegmentationStrategy
from .preprocessing.preprocessing_pipeline import PreprocessingPipeline
from .postprocessing.postprocessing_pipeline import PostprocessingPipeline
from .metrics.morphology_metrics_extractor import MorphologyMetricsExtractor
from .visualization.visualization_manager import VisualizationManager

__all__ = [
    'OrganelleSegmentationPipeline',
    'SegmentationStrategy', 
    'PreprocessingPipeline',
    'PostprocessingPipeline',
    'MorphologyMetricsExtractor',
    'VisualizationManager'
]