"""
后处理管道

协调形态学操作、连通域分析等后处理功能。
包含形态学处理器、连通域分析器和尺寸过滤器。
"""

from typing import Dict, Any, Optional, List
import numpy as np
import cv2
from scipy import ndimage
from skimage import filters, measure, morphology, segmentation
from skimage.feature import peak_local_max

from ..utils.image_utils import ImageUtils


class MorphologyProcessor:
    """形态学操作处理器"""
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化形态学处理器
        
        Args:
            config: 形态学操作配置
        """
        self.opening_kernel_size = config.get('opening_kernel_size', 3)
        self.closing_kernel_size = config.get('closing_kernel_size', 3)
        self.iterations = config.get('iterations', 1)
        self.kernel_shape = config.get('kernel_shape', 'disk')  # 'disk', 'square', 'cross'
        
    def apply_opening(self, mask: np.ndarray, kernel_size: Optional[int] = None, 
                     iterations: Optional[int] = None) -> np.ndarray:
        """
        应用开运算（先腐蚀后膨胀）
        
        Args:
            mask: 输入掩码
            kernel_size: 核大小（可选）
            iterations: 迭代次数（可选）
            
        Returns:
            处理后的掩码
        """
        if mask.max() == 0:
            return mask
        
        kernel_size = kernel_size or self.opening_kernel_size
        iterations = iterations or self.iterations
        
        # 创建结构元素
        kernel = self._create_kernel(kernel_size)
        
        # 转换为二值掩码进行形态学操作
        binary_mask = mask > 0
        
        # 应用开运算
        for _ in range(iterations):
            binary_mask = morphology.opening(binary_mask, kernel)
        
        # 保持原始标签
        result_mask = np.zeros_like(mask)
        result_mask[binary_mask] = mask[binary_mask]
        
        return result_mask
    
    def apply_closing(self, mask: np.ndarray, kernel_size: Optional[int] = None,
                     iterations: Optional[int] = None) -> np.ndarray:
        """
        应用闭运算（先膨胀后腐蚀）
        
        Args:
            mask: 输入掩码
            kernel_size: 核大小（可选）
            iterations: 迭代次数（可选）
            
        Returns:
            处理后的掩码
        """
        if mask.max() == 0:
            return mask
        
        kernel_size = kernel_size or self.closing_kernel_size
        iterations = iterations or self.iterations
        
        # 创建结构元素
        kernel = self._create_kernel(kernel_size)
        
        # 转换为二值掩码进行形态学操作
        binary_mask = mask > 0
        
        # 应用闭运算
        for _ in range(iterations):
            binary_mask = morphology.closing(binary_mask, kernel)
        
        # 重新标记连通域
        return ImageUtils.label_binary_mask(binary_mask, connectivity=8, dtype=mask.dtype)
    
    def apply_erosion(self, mask: np.ndarray, kernel_size: int = 3,
                     iterations: int = 1) -> np.ndarray:
        """应用腐蚀操作"""
        if mask.max() == 0:
            return mask
        
        kernel = self._create_kernel(kernel_size)
        binary_mask = mask > 0
        
        for _ in range(iterations):
            binary_mask = morphology.erosion(binary_mask, kernel)
        
        result_mask = np.zeros_like(mask)
        result_mask[binary_mask] = mask[binary_mask]
        
        return result_mask
    
    def apply_dilation(self, mask: np.ndarray, kernel_size: int = 3,
                      iterations: int = 1) -> np.ndarray:
        """应用膨胀操作"""
        if mask.max() == 0:
            return mask
        
        kernel = self._create_kernel(kernel_size)
        binary_mask = mask > 0
        
        for _ in range(iterations):
            binary_mask = morphology.dilation(binary_mask, kernel)
        
        # 重新标记连通域
        return ImageUtils.label_binary_mask(binary_mask, connectivity=8, dtype=mask.dtype)
    
    def _create_kernel(self, size: int):
        """创建结构元素"""
        if self.kernel_shape == 'disk':
            return morphology.disk(size)
        elif self.kernel_shape == 'square':
            return morphology.square(size)
        elif self.kernel_shape == 'cross':
            kernel = np.zeros((size, size), dtype=bool)
            center = size // 2
            kernel[center, :] = True
            kernel[:, center] = True
            return kernel
        else:
            return morphology.disk(size)


class ConnectedComponentAnalyzer:
    """连通域分析器"""
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化连通域分析器
        
        Args:
            config: 连通域分析配置
        """
        self.connectivity = config.get('connectivity', 8)
        self.min_size = config.get('min_size', 10)
        self.background_label = config.get('background_label', 0)
        
    def analyze_components(self, mask: np.ndarray) -> Dict[str, Any]:
        """
        分析连通域
        
        Args:
            mask: 输入掩码
            
        Returns:
            连通域分析结果
        """
        if mask.max() == 0:
            return {
                'num_components': 0,
                'component_sizes': [],
                'total_area': 0,
                'largest_component_size': 0,
                'smallest_component_size': 0
            }
        
        # 获取区域属性
        regions = measure.regionprops(mask)
        
        component_sizes = [region.area for region in regions]
        
        return {
            'num_components': len(regions),
            'component_sizes': component_sizes,
            'total_area': sum(component_sizes),
            'largest_component_size': max(component_sizes) if component_sizes else 0,
            'smallest_component_size': min(component_sizes) if component_sizes else 0,
            'mean_component_size': np.mean(component_sizes) if component_sizes else 0,
            'std_component_size': np.std(component_sizes) if component_sizes else 0
        }
    
    def remove_small_components(self, mask: np.ndarray, min_size: Optional[int] = None) -> np.ndarray:
        """
        移除小连通域
        
        Args:
            mask: 输入掩码
            min_size: 最小尺寸阈值
            
        Returns:
            过滤后的掩码
        """
        if mask.max() == 0:
            return mask
        
        min_size = min_size or self.min_size
        
        # 移除小对象
        connectivity = ImageUtils.normalize_connectivity(self.connectivity, 2)

        cleaned_mask = morphology.remove_small_objects(
            mask.astype(bool), 
            min_size=min_size, 
            connectivity=connectivity
        )
        
        # 重新标记
        return ImageUtils.label_binary_mask(cleaned_mask, connectivity=self.connectivity, dtype=mask.dtype)
    
    def fill_holes(self, mask: np.ndarray, area_threshold: int = 100) -> np.ndarray:
        """
        填充空洞
        
        Args:
            mask: 输入掩码
            area_threshold: 空洞面积阈值
            
        Returns:
            填充后的掩码
        """
        if mask.max() == 0:
            return mask
        
        # 转换为二值掩码
        binary_mask = mask > 0
        
        # 填充空洞
        connectivity = ImageUtils.normalize_connectivity(self.connectivity, 2)

        filled_mask = morphology.remove_small_holes(
            binary_mask, 
            area_threshold=area_threshold, 
            connectivity=connectivity
        )
        
        # 重新标记
        return ImageUtils.label_binary_mask(filled_mask, connectivity=self.connectivity, dtype=mask.dtype)
    
    def separate_touching_objects(self, mask: np.ndarray) -> np.ndarray:
        """
        分离接触的对象（使用分水岭算法）
        
        Args:
            mask: 输入掩码
            
        Returns:
            分离后的掩码
        """
        if mask.max() == 0:
            return mask
        
        # 转换为二值掩码
        binary_mask = mask > 0
        
        # 计算距离变换
        distance = ndimage.distance_transform_edt(binary_mask)
        
        # 寻找局部最大值作为种子点
        coords = peak_local_max(distance, min_distance=5, labels=binary_mask)
        if len(coords) == 0:
            return ImageUtils.label_binary_mask(binary_mask, connectivity=self.connectivity, dtype=mask.dtype)

        markers = np.zeros_like(mask, dtype=np.int32)
        for idx, (row, col) in enumerate(coords, 1):
            markers[row, col] = idx
        
        # 应用分水岭算法
        labels = segmentation.watershed(-distance, markers, mask=binary_mask)
        
        return labels.astype(mask.dtype)


class SizeFilter:
    """尺寸过滤器"""
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化尺寸过滤器
        
        Args:
            config: 尺寸过滤配置
        """
        self.min_area = config.get('min_area', 10)
        self.max_area = config.get('max_area', 10000)
        self.min_perimeter = config.get('min_perimeter', None)
        self.max_perimeter = config.get('max_perimeter', None)
        self.min_eccentricity = config.get('min_eccentricity', None)
        self.max_eccentricity = config.get('max_eccentricity', None)
        
    def filter_by_area(self, mask: np.ndarray, min_area: Optional[int] = None,
                      max_area: Optional[int] = None) -> np.ndarray:
        """
        根据面积过滤
        
        Args:
            mask: 输入掩码
            min_area: 最小面积
            max_area: 最大面积
            
        Returns:
            过滤后的掩码
        """
        if mask.max() == 0:
            return mask
        
        min_area = min_area or self.min_area
        max_area = max_area or self.max_area
        
        # 获取区域属性
        regions = measure.regionprops(mask)
        
        # 创建新掩码
        filtered_mask = np.zeros_like(mask)
        
        for region in regions:
            if min_area <= region.area <= max_area:
                coords = region.coords
                filtered_mask[coords[:, 0], coords[:, 1]] = region.label
        
        return filtered_mask
    
    def filter_by_shape(self, mask: np.ndarray) -> np.ndarray:
        """
        根据形状特征过滤
        
        Args:
            mask: 输入掩码
            
        Returns:
            过滤后的掩码
        """
        if mask.max() == 0:
            return mask
        
        # 获取区域属性
        regions = measure.regionprops(mask)
        
        # 创建新掩码
        filtered_mask = np.zeros_like(mask)
        
        for region in regions:
            # 面积过滤
            if not (self.min_area <= region.area <= self.max_area):
                continue
            
            # 周长过滤
            if self.min_perimeter is not None and region.perimeter < self.min_perimeter:
                continue
            if self.max_perimeter is not None and region.perimeter > self.max_perimeter:
                continue
            
            # 离心率过滤
            if self.min_eccentricity is not None and region.eccentricity < self.min_eccentricity:
                continue
            if self.max_eccentricity is not None and region.eccentricity > self.max_eccentricity:
                continue
            
            # 保留符合条件的区域
            coords = region.coords
            filtered_mask[coords[:, 0], coords[:, 1]] = region.label
        
        return filtered_mask


class PostprocessingPipeline:
    """后处理管道类"""
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化后处理管道
        
        Args:
            config: 后处理配置参数
        """
        self.config = config
        
        # 初始化各个处理器
        morphology_config = config.get('morphology', {})
        self.morphology_processor = MorphologyProcessor(morphology_config)
        
        cc_config = config.get('connected_components', {})
        self.cc_analyzer = ConnectedComponentAnalyzer(cc_config)
        
        size_filter_config = config.get('size_filter', {})
        self.size_filter = SizeFilter(size_filter_config)
        
        # 处理流程配置
        self.apply_opening = config.get('apply_opening', True)
        self.apply_closing = config.get('apply_closing', True)
        self.remove_small_objects = config.get('remove_small_objects', True)
        self.fill_holes = config.get('fill_holes', True)
        self.separate_touching = config.get('separate_touching', False)
        self.apply_size_filter = config.get('apply_size_filter', True)
        
        # 细胞器特定配置
        self.organelle_specific_config = config.get('organelle_specific', {})
        
    def process(self, mask: np.ndarray, organelle_type: str) -> np.ndarray:
        """
        执行后处理操作
        
        Args:
            mask: 输入分割掩码
            organelle_type: 细胞器类型
            
        Returns:
            后处理后的掩码
        """
        if mask.max() == 0:
            return mask
        
        # 获取细胞器特定配置
        specific_config = self.organelle_specific_config.get(organelle_type, {})
        
        processed_mask = mask.copy()
        
        # 1. 形态学操作
        if self.apply_opening or specific_config.get('apply_opening', False):
            processed_mask = self.morphology_processor.apply_opening(processed_mask)
        
        if self.apply_closing or specific_config.get('apply_closing', False):
            processed_mask = self.morphology_processor.apply_closing(processed_mask)
        
        # 2. 连通域分析和清理
        if self.remove_small_objects or specific_config.get('remove_small_objects', False):
            processed_mask = self.cc_analyzer.remove_small_components(processed_mask)
        
        if self.fill_holes or specific_config.get('fill_holes', False):
            area_threshold = specific_config.get('hole_area_threshold', 100)
            processed_mask = self.cc_analyzer.fill_holes(processed_mask, area_threshold)
        
        # 3. 分离接触对象（主要用于离散型细胞器）
        if (self.separate_touching or specific_config.get('separate_touching', False)) and \
           organelle_type in ['discrete', 'clustered']:
            processed_mask = self.cc_analyzer.separate_touching_objects(processed_mask)
        
        # 4. 尺寸过滤
        if self.apply_size_filter or specific_config.get('apply_size_filter', False):
            processed_mask = self.size_filter.filter_by_shape(processed_mask)
        
        # 5. 重新标记以确保连续的标签
        processed_mask = self._relabel_mask(processed_mask)
        
        return processed_mask
    
    def _relabel_mask(self, mask: np.ndarray) -> np.ndarray:
        """重新标记掩码以确保连续的标签"""
        if mask.max() == 0:
            return mask
        
        # 获取所有唯一标签（除了背景0）
        unique_labels = np.unique(mask)
        unique_labels = unique_labels[unique_labels > 0]
        
        # 创建新掩码
        relabeled_mask = np.zeros_like(mask)
        
        for new_label, old_label in enumerate(unique_labels, 1):
            relabeled_mask[mask == old_label] = new_label
        
        return relabeled_mask
    
    def get_processing_info(self, mask: np.ndarray) -> Dict[str, Any]:
        """
        获取处理信息和统计
        
        Args:
            mask: 处理后的掩码
            
        Returns:
            处理信息字典
        """
        info = {
            'pipeline_config': {
                'apply_opening': self.apply_opening,
                'apply_closing': self.apply_closing,
                'remove_small_objects': self.remove_small_objects,
                'fill_holes': self.fill_holes,
                'separate_touching': self.separate_touching,
                'apply_size_filter': self.apply_size_filter
            }
        }
        
        # 添加连通域分析结果
        cc_analysis = self.cc_analyzer.analyze_components(mask)
        info['component_analysis'] = cc_analysis
        
        return info
