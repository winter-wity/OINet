"""
形态学指标提取器

提取各种形态学指标，包括基础指标、拓扑指标和形态特征指标。
"""

from typing import Dict, Any, Optional, List, Tuple
import numpy as np
import cv2
from scipy import ndimage
from skimage import filters, measure, morphology
from skimage.morphology import skeletonize
from .morphology_metrics import MorphologyMetrics


class BasicMetricsExtractor:
    """基础指标提取器"""
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化基础指标提取器
        
        Args:
            config: 基础指标配置
        """
        self.calculate_area = config.get('calculate_area', True)
        self.calculate_perimeter = config.get('calculate_perimeter', True)
        self.calculate_diameter = config.get('calculate_diameter', True)
        self.pixel_size = config.get('pixel_size', 1.0)  # 像素尺寸（微米/像素）
        
    def extract_basic_metrics(self, mask: np.ndarray) -> Dict[str, Any]:
        """
        提取基础形态学指标
        
        Args:
            mask: 分割掩码
            
        Returns:
            基础指标字典
        """
        if mask.max() == 0:
            return {
                'count': 0,
                'total_area': 0.0,
                'mean_area': 0.0,
                'areas': [],
                'diameters': [],
                'perimeters': []
            }
        
        # 获取区域属性
        regions = measure.regionprops(mask)
        
        # 提取面积信息
        areas = []
        diameters = []
        perimeters = []
        
        for region in regions:
            # 面积（转换为实际单位）
            area = region.area * (self.pixel_size ** 2)
            areas.append(area)
            
            # 等效直径
            if self.calculate_diameter:
                diameter = region.equivalent_diameter * self.pixel_size
                diameters.append(diameter)
            
            # 周长
            if self.calculate_perimeter:
                perimeter = region.perimeter * self.pixel_size
                perimeters.append(perimeter)
        
        return {
            'count': len(areas),
            'total_area': sum(areas),
            'mean_area': np.mean(areas) if areas else 0.0,
            'areas': areas,
            'diameters': diameters if self.calculate_diameter else None,
            'perimeters': perimeters if self.calculate_perimeter else None
        }


class TopologyMetricsExtractor:
    """拓扑指标提取器"""
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化拓扑指标提取器
        
        Args:
            config: 拓扑指标配置
        """
        self.calculate_skeleton = config.get('calculate_skeleton', True)
        self.calculate_branches = config.get('calculate_branches', True)
        self.calculate_network_density = config.get('calculate_network_density', True)
        self.skeleton_method = config.get('skeleton_method', 'zhang')
        self.pixel_size = config.get('pixel_size', 1.0)
        
    def extract_topology_metrics(self, mask: np.ndarray, 
                                skeleton: Optional[np.ndarray] = None) -> Dict[str, Any]:
        """
        提取拓扑指标
        
        Args:
            mask: 分割掩码
            skeleton: 预计算的骨架（可选）
            
        Returns:
            拓扑指标字典
        """
        if mask.max() == 0:
            return {
                'total_length': 0.0,
                'skeleton_length': 0.0,
                'branch_count': 0,
                'network_density': 0.0
            }
        
        # 计算或使用提供的骨架
        if skeleton is None and self.calculate_skeleton:
            skeleton = self._extract_skeleton(mask)
        
        metrics = {}
        
        if skeleton is not None:
            # 骨架长度
            skeleton_length = np.sum(skeleton) * self.pixel_size
            metrics['skeleton_length'] = skeleton_length
            metrics['total_length'] = skeleton_length  # 别名
            
            # 分支分析
            if self.calculate_branches:
                branch_count, branch_points = self._analyze_branches(skeleton)
                metrics['branch_count'] = branch_count
                metrics['branch_points'] = branch_points
            
            # 网络密度
            if self.calculate_network_density:
                total_area = np.sum(mask > 0) * (self.pixel_size ** 2)
                if total_area > 0:
                    network_density = skeleton_length / total_area
                    metrics['network_density'] = network_density
                else:
                    metrics['network_density'] = 0.0
        else:
            metrics.update({
                'total_length': 0.0,
                'skeleton_length': 0.0,
                'branch_count': 0,
                'network_density': 0.0
            })
        
        return metrics
    
    def _extract_skeleton(self, mask: np.ndarray) -> np.ndarray:
        """提取骨架"""
        binary_mask = mask > 0
        
        if self.skeleton_method == 'zhang':
            skeleton = skeletonize(binary_mask, method='zhang')
        elif self.skeleton_method == 'lee':
            skeleton = skeletonize(binary_mask, method='lee')
        else:
            skeleton = skeletonize(binary_mask)
        
        return skeleton.astype(np.uint8)
    
    def _analyze_branches(self, skeleton: np.ndarray) -> Tuple[int, List[Tuple[int, int]]]:
        """
        分析分支结构
        
        Args:
            skeleton: 骨架图像
            
        Returns:
            (分支点数量, 分支点坐标列表)
        """
        # 使用3x3卷积核检测分支点
        kernel = np.array([[1, 1, 1],
                          [1, 0, 1],
                          [1, 1, 1]], dtype=np.uint8)
        
        # 计算每个像素的邻居数量
        neighbor_count = cv2.filter2D(skeleton.astype(np.uint8), -1, kernel)
        
        # 分支点：骨架像素且邻居数量>=3
        branch_mask = np.logical_and(skeleton, neighbor_count >= 3)
        
        # 获取分支点坐标
        branch_points = np.where(branch_mask)
        branch_coords = list(zip(branch_points[0], branch_points[1]))
        
        return len(branch_coords), branch_coords


class ShapeMetricsExtractor:
    """形态特征指标提取器"""
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化形态特征指标提取器
        
        Args:
            config: 形态特征指标配置
        """
        self.calculate_compactness = config.get('calculate_compactness', True)
        self.calculate_fragmentation_index = config.get('calculate_fragmentation_index', True)
        self.calculate_position_preference = config.get('calculate_position_preference', True)
        self.pixel_size = config.get('pixel_size', 1.0)
        
    def extract_shape_metrics(self, mask: np.ndarray, 
                             organelle_type: str = None) -> Dict[str, Any]:
        """
        提取形态特征指标
        
        Args:
            mask: 分割掩码
            organelle_type: 细胞器类型
            
        Returns:
            形态特征指标字典
        """
        if mask.max() == 0:
            return {
                'compactness': [],
                'fragmentation_index': None,
                'position_preference': None
            }
        
        metrics = {}
        
        # 紧致度计算
        if self.calculate_compactness:
            compactness = self._calculate_compactness(mask)
            metrics['compactness'] = compactness
        
        # 碎片化指数（主要用于线粒体）
        if self.calculate_fragmentation_index and organelle_type == 'variable':
            fragmentation_index = self._calculate_fragmentation_index(mask)
            metrics['fragmentation_index'] = fragmentation_index
        
        # 位置偏好（主要用于团块型细胞器）
        if self.calculate_position_preference and organelle_type == 'clustered':
            position_preference = self._calculate_position_preference(mask)
            metrics['position_preference'] = position_preference
        
        return metrics
    
    def _calculate_compactness(self, mask: np.ndarray) -> List[float]:
        """
        计算紧致度
        
        紧致度 = 4π * 面积 / 周长²
        完美圆形的紧致度为1，其他形状小于1
        """
        regions = measure.regionprops(mask)
        compactness_values = []
        
        for region in regions:
            area = region.area
            perimeter = region.perimeter
            
            if perimeter > 0:
                compactness = 4 * np.pi * area / (perimeter ** 2)
                compactness_values.append(compactness)
            else:
                compactness_values.append(0.0)
        
        return compactness_values
    
    def _calculate_fragmentation_index(self, mask: np.ndarray) -> float:
        """
        计算碎片化指数（用于线粒体）
        
        碎片化指数基于对象数量、平均面积和形状特征
        """
        regions = measure.regionprops(mask)
        
        if not regions:
            return 0.0
        
        # 基础统计
        num_objects = len(regions)
        areas = [region.area for region in regions]
        total_area = sum(areas)
        mean_area = total_area / num_objects
        
        # 面积变异系数
        area_cv = np.std(areas) / mean_area if mean_area > 0 else 0
        
        # 形状因子（平均离心率）
        eccentricities = [region.eccentricity for region in regions]
        mean_eccentricity = np.mean(eccentricities)
        
        # 综合碎片化指数
        # 更多对象、更小平均面积、更高变异性 = 更高碎片化
        object_factor = min(1.0, num_objects / 50.0)  # 归一化到0-1
        size_factor = max(0.0, 1.0 - mean_area / 1000.0)  # 假设1000为理想面积
        variability_factor = min(1.0, area_cv)
        shape_factor = mean_eccentricity  # 离心率本身就在0-1范围
        
        fragmentation_index = (object_factor * 0.4 + 
                             size_factor * 0.3 + 
                             variability_factor * 0.2 + 
                             shape_factor * 0.1)
        
        return min(1.0, fragmentation_index)
    
    def _calculate_position_preference(self, mask: np.ndarray) -> Dict[str, float]:
        """
        计算位置偏好（用于团块型细胞器如高尔基体）
        
        分析细胞器在图像中的空间分布偏好
        """
        if mask.max() == 0:
            return {'center_preference': 0.0, 'edge_preference': 0.0, 'clustering_index': 0.0}
        
        height, width = mask.shape
        center_y, center_x = height // 2, width // 2
        
        # 获取所有对象的质心
        regions = measure.regionprops(mask)
        centroids = [region.centroid for region in regions]
        
        if not centroids:
            return {'center_preference': 0.0, 'edge_preference': 0.0, 'clustering_index': 0.0}
        
        # 计算到图像中心的距离
        center_distances = []
        edge_distances = []
        
        for centroid in centroids:
            y, x = centroid
            
            # 到中心的距离
            center_dist = np.sqrt((y - center_y)**2 + (x - center_x)**2)
            center_distances.append(center_dist)
            
            # 到边缘的距离
            edge_dist = min(y, x, height - y, width - x)
            edge_distances.append(edge_dist)
        
        # 归一化距离
        max_center_dist = np.sqrt(center_y**2 + center_x**2)
        normalized_center_dists = [d / max_center_dist for d in center_distances]
        
        max_edge_dist = min(center_y, center_x)
        normalized_edge_dists = [d / max_edge_dist for d in edge_distances if max_edge_dist > 0]
        
        # 计算偏好指数
        center_preference = 1.0 - np.mean(normalized_center_dists)  # 越靠近中心值越高
        edge_preference = 1.0 - np.mean(normalized_edge_dists) if normalized_edge_dists else 0.0
        
        # 计算聚集指数（基于对象间距离）
        clustering_index = self._calculate_clustering_index(centroids)
        
        return {
            'center_preference': center_preference,
            'edge_preference': edge_preference,
            'clustering_index': clustering_index
        }
    
    def _calculate_clustering_index(self, centroids: List[Tuple[float, float]]) -> float:
        """计算聚集指数"""
        if len(centroids) < 2:
            return 0.0
        
        # 计算所有对象间的距离
        distances = []
        for i in range(len(centroids)):
            for j in range(i + 1, len(centroids)):
                y1, x1 = centroids[i]
                y2, x2 = centroids[j]
                dist = np.sqrt((y1 - y2)**2 + (x1 - x2)**2)
                distances.append(dist)
        
        # 聚集指数：平均距离的倒数（归一化）
        mean_distance = np.mean(distances)
        max_possible_distance = np.sqrt(2) * max(len(centroids), 100)  # 假设最大图像尺寸
        
        clustering_index = 1.0 - (mean_distance / max_possible_distance)
        return max(0.0, clustering_index)


class MorphologyMetricsExtractor:
    """形态学指标提取器主类"""
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化指标提取器
        
        Args:
            config: 指标提取配置参数
        """
        self.config = config
        
        # 初始化各个提取器
        basic_config = config.get('basic_metrics', {})
        self.basic_extractor = BasicMetricsExtractor(basic_config)
        
        topology_config = config.get('topology_metrics', {})
        self.topology_extractor = TopologyMetricsExtractor(topology_config)
        
        shape_config = config.get('shape_metrics', {})
        self.shape_extractor = ShapeMetricsExtractor(shape_config)
        
        # 全局配置
        self.pixel_size = config.get('pixel_size', 1.0)
        
    def extract_metrics(self, mask: np.ndarray, 
                       skeleton: np.ndarray = None,
                       organelle_type: str = None) -> MorphologyMetrics:
        """
        提取形态学指标
        
        Args:
            mask: 分割掩码
            skeleton: 骨架图像（可选）
            organelle_type: 细胞器类型
            
        Returns:
            形态学指标对象
        """
        if mask.max() == 0:
            return MorphologyMetrics()
        
        # 提取基础指标
        basic_metrics = self.basic_extractor.extract_basic_metrics(mask)
        
        # 提取拓扑指标（主要用于连绵型和可变型）
        topology_metrics = {}
        if organelle_type in ['continuous', 'variable']:
            topology_metrics = self.topology_extractor.extract_topology_metrics(mask, skeleton)
        
        # 提取形态特征指标
        shape_metrics = self.shape_extractor.extract_shape_metrics(mask, organelle_type)
        
        # 合并所有指标
        all_metrics = {**basic_metrics, **topology_metrics, **shape_metrics}
        
        # 创建MorphologyMetrics对象
        metrics = MorphologyMetrics(
            count=all_metrics.get('count', 0),
            total_area=all_metrics.get('total_area', 0.0),
            mean_area=all_metrics.get('mean_area', 0.0),
            areas=all_metrics.get('areas', []),
            diameters=all_metrics.get('diameters'),
            perimeters=all_metrics.get('perimeters'),
            compactness=all_metrics.get('compactness'),
            total_length=all_metrics.get('total_length'),
            branch_count=all_metrics.get('branch_count'),
            network_density=all_metrics.get('network_density'),
            skeleton_length=all_metrics.get('skeleton_length'),
            fragmentation_index=all_metrics.get('fragmentation_index'),
            position_preference=all_metrics.get('position_preference')
        )
        
        return metrics
    
    def extract_metrics_for_organelle_type(self, mask: np.ndarray, 
                                         organelle_type: str) -> MorphologyMetrics:
        """
        根据细胞器类型提取相应的指标
        
        Args:
            mask: 分割掩码
            organelle_type: 细胞器类型
            
        Returns:
            形态学指标对象
        """
        # 根据细胞器类型决定是否需要骨架
        skeleton = None
        if organelle_type in ['continuous', 'variable']:
            # 对于连绵型和可变型细胞器，提取骨架
            skeleton = self.topology_extractor._extract_skeleton(mask)
        
        return self.extract_metrics(mask, skeleton, organelle_type)
    
    def get_extractor_info(self) -> Dict[str, Any]:
        """获取提取器信息"""
        return {
            'pixel_size': self.pixel_size,
            'basic_metrics_config': self.basic_extractor.__dict__,
            'topology_metrics_config': self.topology_extractor.__dict__,
            'shape_metrics_config': self.shape_extractor.__dict__
        }