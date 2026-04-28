"""
形态学指标数据结构

定义形态学指标的数据模型。
"""

from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
import numpy as np


@dataclass
class MorphologyMetrics:
    """形态学指标数据类"""
    
    # 基础指标
    count: int = 0
    total_area: float = 0.0
    mean_area: float = 0.0
    areas: List[float] = field(default_factory=list)
    
    # 形状指标
    diameters: Optional[List[float]] = None
    perimeters: Optional[List[float]] = None
    compactness: Optional[List[float]] = None
    
    # 拓扑指标（连绵型/可变型）
    total_length: Optional[float] = None
    branch_count: Optional[int] = None
    network_density: Optional[float] = None
    skeleton_length: Optional[float] = None
    
    # 特殊指标
    fragmentation_index: Optional[float] = None  # 线粒体专用
    position_preference: Optional[Dict[str, float]] = None  # 团块型专用
    
    # 统计指标
    area_std: Optional[float] = None
    area_cv: Optional[float] = None  # 变异系数
    
    def __post_init__(self):
        """初始化后计算派生指标"""
        if self.areas:
            self.count = len(self.areas)
            self.total_area = sum(self.areas)
            self.mean_area = self.total_area / self.count if self.count > 0 else 0.0
            
            # 计算统计指标
            if self.count > 1:
                areas_array = np.array(self.areas)
                self.area_std = float(np.std(areas_array))
                self.area_cv = self.area_std / self.mean_area if self.mean_area > 0 else 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式"""
        result = {}
        
        # 基础指标
        result.update({
            'count': self.count,
            'total_area': self.total_area,
            'mean_area': self.mean_area,
            'areas': self.areas
        })
        
        # 形状指标
        if self.diameters is not None:
            result['diameters'] = self.diameters
            result['mean_diameter'] = np.mean(self.diameters) if self.diameters else 0.0
            
        if self.perimeters is not None:
            result['perimeters'] = self.perimeters
            result['mean_perimeter'] = np.mean(self.perimeters) if self.perimeters else 0.0
            
        if self.compactness is not None:
            result['compactness'] = self.compactness
            result['mean_compactness'] = np.mean(self.compactness) if self.compactness else 0.0
        
        # 拓扑指标
        if self.total_length is not None:
            result['total_length'] = self.total_length
            
        if self.branch_count is not None:
            result['branch_count'] = self.branch_count
            
        if self.network_density is not None:
            result['network_density'] = self.network_density
            
        if self.skeleton_length is not None:
            result['skeleton_length'] = self.skeleton_length
        
        # 特殊指标
        if self.fragmentation_index is not None:
            result['fragmentation_index'] = self.fragmentation_index
            
        if self.position_preference is not None:
            result['position_preference'] = self.position_preference
        
        # 统计指标
        if self.area_std is not None:
            result['area_std'] = self.area_std
            
        if self.area_cv is not None:
            result['area_cv'] = self.area_cv
        
        return result
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'MorphologyMetrics':
        """从字典创建指标对象"""
        # 提取基础字段
        kwargs = {}
        basic_fields = ['count', 'total_area', 'mean_area', 'areas']
        for field_name in basic_fields:
            if field_name in data:
                kwargs[field_name] = data[field_name]
        
        # 提取可选字段
        optional_fields = [
            'diameters', 'perimeters', 'compactness',
            'total_length', 'branch_count', 'network_density', 'skeleton_length',
            'fragmentation_index', 'position_preference',
            'area_std', 'area_cv'
        ]
        for field_name in optional_fields:
            if field_name in data:
                kwargs[field_name] = data[field_name]
        
        return cls(**kwargs)
    
    def get_summary_stats(self) -> Dict[str, float]:
        """获取摘要统计信息"""
        stats = {
            'count': self.count,
            'total_area': self.total_area,
            'mean_area': self.mean_area
        }
        
        if self.area_std is not None:
            stats['area_std'] = self.area_std
            
        if self.area_cv is not None:
            stats['area_cv'] = self.area_cv
        
        if self.diameters:
            stats['mean_diameter'] = np.mean(self.diameters)
            stats['diameter_std'] = np.std(self.diameters)
        
        if self.total_length is not None:
            stats['total_length'] = self.total_length
            
        if self.network_density is not None:
            stats['network_density'] = self.network_density
            
        if self.fragmentation_index is not None:
            stats['fragmentation_index'] = self.fragmentation_index
        
        return stats