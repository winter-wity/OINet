"""
离散型细胞器分割器测试

测试DiscreteOrganelleSegmenter的基本功能。
"""

import pytest
import numpy as np
from unittest.mock import patch, MagicMock
import sys
import os

# 添加项目路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from models.discrete_organelle_segmenter import DiscreteOrganelleSegmenter
from configs.segmentation_config import SegmentationConfig


class TestDiscreteOrganelleSegmenter:
    """离散型分割器测试类"""
    
    def setup_method(self):
        """测试前设置"""
        # 创建默认配置
        config = SegmentationConfig()
        self.segmenter_config = config.segmentation['discrete'].__dict__
        
    def test_initialization(self):
        """测试分割器初始化"""
        segmenter = DiscreteOrganelleSegmenter(self.segmenter_config)
        
        assert segmenter.primary_method == 'cellpose'
        assert segmenter.fallback_method == 'log'
        assert segmenter.cellpose_diameter == 30
        assert segmenter.min_area == 10
        
    def test_input_validation(self):
        """测试输入验证"""
        segmenter = DiscreteOrganelleSegmenter(self.segmenter_config)
        
        # 有效输入
        valid_image = np.random.randint(0, 255, (100, 100), dtype=np.uint8)
        assert segmenter.validate_input(valid_image) == True
        
        # 无效输入
        assert segmenter.validate_input(None) == False
        assert segmenter.validate_input(np.array([])) == False
        
    def test_image_normalization(self):
        """测试图像归一化"""
        segmenter = DiscreteOrganelleSegmenter(self.segmenter_config)
        
        # 测试uint8图像
        uint8_image = np.array([[0, 127, 255]], dtype=np.uint8)
        normalized = segmenter._normalize_image(uint8_image)
        expected = np.array([[0.0, 127/255, 1.0]], dtype=np.float32)
        np.testing.assert_array_almost_equal(normalized, expected)
        
        # 测试uint16图像
        uint16_image = np.array([[0, 32767, 65535]], dtype=np.uint16)
        normalized = segmenter._normalize_image(uint16_image)
        expected = np.array([[0.0, 32767/65535, 1.0]], dtype=np.float32)
        np.testing.assert_array_almost_equal(normalized, expected)
        
    def test_log_segmentation(self):
        """测试LoG分割"""
        segmenter = DiscreteOrganelleSegmenter(self.segmenter_config)
        
        # 创建包含圆形斑点的测试图像
        image = np.zeros((100, 100), dtype=np.float32)
        # 添加一个亮斑点
        y, x = 50, 50
        for i in range(45, 56):
            for j in range(45, 56):
                if (i - y) ** 2 + (j - x) ** 2 <= 25:  # 半径5的圆
                    image[i, j] = 1.0
        
        mask = segmenter._segment_with_log(image)
        
        # 验证检测到了斑点
        assert mask.max() > 0
        assert mask.dtype == np.uint16
        
    def test_simple_threshold_segmentation(self):
        """测试简单阈值分割"""
        segmenter = DiscreteOrganelleSegmenter(self.segmenter_config)
        
        # 创建二值化测试图像
        image = np.zeros((50, 50), dtype=np.float32)
        image[20:30, 20:30] = 1.0  # 亮区域
        
        mask = segmenter._simple_threshold_segmentation(image)
        
        # 验证分割结果
        assert mask.max() > 0
        assert np.sum(mask > 0) > 0
        
    def test_size_filtering(self):
        """测试尺寸过滤"""
        segmenter = DiscreteOrganelleSegmenter(self.segmenter_config)
        
        # 创建包含不同尺寸区域的掩码
        mask = np.zeros((100, 100), dtype=np.uint16)
        
        # 小区域（应该被过滤掉）
        mask[10:12, 10:12] = 1  # 面积4，小于min_area=10
        
        # 合适尺寸区域（应该保留）
        mask[20:25, 20:25] = 2  # 面积25，在范围内
        
        # 大区域（根据配置可能被过滤）
        # 这里不创建太大的区域，因为默认max_area=10000
        
        filtered_mask = segmenter._filter_by_size(mask)
        
        # 验证小区域被过滤掉
        assert 1 not in filtered_mask
        # 验证合适区域被保留
        assert 2 in filtered_mask
        
    def test_relabel_mask(self):
        """测试掩码重新标记"""
        segmenter = DiscreteOrganelleSegmenter(self.segmenter_config)
        
        # 创建不连续标签的掩码
        mask = np.zeros((50, 50), dtype=np.uint16)
        mask[10:15, 10:15] = 5  # 标签5
        mask[20:25, 20:25] = 10  # 标签10
        mask[30:35, 30:35] = 15  # 标签15
        
        relabeled = segmenter._relabel_mask(mask)
        
        # 验证标签被重新编号为连续的1,2,3
        unique_labels = np.unique(relabeled)
        unique_labels = unique_labels[unique_labels > 0]
        expected_labels = np.array([1, 2, 3])
        np.testing.assert_array_equal(unique_labels, expected_labels)
        
    def test_segment_with_fallback(self):
        """测试使用备选方法进行分割"""
        # 配置为使用LoG作为主要方法
        config = self.segmenter_config.copy()
        config['primary_method'] = 'log'
        
        segmenter = DiscreteOrganelleSegmenter(config)
        
        # 创建测试图像
        image = np.random.rand(50, 50).astype(np.float32)
        
        # 测试分割
        mask = segmenter.segment(image)
        
        # 验证返回了有效掩码
        assert mask.shape == image.shape
        assert mask.dtype == np.uint16
        
    def test_get_segmentation_info(self):
        """测试获取分割器信息"""
        segmenter = DiscreteOrganelleSegmenter(self.segmenter_config)
        
        info = segmenter.get_segmentation_info()
        
        assert info['strategy_type'] == 'discrete'
        assert 'primary_method' in info
        assert 'fallback_method' in info
        assert 'cellpose_available' in info
        assert 'log_parameters' in info
        assert 'postprocessing' in info
        
    def test_required_preprocessing(self):
        """测试获取所需预处理步骤"""
        segmenter = DiscreteOrganelleSegmenter(self.segmenter_config)
        
        required = segmenter.get_required_preprocessing()
        
        assert 'denoising' in required
        assert 'enhancement' in required


if __name__ == '__main__':
    pytest.main([__file__])