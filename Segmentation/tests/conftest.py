"""
pytest配置文件

提供测试夹具和通用测试工具。
"""

import pytest
import numpy as np
from typing import Dict
from pathlib import Path
import tempfile
import shutil

from ..configs.config_manager import ConfigManager
from ..configs.segmentation_config import SegmentationConfig


@pytest.fixture
def sample_image():
    """生成示例图像"""
    return np.random.randint(0, 256, (256, 256), dtype=np.uint8)


@pytest.fixture
def sample_channels():
    """生成示例细胞器通道"""
    channels = {}
    organelles = ['lysosome', 'mitochondria', 'endoplasmic_reticulum', 
                 'golgi_clustered', 'nucleus_discrete']
    
    for organelle in organelles:
        channels[organelle] = np.random.randint(0, 256, (256, 256), dtype=np.uint8)
    
    return channels


@pytest.fixture
def sample_mask():
    """生成示例分割掩码"""
    mask = np.zeros((256, 256), dtype=np.uint8)
    
    # 添加一些随机的连通域
    for i in range(5):
        x, y = np.random.randint(50, 200, 2)
        size = np.random.randint(10, 30)
        mask[y:y+size, x:x+size] = i + 1
    
    return mask


@pytest.fixture
def default_config():
    """获取默认配置"""
    return ConfigManager.create_default_config()


@pytest.fixture
def temp_config_file():
    """创建临时配置文件"""
    temp_dir = tempfile.mkdtemp()
    config_path = Path(temp_dir) / 'test_config.yaml'
    
    # 创建默认配置并保存
    config = ConfigManager.create_default_config()
    ConfigManager.save_config(config, config_path)
    
    yield config_path
    
    # 清理
    shutil.rmtree(temp_dir)


@pytest.fixture
def temp_output_dir():
    """创建临时输出目录"""
    temp_dir = tempfile.mkdtemp()
    yield Path(temp_dir)
    shutil.rmtree(temp_dir)


class TestDataGenerator:
    """测试数据生成器"""
    
    @staticmethod
    def generate_discrete_organelle_image(size: tuple = (256, 256), 
                                        num_objects: int = 20) -> np.ndarray:
        """生成离散型细胞器图像"""
        image = np.zeros(size, dtype=np.uint8)
        
        for _ in range(num_objects):
            x = np.random.randint(10, size[1] - 10)
            y = np.random.randint(10, size[0] - 10)
            radius = np.random.randint(3, 8)
            
            # 创建圆形对象
            yy, xx = np.ogrid[:size[0], :size[1]]
            mask = (xx - x) ** 2 + (yy - y) ** 2 <= radius ** 2
            image[mask] = np.random.randint(100, 255)
        
        return image
    
    @staticmethod
    def generate_continuous_organelle_image(size: tuple = (256, 256)) -> np.ndarray:
        """生成连绵型细胞器图像"""
        image = np.zeros(size, dtype=np.uint8)
        
        # 生成网络状结构
        for _ in range(10):
            start_x = np.random.randint(0, size[1])
            start_y = np.random.randint(0, size[0])
            
            # 随机游走生成网络
            x, y = start_x, start_y
            for _ in range(50):
                if 0 <= x < size[1] and 0 <= y < size[0]:
                    image[y, x] = np.random.randint(150, 255)
                
                # 随机移动
                dx = np.random.randint(-2, 3)
                dy = np.random.randint(-2, 3)
                x += dx
                y += dy
        
        return image
    
    @staticmethod
    def generate_clustered_organelle_image(size: tuple = (256, 256),
                                         num_clusters: int = 3) -> np.ndarray:
        """生成团块型细胞器图像"""
        image = np.zeros(size, dtype=np.uint8)
        
        for _ in range(num_clusters):
            center_x = np.random.randint(50, size[1] - 50)
            center_y = np.random.randint(50, size[0] - 50)
            cluster_size = np.random.randint(30, 60)
            
            # 创建椭圆形团块
            yy, xx = np.ogrid[:size[0], :size[1]]
            ellipse_mask = ((xx - center_x) / cluster_size) ** 2 + \
                          ((yy - center_y) / (cluster_size * 0.7)) ** 2 <= 1
            
            image[ellipse_mask] = np.random.randint(120, 255)
        
        return image


@pytest.fixture
def test_data_generator():
    """测试数据生成器夹具"""
    return TestDataGenerator()