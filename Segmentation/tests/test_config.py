"""
配置管理测试

测试配置加载、保存和验证功能。
"""

import pytest
import json
import yaml
from pathlib import Path
import tempfile

from ..configs.config_manager import ConfigManager
from ..configs.segmentation_config import SegmentationConfig
from ..configs.organelle_mapping import get_organelle_type, ORGANELLE_TYPE_MAPPING


class TestConfigManager:
    """配置管理器测试类"""
    
    def test_create_default_config(self):
        """测试创建默认配置"""
        config = ConfigManager.create_default_config()
        
        assert isinstance(config, SegmentationConfig)
        assert config.preprocessing is not None
        assert config.segmentation is not None
        assert config.postprocessing is not None
        assert config.metrics is not None
        assert config.visualization is not None
    
    def test_save_and_load_config_yaml(self, temp_output_dir):
        """测试YAML格式配置保存和加载"""
        # 创建配置
        original_config = ConfigManager.create_default_config()
        config_path = temp_output_dir / 'test_config.yaml'
        
        # 保存配置
        ConfigManager.save_config(original_config, config_path, format='yaml')
        assert config_path.exists()
        
        # 加载配置
        loaded_config = ConfigManager.load_config(config_path)
        
        # 验证配置内容
        assert isinstance(loaded_config, SegmentationConfig)
        assert loaded_config.preprocessing.denoising['method'] == \
               original_config.preprocessing.denoising['method']
    
    def test_save_and_load_config_json(self, temp_output_dir):
        """测试JSON格式配置保存和加载"""
        # 创建配置
        original_config = ConfigManager.create_default_config()
        config_path = temp_output_dir / 'test_config.json'
        
        # 保存配置
        ConfigManager.save_config(original_config, config_path, format='json')
        assert config_path.exists()
        
        # 加载配置
        loaded_config = ConfigManager.load_config(config_path)
        
        # 验证配置内容
        assert isinstance(loaded_config, SegmentationConfig)
    
    def test_validate_config_valid(self):
        """测试有效配置验证"""
        config_dict = {
            'preprocessing': {
                'denoising': {'method': 'gaussian'},
                'enhancement': {'method': 'clahe'}
            },
            'segmentation': {
                'discrete': {
                    'strategy_type': 'discrete',
                    'primary_method': 'cellpose'
                }
            },
            'postprocessing': {},
            'metrics': {},
            'visualization': {}
        }
        
        # 应该不抛出异常
        assert ConfigManager.validate_config(config_dict) == True
    
    def test_validate_config_missing_section(self):
        """测试缺少必需部分的配置验证"""
        config_dict = {
            'preprocessing': {},
            # 缺少其他必需部分
        }
        
        with pytest.raises(ValueError, match="Missing required section"):
            ConfigManager.validate_config(config_dict)
    
    def test_load_nonexistent_file(self):
        """测试加载不存在的配置文件"""
        with pytest.raises(FileNotFoundError):
            ConfigManager.load_config('nonexistent_config.yaml')
    
    def test_unsupported_format(self, temp_output_dir):
        """测试不支持的文件格式"""
        config = ConfigManager.create_default_config()
        config_path = temp_output_dir / 'test_config.txt'
        
        with pytest.raises(ValueError, match="Unsupported"):
            ConfigManager.save_config(config, config_path, format='txt')


class TestOrganelleMapping:
    """细胞器映射测试类"""
    
    def test_get_organelle_type_valid(self):
        """测试有效细胞器类型获取"""
        assert get_organelle_type('lysosome') == 'discrete'
        assert get_organelle_type('mitochondria') == 'variable'
        assert get_organelle_type('endoplasmic_reticulum') == 'continuous'
        assert get_organelle_type('golgi_clustered') == 'clustered'
    
    def test_get_organelle_type_invalid(self):
        """测试无效细胞器类型获取"""
        with pytest.raises(ValueError, match="Unknown organelle"):
            get_organelle_type('unknown_organelle')
    
    def test_organelle_mapping_completeness(self):
        """测试细胞器映射的完整性"""
        # 确保所有映射的值都是有效的策略类型
        valid_strategies = ['discrete', 'continuous', 'clustered', 'variable']
        
        for organelle, strategy in ORGANELLE_TYPE_MAPPING.items():
            assert strategy in valid_strategies
            assert isinstance(organelle, str)
            assert len(organelle) > 0