#!/usr/bin/env python3
"""
解混-分割桥接脚本

将训练好的解混模型和分割管道连接起来：
1. 加载训练好的解混模型
2. 处理28通道原始图像 → 7通道解混输出
3. 数据格式转换：PyTorch张量 → Numpy数组 → uint8格式
4. 通道映射：7通道 → 6个细胞器字典
5. 传入分割管道进行处理

数据流：
原始图像(28通道) → 解混模型 → 隐变量z(7通道) → 格式转换 → 细胞器字典 → 分割结果
"""

import os
import sys
from pathlib import Path
import torch
import numpy as np
from typing import Dict, Tuple, Optional, List, Any, Union
import matplotlib.pyplot as plt
from aicsimageio import AICSImage

# 添加模块路径
project_root = str(Path(__file__).resolve().parent)
unmixing_path = os.path.join(project_root, "Unmixing")
if project_root not in sys.path:
    sys.path.insert(0, project_root)
if unmixing_path not in sys.path:
    sys.path.insert(0, unmixing_path)

from model import OrganelleAutoencoder, build_model_from_checkpoint
from Segmentation.pipeline.segmentation_pipeline import OrganelleSegmentationPipeline
from Segmentation.configs.segmentation_config import SegmentationConfig
from Segmentation.configs.pipeline_profiles import build_runtime_segmentation_config


class UnmixingSegmentationBridge:
    """解混-分割桥接器"""

    DISCRETE_ORGANELLES = {"lysosome", "peroxisome", "lipid_droplet"}
    STRUCTURAL_ORGANELLES = {"endoplasmic_reticulum", "golgi_clustered", "mitochondria"}
    
    def __init__(self, 
                 unmixing_model_path: Union[str, List[str]],
                 device: str = 'auto',
                 normalize_value: float = 3373.0,
                 initialize_segmentation_pipeline: bool = True,
                 segmentation_profile: str = 'baseline'):
        """
        初始化桥接器
        
        Args:
            unmixing_model_path: 训练好的解混模型权重路径，或候选路径列表
            device: 计算设备 ('cuda', 'cpu', 'auto')
            normalize_value: 原始数据归一化系数
        """
        self.normalize_value = normalize_value
        self.segmentation_profile = (segmentation_profile or 'baseline').lower()
        
        # 设备选择
        if device == 'auto':
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device
        
        print(f"使用设备: {self.device}")

        self.unmixing_model_paths = self._resolve_unmixing_model_paths(unmixing_model_path)
        self.unmixing_model = None
        self.unmixing_model_path = None
        self.selected_unmixing_model_path = None
        self.selected_unmixing_model_preview = None
        self.last_unmixing_diagnostics = None
        self.segmentation_pipeline = None

        # 先加载优先级最高的候选模型，后续会基于输入自动选择更稳的一版。
        self._ensure_unmixing_model_loaded(self.unmixing_model_paths[0])
        
        # 初始化分割管道
        if initialize_segmentation_pipeline:
            self.segmentation_pipeline = self._initialize_segmentation_pipeline()
        
        # 定义通道映射（7通道 → 6个细胞器 + 1个噪声通道）
        self.channel_mapping = {
            0: 'lysosome',           # 溶酶体
            1: 'peroxisome',         # 过氧化物酶体  
            2: 'lipid_droplet',      # 脂滴
            3: 'endoplasmic_reticulum',  # 内质网
            4: 'golgi_clustered',    # 高尔基体（团块型）
            5: 'mitochondria',       # 线粒体
            # 通道6为噪声通道，丢弃
        }
        
        print(f"[OK] 桥接器初始化完成")
        print(f"  解混模型候选数: {len(self.unmixing_model_paths)}")
        print(f"  当前预加载模型: {self.unmixing_model_path}")
        print(f"  通道映射: {len(self.channel_mapping)} 个细胞器")
        if self.segmentation_pipeline is not None:
            print(f"  分割GPU: {'开启' if self._should_use_segmentation_gpu() else '关闭'}")
            discrete_strategy = self.segmentation_pipeline.get_config().segmentation['discrete']
            print(
                f"  离散型分割: primary={discrete_strategy.primary_method}, "
                f"fallback={discrete_strategy.fallback_method}"
            )
        else:
            print("  分割GPU: skipped (unmixing-only mode)")

    def _resolve_unmixing_model_paths(self,
                                      model_path_or_paths: Union[str, List[str], Tuple[str, ...]]) -> List[str]:
        """解析并去重可用的解混模型路径列表。"""
        if isinstance(model_path_or_paths, (list, tuple)):
            candidate_paths = [str(path) for path in model_path_or_paths]
        else:
            candidate_paths = [str(model_path_or_paths)]

        available_paths: List[str] = []
        seen = set()
        for path in candidate_paths:
            if not path or path in seen:
                continue
            seen.add(path)
            if os.path.exists(path):
                available_paths.append(path)

        if not available_paths:
            raise FileNotFoundError(f"模型文件不存在: {candidate_paths}")

        return available_paths

    def _load_unmixing_model(self, model_path: str) -> OrganelleAutoencoder:
        """加载训练好的解混模型"""
        print(f"加载解混模型: {model_path}")
        
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"模型文件不存在: {model_path}")
        
        model, metadata = build_model_from_checkpoint(model_path, map_location=self.device)
        model = model.to(self.device)
        model.eval()

        model_config = metadata.get("model_config", {})
        if model_config:
            print(
                "  model config: "
                f"in={model_config.get('in_channels')}, "
                f"latent={model_config.get('latent_channels')}, "
                f"base={model_config.get('base_filters')}, "
                f"norm={model_config.get('norm_type')}"
            )
        if metadata.get("epoch") is not None:
            print(f"  checkpoint epoch: {metadata['epoch']}")
        
        print(f"[OK] 解混模型加载成功")
        return model

    def _ensure_unmixing_model_loaded(self, model_path: str):
        """确保指定路径的解混模型已经加载到当前桥接器中。"""
        if self.unmixing_model is not None and self.unmixing_model_path == model_path:
            return

        self.unmixing_model = self._load_unmixing_model(model_path)
        self.unmixing_model_path = model_path
    
    def _initialize_segmentation_pipeline(self) -> OrganelleSegmentationPipeline:
        """初始化分割管道"""
        print("初始化分割管道...")
        
        config = self._build_segmentation_config()
        pipeline = OrganelleSegmentationPipeline(config)
        
        print(f"[OK] 分割管道初始化完成")
        return pipeline

    def _should_use_segmentation_gpu(self) -> bool:
        """根据当前桥接设备判断分割模型是否应启用GPU。"""
        return self.device == 'cuda' and torch.cuda.is_available()

    def _build_segmentation_config(self) -> SegmentationConfig:
        """
        构建与当前桥接设备一致的分割配置。

        这里显式把 GPU 开关传给各个分割策略，避免 `--device cuda`
        只作用于解混模型，而 Cellpose / U-Net 仍然沿用 CPU 默认值。
        """
        use_gpu = self._should_use_segmentation_gpu()
        config = build_runtime_segmentation_config(use_gpu, profile=self.segmentation_profile)
        print(
            f"  segmentation profile: {self.segmentation_profile}, "
            f"requested={self.device}, cuda_available={torch.cuda.is_available()}, use_gpu={use_gpu}"
        )
        print("  discrete strategies: lysosome=log, peroxisome=log, lipid_droplet=cellpose")
        return config

        config = SegmentationConfig()
        config.postprocessing.apply_opening = False
        config.postprocessing.apply_closing = False
        config.postprocessing.remove_small_objects = False
        config.postprocessing.fill_holes = False
        config.postprocessing.apply_size_filter = False

        for strategy_name in ('discrete', 'continuous', 'clustered', 'variable'):
            strategy = config.segmentation.get(strategy_name)
            if strategy is None:
                continue
            strategy.parameters['use_gpu'] = use_gpu

        discrete_strategy = config.segmentation.get('discrete')
        if discrete_strategy is not None:
            discrete_strategy.primary_method = 'cellpose'
            discrete_strategy.fallback_method = 'log'
            discrete_strategy.parameters['organelle_method_overrides'] = {
                'lysosome': {
                    'primary_method': 'log',
                    'fallback_method': 'log',
                    'parameters': {
                        'log_sigma_min': 0.8,
                        'log_sigma_max': 7.0,
                        'log_num_sigma': 8,
                        'log_threshold': 0.035,
                        'threshold_method': 'triangle',
                        'min_area': 4,
                        'max_area': 1200,
                        'morphology_kernel_size': 1,
                        'apply_opening': False,
                        'apply_closing': False
                    }
                },
                'peroxisome': {
                    'primary_method': 'log',
                    'fallback_method': 'log',
                    'parameters': {
                        'log_sigma_min': 0.8,
                        'log_sigma_max': 6.0,
                        'log_num_sigma': 7,
                        'log_threshold': 0.09,
                        'threshold_method': 'otsu',
                        'min_area': 10,
                        'max_area': 1500,
                        'morphology_kernel_size': 1,
                        'apply_opening': False,
                        'apply_closing': False
                    }
                },
                'lipid_droplet': {
                    'primary_method': 'cellpose',
                    'fallback_method': 'log',
                    'parameters': {
                        'cellpose_diameter': 24,
                        'min_area': 12,
                        'max_area': 5000
                    }
                }
            }

        continuous_strategy = config.segmentation.get('continuous')
        if continuous_strategy is not None:
            continuous_strategy.fallback_method = 'tubeness'
            continuous_strategy.parameters.update({
                'threshold': 0.35,
                'tubeness_sigma_min': 1.0,
                'tubeness_sigma_max': 6.0,
                'tubeness_sigma_step': 1.0,
                'background_subtraction': True,
                'background_sigma': 24.0,
                'tubeness_threshold': 0.10,
                'tubeness_percentile': 90.0,
                'tubeness_intensity_weight': 0.08,
                'tubeness_support_threshold': 0.03,
                'tubeness_support_threshold_method': 'mean',
                'tubeness_support_threshold_scale': 0.65,
                'tubeness_closing_radius': 2,
                'tubeness_dilation_radius': 0,
                'semantic_mask': True,
                'morphology_kernel_size': 1,
                'apply_opening': False,
                'apply_closing': False,
                'min_area': 150
            })

        clustered_strategy = config.segmentation.get('clustered')
        if clustered_strategy is not None:
            clustered_strategy.primary_method = 'threshold'
            clustered_strategy.fallback_method = 'threshold'
            clustered_strategy.parameters.update({
                'threshold_method': 'triangle',
                'morphology_kernel_size': 2,
                'apply_opening': True,
                'apply_closing': True,
                'opening_iterations': 1,
                'closing_iterations': 2,
                'min_area': 120,
                'max_area': 80000,
                'max_objects': 2,
                'border_margin': 18,
                'min_component_mean_intensity': 0.12
            })

        variable_strategy = config.segmentation.get('variable')
        if variable_strategy is not None:
            variable_strategy.parameters.update({
                'min_area': 100,
                'morphology_kernel_size': 1,
                'discrete_params': {
                    'cellpose_diameter': 18,
                    'log_sigma_min': 0.8,
                    'log_sigma_max': 8.0,
                    'threshold_method': 'triangle'
                },
                'continuous_params': {
                    'threshold': 0.25,
                    'skeleton_method': 'zhang',
                    'network_method': 'tubeness',
                    'force_network_method': True,
                    'tubeness_sigma_min': 0.8,
                    'tubeness_sigma_max': 5.0,
                    'tubeness_sigma_step': 0.8,
                    'background_subtraction': True,
                    'background_sigma': 20.0,
                    'tubeness_threshold': 0.10,
                    'tubeness_percentile': 90.0,
                    'tubeness_intensity_weight': 0.10,
                    'tubeness_support_threshold': 0.03,
                    'tubeness_support_threshold_method': 'mean',
                    'tubeness_support_threshold_scale': 0.75,
                    'tubeness_closing_radius': 1,
                    'tubeness_dilation_radius': 0,
                    'semantic_mask': True
                }
            })

        print(
            f"  分割设备配置: requested={self.device}, "
            f"cuda_available={torch.cuda.is_available()}, "
            f"use_gpu={use_gpu}"
        )
        print("  离散型按细胞器策略: lysosome=log, peroxisome=log, lipid_droplet=cellpose")

        return config
    
    def _preprocess_input(self, raw_image: np.ndarray) -> torch.Tensor:
        """
        预处理输入图像
        
        Args:
            raw_image: 原始28通道图像 (H, W, 28) 或 (28, H, W)
            
        Returns:
            torch.Tensor: 预处理后的张量 (1, 28, H, W)
        """
        # 确保维度顺序为 (C, H, W)
        if raw_image.shape[-1] == 28:  # (H, W, 28)
            raw_image = raw_image.transpose(2, 0, 1)  # → (28, H, W)
        
        # 归一化到 [0, 1]
        raw_image = raw_image.astype(np.float32) / self.normalize_value
        raw_image = np.clip(raw_image, 0, 1)
        
        # 转换为PyTorch张量并添加batch维度
        tensor = torch.from_numpy(raw_image).unsqueeze(0)  # (1, 28, H, W)
        tensor = tensor.to(self.device)
        
        return tensor

    def _extract_model_selection_preview(self,
                                         input_tensor: torch.Tensor,
                                         preview_size: int = 256) -> torch.Tensor:
        """
        提取中心预览 patch 用于模型选择。

        用小 patch 评估候选 checkpoint，可避免每次把整图完整推一遍。
        """
        _, _, height, width = input_tensor.shape
        if height <= preview_size or width <= preview_size:
            return input_tensor

        y_start = max(0, (height - preview_size) // 2)
        x_start = max(0, (width - preview_size) // 2)
        return input_tensor[:, :, y_start:y_start + preview_size, x_start:x_start + preview_size]
    
    def _unmix_image(self, input_tensor: torch.Tensor) -> torch.Tensor:
        """
        使用解混模型处理图像
        
        Args:
            input_tensor: 输入张量 (1, 28, H, W)
            
        Returns:
            torch.Tensor: 隐变量 z (1, 7, H, W)
        """
        with torch.no_grad():
            _, z_latent = self.unmixing_model(input_tensor)
        
        return z_latent

    def _collect_unmixing_diagnostics(self, z_latent: torch.Tensor) -> Dict[str, Any]:
        """提取解混 latent 的基础诊断统计。"""
        z_cpu = z_latent.detach().cpu()
        channel_means = z_cpu.mean(dim=(0, 2, 3)).tolist()
        channel_maxs = z_cpu.amax(dim=(0, 2, 3)).tolist()

        thresholds = (1e-3, 0.01, 0.03, 0.05)
        nonzero_ratios = {
            f"nz@{threshold:g}": (
                (z_cpu > threshold).float().mean(dim=(0, 2, 3)).tolist()
            )
            for threshold in thresholds
        }

        return {
            'latent_min': float(z_cpu.min()),
            'latent_max': float(z_cpu.max()),
            'latent_mean': float(z_cpu.mean()),
            'channel_means': channel_means,
            'channel_maxs': channel_maxs,
            'nonzero_ratios': nonzero_ratios,
        }

    def _score_unmixing_candidate(self,
                                  organelle_channels: Dict[str, np.ndarray],
                                  diagnostics: Dict[str, Any]) -> float:
        """
        给解混候选结果打分。

        思路：
        - 离散型通道希望不是全零，也不要把整张图都点亮。
        - 结构型通道允许更大前景占比，但仍应保留一定背景。
        - 如果 organelle 通道整体能量过低或完全塌缩，要明显降分。
        """
        score = 0.0

        for organelle_name in self.DISCRETE_ORGANELLES:
            channel = organelle_channels.get(organelle_name)
            if channel is None:
                continue
            foreground_ratio = float(np.mean(channel > 0))
            channel_max = float(channel.max())
            score += self._range_score(foreground_ratio, low=0.01, high=0.40)
            score += min(1.0, channel_max / 128.0)

        for organelle_name in self.STRUCTURAL_ORGANELLES:
            channel = organelle_channels.get(organelle_name)
            if channel is None:
                continue
            foreground_ratio = float(np.mean(channel > 0))
            channel_max = float(channel.max())
            score += self._range_score(foreground_ratio, low=0.35, high=0.98)
            score += min(1.0, channel_max / 128.0)

        organelle_means = diagnostics['channel_means'][:len(self.channel_mapping)]
        active_channels = sum(mean_value > 0.01 for mean_value in organelle_means)
        score += active_channels

        noise_channel_mean = diagnostics['channel_means'][len(self.channel_mapping)] \
            if len(diagnostics['channel_means']) > len(self.channel_mapping) else 0.0
        mean_organelle_mean = float(np.mean(organelle_means)) if organelle_means else 0.0
        if mean_organelle_mean > 0:
            noise_ratio = noise_channel_mean / max(mean_organelle_mean, 1e-6)
            score -= max(0.0, noise_ratio - 3.0) * 0.5

        return float(score)

    @staticmethod
    def _range_score(value: float, low: float, high: float) -> float:
        """简单区间打分：区间内得分高，过低或过高都会降分。"""
        if low <= value <= high:
            return 1.0
        if value < low:
            return max(0.0, value / max(low, 1e-6))
        return max(0.0, 1.0 - (value - high) / max(1.0 - high, 1e-6))

    def _select_unmixing_model_for_input(self, input_tensor: torch.Tensor):
        """基于中心预览 patch 选择当前输入最稳的解混 checkpoint。"""
        if len(self.unmixing_model_paths) == 1:
            self.selected_unmixing_model_path = self.unmixing_model_paths[0]
            self._ensure_unmixing_model_loaded(self.selected_unmixing_model_path)
            return

        if self.selected_unmixing_model_path is not None:
            self._ensure_unmixing_model_loaded(self.selected_unmixing_model_path)
            return

        preview_tensor = self._extract_model_selection_preview(input_tensor)
        candidate_results = []

        print("   选择解混 checkpoint...")
        for model_path in self.unmixing_model_paths:
            self._ensure_unmixing_model_loaded(model_path)
            z_preview = self._unmix_image(preview_tensor)
            diagnostics = self._collect_unmixing_diagnostics(z_preview)
            organelle_channels = self._convert_to_segmentation_format(z_preview)
            score = self._score_unmixing_candidate(organelle_channels, diagnostics)
            candidate_results.append({
                'path': model_path,
                'score': score,
                'diagnostics': diagnostics,
            })
            print(
                f"     - {os.path.basename(model_path)}: "
                f"score={score:.3f}, z_range=[{diagnostics['latent_min']:.4f}, {diagnostics['latent_max']:.4f}]"
            )

        best_candidate = max(candidate_results, key=lambda item: item['score'])
        self.selected_unmixing_model_path = best_candidate['path']
        self.selected_unmixing_model_preview = best_candidate
        self._ensure_unmixing_model_loaded(self.selected_unmixing_model_path)
        print(f"   选中 checkpoint: {self.selected_unmixing_model_path}")

    def _is_usable_unmixing_result(self,
                                   organelle_channels: Dict[str, np.ndarray],
                                   diagnostics: Dict[str, Any]) -> bool:
        """判断当前解混结果是否明显退化。"""
        if diagnostics['latent_max'] <= 0.01:
            return False

        active_channels = 0
        for organelle_name, channel in organelle_channels.items():
            if int(channel.max()) > 0:
                active_channels += 1

        return active_channels >= 3

    def _run_unmixing_with_fallback(self,
                                    input_tensor: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, Any], str]:
        """
        运行解混推理，并在结果明显退化时自动尝试其他 checkpoint。
        """
        self._select_unmixing_model_for_input(input_tensor)

        candidate_order = [self.selected_unmixing_model_path] + [
            path for path in self.unmixing_model_paths if path != self.selected_unmixing_model_path
        ]

        best_result = None
        for attempt_idx, model_path in enumerate(candidate_order):
            self._ensure_unmixing_model_loaded(model_path)
            z_latent = self._unmix_image(input_tensor)
            diagnostics = self._collect_unmixing_diagnostics(z_latent)
            organelle_channels = self._convert_to_segmentation_format(z_latent)
            score = self._score_unmixing_candidate(organelle_channels, diagnostics)

            result = {
                'z_latent': z_latent,
                'diagnostics': diagnostics,
                'organelle_channels': organelle_channels,
                'path': model_path,
                'score': score,
            }
            if best_result is None or score > best_result['score']:
                best_result = result

            usable = self._is_usable_unmixing_result(organelle_channels, diagnostics)
            print(
                f"   解混候选[{attempt_idx + 1}/{len(candidate_order)}]: "
                f"{os.path.basename(model_path)}, score={score:.3f}, "
                f"usable={usable}, z_range=[{diagnostics['latent_min']:.4f}, {diagnostics['latent_max']:.4f}]"
            )
            if usable:
                self.last_unmixing_diagnostics = diagnostics
                return z_latent, diagnostics, model_path

        self.last_unmixing_diagnostics = best_result['diagnostics'] if best_result else None
        return best_result['z_latent'], best_result['diagnostics'], best_result['path']
    
    def _convert_to_segmentation_format(self, z_latent: torch.Tensor) -> Dict[str, np.ndarray]:
        """
        将解混输出转换为分割管道输入格式
        
        Args:
            z_latent: 隐变量张量 (1, 7, H, W)
            
        Returns:
            Dict[str, np.ndarray]: 细胞器字典，值为uint8格式 (H, W)
        """
        # 转换为numpy数组并移除batch维度
        z_numpy = z_latent.cpu().numpy().squeeze(0)  # (7, H, W)
        
        # 创建细胞器字典
        organelle_channels = {}
        
        for channel_idx, organelle_name in self.channel_mapping.items():
            channel_data = z_numpy[channel_idx]  # (H, W)

            if organelle_name in self.DISCRETE_ORGANELLES:
                normalized = self._normalize_discrete_channel(channel_data)
            else:
                normalized = self._normalize_structural_channel(channel_data)

            organelle_channels[organelle_name] = normalized
        
        return organelle_channels

    def _normalize_discrete_channel(self, channel_data: np.ndarray) -> np.ndarray:
        """
        Conservative normalization for punctate/discrete organelles.

        These channels feed Cellpose/LoG-style detectors, so weak mid-tone haze
        and tiny residual peaks should be suppressed aggressively.
        """
        positive_pixels = channel_data[channel_data > 0]
        if positive_pixels.size == 0:
            return np.zeros_like(channel_data, dtype=np.uint8)

        low = np.percentile(positive_pixels, 20.0)
        high = np.percentile(positive_pixels, 99.7)
        if high <= low:
            return np.zeros_like(channel_data, dtype=np.uint8)

        normalized = np.clip(channel_data, low, high)
        normalized = (normalized - low) / (high - low)
        normalized = np.power(normalized, 1.4)
        normalized[normalized < 0.22] = 0.0

        return (normalized * 255).astype(np.uint8)

    def _normalize_structural_channel(self, channel_data: np.ndarray) -> np.ndarray:
        """Percentile normalization for diffuse/network-like channels."""
        positive_pixels = channel_data[channel_data > 0]
        if positive_pixels.size == 0:
            return np.zeros_like(channel_data, dtype=np.uint8)

        low = np.percentile(positive_pixels, 5.0)
        high = np.percentile(positive_pixels, 99.5)
        if high <= low:
            return np.zeros_like(channel_data, dtype=np.uint8)

        normalized = np.clip(channel_data, low, high)
        normalized = (normalized - low) / (high - low)
        normalized[normalized < 0.08] = 0.0

        return (normalized * 255).astype(np.uint8)

    def _save_unmixed_channels(self,
                               organelle_channels: Dict[str, np.ndarray],
                               output_dir: str):
        """Save unmixing channel previews."""
        channels_dir = os.path.join(output_dir, "unmixed_channels")
        os.makedirs(channels_dir, exist_ok=True)

        for organelle_name, channel_data in organelle_channels.items():
            npy_path = os.path.join(channels_dir, f"{organelle_name}.npy")
            raw_png_path = os.path.join(channels_dir, f"{organelle_name}_raw.png")
            np.save(npy_path, channel_data)
            plt.imsave(raw_png_path, channel_data, cmap='gray')

            channel_path = os.path.join(channels_dir, f"{organelle_name}.png")
            plt.figure(figsize=(8, 8))
            plt.imshow(channel_data, cmap='gray')
            plt.title(f"{organelle_name} Channel")
            plt.colorbar()
            plt.savefig(channel_path, dpi=150, bbox_inches='tight')
            plt.close()

    def run_unmixing_only(self,
                          raw_image: np.ndarray,
                          save_results: bool = True,
                          output_dir: str = "unmixing_only_results") -> Dict[str, Any]:
        """Run only the unmixing stage and return latent diagnostics."""
        print("=" * 60)
        print("Start unmixing-only evaluation")
        print("=" * 60)

        print("1. Preprocess input...")
        input_tensor = self._preprocess_input(raw_image)
        print(f"   Input shape: {input_tensor.shape}")
        print(f"   Input range: [{input_tensor.min():.4f}, {input_tensor.max():.4f}]")

        print("2. Run unmixing...")
        z_latent, unmixing_diagnostics, selected_model_path = self._run_unmixing_with_fallback(input_tensor)
        organelle_channels = self._convert_to_segmentation_format(z_latent)
        print(f"   Latent shape: {z_latent.shape}")
        print(f"   Latent range: [{z_latent.min():.4f}, {z_latent.max():.4f}]")
        print(f"   Selected model: {selected_model_path}")
        print(
            f"   organelle latent mean: "
            f"{', '.join(f'c{i}={value:.3f}' for i, value in enumerate(unmixing_diagnostics['channel_means'][:6]))}"
        )

        latent_array = z_latent.detach().cpu().numpy().squeeze(0)

        if save_results:
            os.makedirs(output_dir, exist_ok=True)
            self._save_unmixed_channels(organelle_channels, output_dir)
            np.save(os.path.join(output_dir, "latent.npy"), latent_array)
            print(f"   Saved outputs to: {output_dir}")

        return {
            'organelle_channels': organelle_channels,
            'z_latent': latent_array,
            'selected_unmixing_model_path': selected_model_path,
            'unmixing_diagnostics': unmixing_diagnostics,
        }
    
    def process_image(self, 
                     raw_image: np.ndarray,
                     save_results: bool = True,
                     output_dir: str = "bridge_results") -> Dict:
        """
        处理单张图像的完整流程
        
        Args:
            raw_image: 原始28通道图像
            save_results: 是否保存结果
            output_dir: 结果保存目录
            
        Returns:
            Dict: 处理结果
        """
        print("="*60)
        print("开始解混-分割联合处理")
        print("="*60)
        
        # 1. 预处理输入
        print("1. 预处理输入图像...")
        input_tensor = self._preprocess_input(raw_image)
        print(f"   输入形状: {input_tensor.shape}")
        print(f"   输入范围: [{input_tensor.min():.4f}, {input_tensor.max():.4f}]")
        
        # 2. 解混处理
        print("2. 解混处理...")
        z_latent, unmixing_diagnostics, selected_model_path = self._run_unmixing_with_fallback(input_tensor)
        print(f"   隐变量形状: {z_latent.shape}")
        print(f"   隐变量范围: [{z_latent.min():.4f}, {z_latent.max():.4f}]")
        print(f"   选用模型: {selected_model_path}")
        print(
            f"   organelle latent mean: "
            f"{', '.join(f'c{i}={value:.3f}' for i, value in enumerate(unmixing_diagnostics['channel_means'][:6]))}"
        )
        
        # 3. 格式转换
        print("3. 转换为分割输入格式...")
        organelle_channels = self._convert_to_segmentation_format(z_latent)
        print(f"   细胞器通道数: {len(organelle_channels)}")
        for name, channel in organelle_channels.items():
            print(f"   {name}: {channel.shape}, 范围[{channel.min()}, {channel.max()}]")
        
        # 4. 分割处理
        print("4. 分割处理...")
        segmentation_results = self.segmentation_pipeline.process_channels(organelle_channels)
        
        # 统计分割结果
        total_objects = 0
        for organelle_name, result in segmentation_results.items():
            if 'masks' in result and result['masks'] is not None:
                num_objects = len(np.unique(result['masks'])) - 1  # 减去背景
                total_objects += num_objects
                print(f"   {organelle_name}: {num_objects} 个对象")
        
        print(f"   总计检测对象: {total_objects}")
        
        # 5. 保存结果
        if save_results:
            print("5. 保存结果...")
            self._save_results(organelle_channels, segmentation_results, output_dir)
        
        print("="*60)
        print("[OK] 联合处理完成")
        print("="*60)
        
        return {
            'organelle_channels': organelle_channels,
            'segmentation_results': segmentation_results,
            'total_objects': total_objects,
            'selected_unmixing_model_path': selected_model_path,
            'unmixing_diagnostics': unmixing_diagnostics
        }
    
    def _save_results(self, 
                     organelle_channels: Dict[str, np.ndarray],
                     segmentation_results: Dict,
                     output_dir: str):
        """保存处理结果"""
        os.makedirs(output_dir, exist_ok=True)
        
        # 保存解混后的细胞器通道
        self._save_unmixed_channels(organelle_channels, output_dir)
        
        # 保存分割结果
        masks_dir = os.path.join(output_dir, "segmentation_masks")
        raw_masks_dir = os.path.join(output_dir, "segmentation_masks_raw")
        skeletons_dir = os.path.join(output_dir, "network_skeletons")
        os.makedirs(masks_dir, exist_ok=True)
        os.makedirs(raw_masks_dir, exist_ok=True)
        os.makedirs(skeletons_dir, exist_ok=True)
        
        for organelle_name, result in segmentation_results.items():
            if 'masks' in result and result['masks'] is not None:
                mask = result['masks']
                raw_npy_path = os.path.join(raw_masks_dir, f"{organelle_name}_mask.npy")
                raw_png_path = os.path.join(raw_masks_dir, f"{organelle_name}_mask_binary.png")
                np.save(raw_npy_path, mask.astype(np.uint16))
                plt.imsave(raw_png_path, (mask > 0).astype(np.uint8) * 255, cmap='gray')

                mask_path = os.path.join(masks_dir, f"{organelle_name}_mask.png")
                plt.figure(figsize=(8, 8))
                plt.imshow(mask, cmap='tab20')
                plt.title(f"{organelle_name} Segmentation")
                plt.colorbar()
                plt.savefig(mask_path, dpi=150, bbox_inches='tight')
                plt.close()

            if result.get('skeleton') is not None:
                skeleton = result['skeleton'].astype(np.uint8)
                skeleton_npy_path = os.path.join(skeletons_dir, f"{organelle_name}_skeleton.npy")
                skeleton_png_path = os.path.join(skeletons_dir, f"{organelle_name}_skeleton.png")
                np.save(skeleton_npy_path, skeleton)
                plt.imsave(skeleton_png_path, skeleton * 255, cmap='gray')
        
        print(f"   结果已保存到: {output_dir}")


def load_test_image(data_path: str, timepoint: int = 0) -> np.ndarray:
    """
    加载测试图像
    
    Args:
        data_path: 数据文件路径
        timepoint: 时间点索引
        
    Returns:
        np.ndarray: 28通道图像 (H, W, 28)
    """
    print(f"加载测试图像: {data_path}")
    print(f"时间点: {timepoint}")
    
    img = AICSImage(data_path)
    image_data = img.get_image_data("CYX", T=timepoint)  # (C, Y, X) = (28, H, W)
    
    # 转换为 (H, W, C) 格式
    image_data = image_data.transpose(1, 2, 0)  # (H, W, 28)
    
    print(f"图像形状: {image_data.shape}")
    print(f"数据范围: [{image_data.min()}, {image_data.max()}]")
    
    return image_data


def main():
    """主函数：演示解混-分割联合流程"""
    
    # 配置路径
    project_root = r"G:\OINet"
    
    # 解混模型路径（使用最佳模型）
    checkpoints_dir = os.path.join(project_root, "Unmixing", "checkpoints")
    model_paths = [
        os.path.join(checkpoints_dir, "baseline_model.pth"),
        os.path.join(checkpoints_dir, "draft_model.pth"),
    ]
    
    # 选择存在的模型文件
    available_model_paths = [path for path in model_paths if os.path.exists(path)]
    
    if not available_model_paths:
        print("[ERROR] 未找到训练好的模型文件")
        print("请先训练解混模型或检查路径:")
        for path in model_paths:
            print(f"  {path}")
        return
    
    # 测试数据路径
    data_folder = os.path.join(project_root, "Dateset", "细胞器互作数据集")
    raw_data_path = os.path.join(data_folder, "原始数据.czi")
    
    if not os.path.exists(raw_data_path):
        print(f"[ERROR] 测试数据不存在: {raw_data_path}")
        return
    
    try:
        # 1. 初始化桥接器
        print("初始化解混-分割桥接器...")
        bridge = UnmixingSegmentationBridge(
            unmixing_model_path=available_model_paths,
            device='auto',
            normalize_value=3373.0
        )
        
        # 2. 加载测试图像
        print("\n加载测试图像...")
        test_image = load_test_image(raw_data_path, timepoint=0)
        
        # 3. 处理图像
        print("\n开始联合处理...")
        results = bridge.process_image(
            raw_image=test_image,
            save_results=True,
            output_dir="unmixing_segmentation_results"
        )
        
        # 4. 显示结果摘要
        print("\n" + "="*60)
        print("处理结果摘要")
        print("="*60)
        
        print(f"解混通道数: {len(results['organelle_channels'])}")
        for name, channel in results['organelle_channels'].items():
            print(f"  {name}: {channel.shape}")
        
        print(f"\n分割结果:")
        for organelle_name, result in results['segmentation_results'].items():
            if 'masks' in result and result['masks'] is not None:
                num_objects = len(np.unique(result['masks'])) - 1
                print(f"  {organelle_name}: {num_objects} 个对象")
        
        print(f"\n总计检测对象: {results['total_objects']}")
        print(f"结果保存位置: unmixing_segmentation_results/")
        
        print("\n[DONE] 解混-分割联合流程运行成功！")
        
    except Exception as e:
        print(f"[ERROR] 处理失败: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
