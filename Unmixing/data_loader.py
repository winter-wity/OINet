"""
细胞器互作数据集加载和预处理模块

关键功能：
1. 从.czi文件读取原始和解混数据
2. 数值归一化到[0,1]范围
3. Random Crop到256×256 patch
4. 创建PyTorch DataLoader
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, Subset
from aicsimageio import AICSImage
from torchvision import transforms

DEFAULT_CHANNEL_NAMES = [
    "lysosome",
    "peroxisome",
    "lipid_droplet",
    "endoplasmic_reticulum",
    "golgi_clustered",
    "mitochondria",
    "noise",
]

DEFAULT_WEAK_SUPERVISION_CHANNEL_RULES = {
    "lysosome": {"percentile": 10.0, "background_clip": 0.005, "threshold": 0.008},
    "peroxisome": {"percentile": 10.0, "background_clip": 0.005, "threshold": 0.008},
    "lipid_droplet": {"percentile": 8.0, "background_clip": 0.004, "threshold": 0.006},
    "endoplasmic_reticulum": {"percentile": 0.0, "background_clip": 0.0, "threshold": 0.0},
    "golgi_clustered": {"percentile": 2.0, "background_clip": 0.001, "threshold": 0.002},
    "mitochondria": {"percentile": 0.0, "background_clip": 0.0, "threshold": 0.0},
}


class OrganelleDataset(Dataset):
    """
    细胞器互作数据集
    
    从.czi文件加载原始和解混数据，进行预处理和增强
    支持多个时间点（T=0~59），每个时间点生成多个patch
    """
    
    def __init__(self, raw_path, unmixed_path, patch_size=256, num_patches_per_timepoint=10,
                 normalize_value=3373.0, foreground_guided_sampling=False,
                 foreground_sampling_ratio=0.7, foreground_threshold=0.03,
                 random_seed=42, weak_supervision_sparsify=False,
                 weak_supervision_percentile=20.0, weak_supervision_background_clip=0.01,
                 weak_supervision_threshold=0.015):
        """
        初始化数据集
        
        Args:
            raw_path: 原始数据.czi文件路径
            unmixed_path: 解混数据.czi文件路径
            patch_size: 裁剪patch大小（默认256×256）
            num_patches_per_timepoint: 每个时间点生成的patch数量
            normalize_value: 归一化系数（原始数据最大值）
        """
        self.patch_size = patch_size
        self.num_patches_per_timepoint = num_patches_per_timepoint
        self.normalize_value = normalize_value
        self.foreground_guided_sampling = bool(foreground_guided_sampling)
        self.foreground_sampling_ratio = float(np.clip(foreground_sampling_ratio, 0.0, 1.0))
        self.foreground_threshold = float(max(foreground_threshold, 0.0))
        self.random_seed = int(random_seed)
        self.weak_supervision_sparsify = bool(weak_supervision_sparsify)
        self.weak_supervision_percentile = float(np.clip(weak_supervision_percentile, 0.0, 100.0))
        self.weak_supervision_background_clip = float(max(weak_supervision_background_clip, 0.0))
        self.weak_supervision_threshold = float(max(weak_supervision_threshold, 0.0))
        
        # 读取原始数据
        print(f"读取原始数据: {raw_path}")
        raw_img = AICSImage(raw_path)
        # 获取完整维度：TCZYX 或 TCYX
        raw_data_full = raw_img.get_image_data("TCYX")  # (T, C, Y, X)
        print(f"原始数据形状 (T, C, Y, X): {raw_data_full.shape}")
        
        # 读取解混数据
        print(f"读取解混数据: {unmixed_path}")
        unmixed_img = AICSImage(unmixed_path)
        unmixed_data_full = unmixed_img.get_image_data("TCYX")  # (T, C, Y, X)
        print(f"解混数据形状 (T, C, Y, X): {unmixed_data_full.shape}")
        
        # 提取时间点数和通道数
        self.num_timepoints = raw_data_full.shape[0]
        self.num_raw_channels = raw_data_full.shape[1]
        self.num_unmixed_channels = unmixed_data_full.shape[1]
        self.channel_names = DEFAULT_CHANNEL_NAMES[:self.num_unmixed_channels]
        self.weak_supervision_channel_rules = self._build_channel_sparsify_rules()
        
        print(f"时间点数: {self.num_timepoints}")
        print(f"原始通道数: {self.num_raw_channels}")
        print(f"解混通道数: {self.num_unmixed_channels}")
        
        # 验证通道数
        assert self.num_raw_channels == 28, f"原始数据应为28通道，实际{self.num_raw_channels}"
        assert self.num_unmixed_channels == 7, f"解混数据应为7通道，实际{self.num_unmixed_channels}"
        
        # 验证空间维度一致
        assert raw_data_full.shape[2:] == unmixed_data_full.shape[2:], \
            "原始和解混数据的空间维度必须一致"
        
        # 存储所有时间点的数据
        self.raw_data = raw_data_full  # (T, C, Y, X)
        self.unmixed_data = unmixed_data_full  # (T, C, Y, X)
        
        # 归一化到[0,1]
        print(f"归一化数据（除以{normalize_value}）...")
        self.raw_data = self.raw_data.astype(np.float32) / normalize_value
        self.raw_data = np.clip(self.raw_data, 0, 1)  # 确保在[0,1]范围内
        
        self.unmixed_data = self.unmixed_data.astype(np.float32) / normalize_value
        self.unmixed_data = np.clip(self.unmixed_data, 0, 1)
        if self.weak_supervision_sparsify:
            self._apply_weak_supervision_sparsify()
        
        print(f"原始数据范围: [{self.raw_data.min():.4f}, {self.raw_data.max():.4f}]")
        print(f"解混数据范围: [{self.unmixed_data.min():.4f}, {self.unmixed_data.max():.4f}]")
        
        # 生成patch坐标
        self.patches = self._generate_patch_coords()
        print(f"生成{len(self.patches)}个patch")
        print(f"  时间点数: {self.num_timepoints}")
        print(f"  每个时间点的patch数: {self.num_patches_per_timepoint}")
        print(f"  总样本数: {len(self.patches)}")
    
    def _generate_patch_coords(self):
        """
        生成patch坐标（包括时间点和空间位置）
        
        Returns:
            list: [(t, y_start, x_start), ...] 坐标列表
        """
        h, w = self.raw_data.shape[2:]
        patches = []
        
        # 设置随机种子以保证可重复性
        rng = np.random.default_rng(self.random_seed)
        
        # 为每个时间点生成patch
        for t in range(self.num_timepoints):
            for _ in range(self.num_patches_per_timepoint):
                # 随机选择patch左上角坐标
                prefer_foreground = (
                    self.foreground_guided_sampling
                    and rng.random() < self.foreground_sampling_ratio
                )
                y_start, x_start = self._sample_patch_origin(
                    timepoint=t,
                    height=h,
                    width=w,
                    rng=rng,
                    prefer_foreground=prefer_foreground,
                )
                patches.append((t, y_start, x_start))
        
        return patches

    def _sample_patch_origin(self, timepoint, height, width, rng, prefer_foreground=False):
        max_y = max(0, height - self.patch_size)
        max_x = max(0, width - self.patch_size)

        if prefer_foreground:
            foreground_map = self._build_foreground_map(timepoint)
            foreground_coords = np.argwhere(foreground_map)
            if foreground_coords.size > 0:
                center_y, center_x = foreground_coords[rng.integers(0, len(foreground_coords))]
                y_start = int(np.clip(center_y - self.patch_size // 2, 0, max_y))
                x_start = int(np.clip(center_x - self.patch_size // 2, 0, max_x))
                return y_start, x_start

        y_start = int(rng.integers(0, max_y + 1)) if max_y > 0 else 0
        x_start = int(rng.integers(0, max_x + 1)) if max_x > 0 else 0
        return y_start, x_start

    def _build_foreground_map(self, timepoint):
        organelle_channels = self.unmixed_data[timepoint, :-1] if self.num_unmixed_channels > 1 else self.unmixed_data[timepoint]
        organelle_channels = np.clip(organelle_channels, 0.0, 1.0)
        return np.max(organelle_channels, axis=0) >= self.foreground_threshold

    def _build_channel_sparsify_rules(self):
        organelle_channel_count = max(0, self.num_unmixed_channels - 1)
        rules = []
        for channel_idx in range(organelle_channel_count):
            channel_name = self.channel_names[channel_idx] if channel_idx < len(self.channel_names) else f"channel_{channel_idx}"
            default_rule = DEFAULT_WEAK_SUPERVISION_CHANNEL_RULES.get(channel_name, {})
            rule = {
                "name": channel_name,
                "percentile": float(default_rule.get("percentile", self.weak_supervision_percentile)),
                "background_clip": float(default_rule.get("background_clip", self.weak_supervision_background_clip)),
                "threshold": float(default_rule.get("threshold", self.weak_supervision_threshold)),
            }
            rules.append(rule)
        return rules

    def _apply_weak_supervision_sparsify(self):
        organelle_channel_count = max(0, self.num_unmixed_channels - 1)
        if organelle_channel_count == 0:
            return

        before_nonzero = (
            self.unmixed_data[:, :organelle_channel_count] > 0
        ).mean(axis=(0, 2, 3))

        for timepoint in range(self.num_timepoints):
            for channel_idx in range(organelle_channel_count):
                channel = self.unmixed_data[timepoint, channel_idx]
                rule = self.weak_supervision_channel_rules[channel_idx]
                positive_region = channel[channel > 0]
                if positive_region.size > 0:
                    percentile_floor = float(
                        np.percentile(positive_region, rule["percentile"])
                    )
                else:
                    percentile_floor = 0.0

                floor = max(percentile_floor, rule["background_clip"])
                channel = np.clip(channel - floor, 0.0, 1.0)
                if rule["threshold"] > 0:
                    channel[channel < rule["threshold"]] = 0.0
                self.unmixed_data[timepoint, channel_idx] = channel

        after_nonzero = (
            self.unmixed_data[:, :organelle_channel_count] > 0
        ).mean(axis=(0, 2, 3))

        before_summary = ", ".join(
            f"c{idx}={value:.3f}" for idx, value in enumerate(before_nonzero)
        )
        after_summary = ", ".join(
            f"c{idx}={value:.3f}" for idx, value in enumerate(after_nonzero)
        )

        print("Applied weak supervision sparsification:")
        for rule in self.weak_supervision_channel_rules:
            print(
                "  "
                f"{rule['name']}: "
                f"percentile={rule['percentile']:.1f}, "
                f"background_clip={rule['background_clip']:.4f}, "
                f"threshold={rule['threshold']:.4f}"
            )
        print(f"  nonzero before: {before_summary}")
        print(f"  nonzero after : {after_summary}")
    
    def __len__(self):
        """返回数据集大小"""
        return len(self.patches)
    
    def __getitem__(self, idx):
        """
        获取单个样本
        
        Args:
            idx: 样本索引
        
        Returns:
            tuple: (x, y_weak)
                - x: (28, 256, 256) 原始图像patch
                - y_weak: (7, 256, 256) 解混图像patch
        """
        t, y_start, x_start = self.patches[idx]
        
        # 裁剪patch
        x = self.raw_data[t, :, y_start:y_start+self.patch_size, x_start:x_start+self.patch_size]
        y_weak = self.unmixed_data[t, :, y_start:y_start+self.patch_size, x_start:x_start+self.patch_size]
        
        # 转换为torch张量
        x = torch.from_numpy(x).float()
        y_weak = torch.from_numpy(y_weak).float()
        
        return x, y_weak


class OrganelleDataModule:
    """
    数据模块：管理数据加载和预处理
    
    关键设计：按时间轴划分数据集，避免"考试透题"
    
    数据划分策略（8:2比例）：
    - 训练集 (Train)：T = 0 到 T = 47（前48帧，480个样本）
      用于模型学习细胞器的动态和形态
    
    - 验证/测试集 (Val/Test)：T = 48 到 T = 59（最后12帧，120个样本）
      用于Loss监控和最终推理评估
    
    为什么不能随机打乱？
    相隔1帧的细胞几乎没有变化，如果把T=10和T=11的同一位置Patch分到不同集合，
    模型会"背"下细胞的样子而不是学到泛化特征。
    """
    
    def __init__(self, raw_path, unmixed_path, batch_size=4, num_workers=0,
                 patch_size=256, num_patches_per_timepoint=10, normalize_value=3373.0,
                 train_timepoint_end=48, foreground_guided_sampling=False,
                 foreground_sampling_ratio=0.7, foreground_threshold=0.03,
                 random_seed=42, weak_supervision_sparsify=False,
                 weak_supervision_percentile=20.0, weak_supervision_background_clip=0.01,
                 weak_supervision_threshold=0.015):
        """
        初始化数据模块
        
        Args:
            raw_path: 原始数据.czi文件路径
            unmixed_path: 解混数据.czi文件路径
            batch_size: 批次大小
            num_workers: 数据加载线程数
            patch_size: patch大小
            num_patches_per_timepoint: 每个时间点的patch数
            normalize_value: 归一化系数
            train_timepoint_end: 训练集的最后时间点（不包含）
                                默认48表示T=0~47为训练集，T=48~59为验证/测试集
        """
        # 加载完整数据集
        self.full_dataset = OrganelleDataset(
            raw_path, unmixed_path,
            patch_size=patch_size,
            num_patches_per_timepoint=num_patches_per_timepoint,
            normalize_value=normalize_value,
            foreground_guided_sampling=foreground_guided_sampling,
            foreground_sampling_ratio=foreground_sampling_ratio,
            foreground_threshold=foreground_threshold,
            random_seed=random_seed,
            weak_supervision_sparsify=weak_supervision_sparsify,
            weak_supervision_percentile=weak_supervision_percentile,
            weak_supervision_background_clip=weak_supervision_background_clip,
            weak_supervision_threshold=weak_supervision_threshold,
        )
        
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.train_timepoint_end = train_timepoint_end
        
        # 按时间轴划分数据集
        self._split_by_timepoint()
    
    def _split_by_timepoint(self):
        """
        按时间轴划分数据集
        
        训练集：T = 0 到 T = train_timepoint_end-1
        验证/测试集：T = train_timepoint_end 到 T = 59
        """
        train_indices = []
        val_indices = []
        
        # 遍历所有样本
        for idx in range(len(self.full_dataset)):
            # 获取该样本对应的时间点
            t, _, _ = self.full_dataset.patches[idx]
            
            if t < self.train_timepoint_end:
                train_indices.append(idx)
            else:
                val_indices.append(idx)
        
        # 创建子集
        self.train_dataset = Subset(self.full_dataset, train_indices)
        self.val_dataset = Subset(self.full_dataset, val_indices)
        
        print(f"\n数据集划分（按时间轴）:")
        print(f"  训练集：T = 0 到 T = {self.train_timepoint_end-1}")
        print(f"    样本数：{len(train_indices)}")
        print(f"  验证/测试集：T = {self.train_timepoint_end} 到 T = 59")
        print(f"    样本数：{len(val_indices)}")
        print(f"  比例：{len(train_indices)}:{len(val_indices)} = {len(train_indices)/(len(train_indices)+len(val_indices)):.1%}:{len(val_indices)/(len(train_indices)+len(val_indices)):.1%}")
    
    def get_target_channel_statistics(self, split='train'):
        """Return per-channel statistics for the normalized unmixed targets."""
        if split == 'train':
            channel_data = self.full_dataset.unmixed_data[:self.train_timepoint_end]
        elif split in ('val', 'test'):
            channel_data = self.full_dataset.unmixed_data[self.train_timepoint_end:]
        else:
            raise ValueError("split must be 'train', 'val', or 'test'")

        channel_means = channel_data.mean(axis=(0, 2, 3))
        channel_nonzero = (channel_data > 0).mean(axis=(0, 2, 3))
        channel_max = channel_data.max(axis=(0, 2, 3))

        return {
            'means': channel_means.tolist(),
            'nonzero_ratios': channel_nonzero.tolist(),
            'max_values': channel_max.tolist(),
        }

    def get_channel_weights(
        self,
        split='train',
        noise_channel_index=-1,
        noise_channel_scale=0.35,
        min_weight=0.5,
        max_weight=4.0,
    ):
        """Build inverse-frequency style channel weights for semantic supervision."""
        stats = self.get_target_channel_statistics(split=split)
        means = np.asarray(stats['means'], dtype=np.float32)
        safe_means = np.clip(means, 1e-4, None)

        weights = safe_means.mean() / safe_means
        if noise_channel_index is not None:
            weights[noise_channel_index] *= noise_channel_scale

        weights = np.clip(weights, min_weight, max_weight)
        weights = weights / weights.mean()
        return weights.tolist()

    def get_train_loader(self, shuffle=True):
        """
        获取训练数据加载器
        
        Args:
            shuffle: 是否打乱（仅在同一时间段内打乱，不跨时间段）
        
        Returns:
            DataLoader: 训练数据加载器
        """
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=shuffle,
            num_workers=self.num_workers,
            pin_memory=torch.cuda.is_available()
        )
    
    def get_val_loader(self):
        """
        获取验证/测试数据加载器
        
        用于：
        1. Loss监控：指导保存Best Model
        2. 最终推理：评估模型对"未来时间"的预测能力
        
        Returns:
            DataLoader: 验证/测试数据加载器
        """
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,  # 验证集不打乱，保持时间顺序
            num_workers=self.num_workers,
            pin_memory=torch.cuda.is_available()
        )


# ============================================================================
# 使用示例
# ============================================================================

if __name__ == "__main__":
    """
    数据加载示例
    """
    
    # 定义数据路径
    project_root = r"G:\OINet"
    data_folder = os.path.join(project_root, "Dateset", "细胞器互作数据集")
    raw_path = os.path.join(data_folder, "原始数据.czi")
    unmixed_path = os.path.join(data_folder, "解混后数据.czi")
    
    # 创建数据模块
    # 配置：60个时间点 × 10个patch/时间点 = 600个样本
    data_module = OrganelleDataModule(
        raw_path=raw_path,
        unmixed_path=unmixed_path,
        batch_size=4,
        num_workers=0,
        patch_size=256,
        num_patches_per_timepoint=10,
        normalize_value=3373.0
    )
    
    # 获取训练加载器
    train_loader = data_module.get_train_loader(shuffle=True)
    
    # 测试数据加载
    print("\n测试数据加载...")
    print(f"总样本数: {len(data_module.dataset)}")
    
    for batch_idx, (x, y_weak) in enumerate(train_loader):
        print(f"批次 {batch_idx}:")
        print(f"  x 形状: {x.shape} (应为 [4, 28, 256, 256])")
        print(f"  y_weak 形状: {y_weak.shape} (应为 [4, 7, 256, 256])")
        print(f"  x 范围: [{x.min():.4f}, {x.max():.4f}]")
        print(f"  y_weak 范围: [{y_weak.min():.4f}, {y_weak.max():.4f}]")
        
        if batch_idx == 2:
            break
    
    print("\n数据加载成功！")
