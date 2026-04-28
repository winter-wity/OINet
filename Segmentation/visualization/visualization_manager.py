"""
可视化管理器

管理分割结果可视化和指标图表生成。
包含叠加图生成器和指标绘图器。
"""

from typing import Dict, Any, Optional, List, Tuple
import numpy as np
import cv2
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.colors import ListedColormap
import seaborn as sns
from skimage import color, segmentation
from ..metrics.morphology_metrics import MorphologyMetrics


class OverlayGenerator:
    """叠加图生成器"""
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化叠加图生成器
        
        Args:
            config: 叠加图配置
        """
        self.alpha = config.get('alpha', 0.5)
        self.colormap = config.get('colormap', 'viridis')
        self.show_labels = config.get('show_labels', True)
        self.label_font_size = config.get('label_font_size', 12)
        self.contour_thickness = config.get('contour_thickness', 2)
        self.show_contours = config.get('show_contours', True)
        
    def generate_overlay(self, original: np.ndarray, mask: np.ndarray,
                        skeleton: Optional[np.ndarray] = None) -> np.ndarray:
        """
        生成分割结果叠加图
        
        Args:
            original: 原始图像
            mask: 分割掩码
            skeleton: 骨架图像（可选）
            
        Returns:
            叠加图像
        """
        # 确保原始图像是3通道
        if len(original.shape) == 2:
            original_rgb = cv2.cvtColor(original, cv2.COLOR_GRAY2RGB)
        elif len(original.shape) == 3 and original.shape[2] == 1:
            original_rgb = cv2.cvtColor(original, cv2.COLOR_GRAY2RGB)
        else:
            original_rgb = original.copy()
        
        # 归一化到0-255范围
        if original_rgb.dtype != np.uint8:
            value_range = original_rgb.max() - original_rgb.min()
            if value_range > 0:
                original_rgb = ((original_rgb - original_rgb.min()) /
                               value_range * 255).astype(np.uint8)
            else:
                original_rgb = np.zeros_like(original_rgb, dtype=np.uint8)
        
        # 如果没有分割结果，直接返回原图
        if mask.max() == 0:
            return original_rgb
        
        # 生成彩色掩码
        colored_mask = self._create_colored_mask(mask)
        
        # 叠加掩码
        overlay = cv2.addWeighted(original_rgb, 1 - self.alpha, colored_mask, self.alpha, 0)
        
        # 添加轮廓
        if self.show_contours:
            overlay = self._add_contours(overlay, mask)
        
        # 添加骨架
        if skeleton is not None:
            overlay = self._add_skeleton(overlay, skeleton)
        
        # 添加标签
        if self.show_labels:
            overlay = self._add_labels(overlay, mask)
        
        return overlay
    
    def _create_colored_mask(self, mask: np.ndarray) -> np.ndarray:
        """创建彩色掩码"""
        # 创建彩色掩码
        colored_mask = np.zeros((*mask.shape, 3), dtype=np.uint8)
        
        if mask.max() == 0:
            return colored_mask
        
        # 获取唯一标签
        unique_labels = np.unique(mask)
        unique_labels = unique_labels[unique_labels > 0]
        
        # 生成颜色
        if self.colormap == 'random':
            colors = self._generate_random_colors(len(unique_labels))
        else:
            colors = self._generate_colormap_colors(len(unique_labels))
        
        # 应用颜色
        for i, label in enumerate(unique_labels):
            mask_region = mask == label
            colored_mask[mask_region] = colors[i]
        
        return colored_mask
    
    def _generate_random_colors(self, num_colors: int) -> List[Tuple[int, int, int]]:
        """生成随机颜色"""
        np.random.seed(42)  # 固定种子以保证一致性
        colors = []
        for _ in range(num_colors):
            color = tuple(np.random.randint(0, 256, 3))
            colors.append(color)
        return colors
    
    def _generate_colormap_colors(self, num_colors: int) -> List[Tuple[int, int, int]]:
        """使用colormap生成颜色"""
        if num_colors == 0:
            return []
        
        # 获取matplotlib colormap
        cmap = plt.get_cmap(self.colormap)
        colors = []
        
        for i in range(num_colors):
            # 均匀分布颜色
            color_val = i / max(1, num_colors - 1)
            rgba = cmap(color_val)
            # 转换为RGB并缩放到0-255
            rgb = tuple(int(c * 255) for c in rgba[:3])
            colors.append(rgb)
        
        return colors
    
    def _add_contours(self, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """添加轮廓"""
        if mask.max() == 0:
            return image
        
        # 获取唯一标签
        unique_labels = np.unique(mask)
        unique_labels = unique_labels[unique_labels > 0]
        
        result = image.copy()
        
        for label in unique_labels:
            # 创建单个对象的掩码
            single_mask = (mask == label).astype(np.uint8)
            
            # 寻找轮廓
            contours, _ = cv2.findContours(single_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            # 绘制轮廓
            cv2.drawContours(result, contours, -1, (255, 255, 255), self.contour_thickness)
        
        return result
    
    def _add_skeleton(self, image: np.ndarray, skeleton: np.ndarray) -> np.ndarray:
        """添加骨架"""
        if skeleton.max() == 0:
            return image
        
        result = image.copy()
        
        # 将骨架以红色显示
        skeleton_coords = np.where(skeleton > 0)
        result[skeleton_coords] = [255, 0, 0]  # 红色
        
        return result
    
    def _add_labels(self, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """添加标签"""
        if mask.max() == 0:
            return image
        
        # 转换为PIL格式以便添加文字
        from PIL import Image, ImageDraw, ImageFont
        
        # 转换为PIL图像
        pil_image = Image.fromarray(image)
        draw = ImageDraw.Draw(pil_image)
        
        try:
            # 尝试使用系统字体
            font = ImageFont.truetype("arial.ttf", self.label_font_size)
        except:
            # 使用默认字体
            font = ImageFont.load_default()
        
        # 获取区域属性
        from skimage import measure
        regions = measure.regionprops(mask)
        
        for region in regions:
            # 获取质心坐标
            centroid = region.centroid
            y, x = int(centroid[0]), int(centroid[1])
            
            # 绘制标签
            label_text = str(region.label)
            draw.text((x, y), label_text, fill=(255, 255, 255), font=font)
        
        # 转换回numpy数组
        return np.array(pil_image)


class MetricsPlotter:
    """指标绘图器"""
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化指标绘图器
        
        Args:
            config: 绘图配置
        """
        self.figure_size = config.get('figure_size', (12, 8))
        self.dpi = config.get('dpi', 300)
        self.save_format = config.get('save_format', 'png')
        self.style = config.get('style', 'seaborn')
        
        # 设置绘图样式
        plt.style.use('default')
        sns.set_palette("husl")
        
    def plot_metrics_summary(self, metrics: MorphologyMetrics, 
                           organelle_type: str = None) -> plt.Figure:
        """
        生成形态学指标统计图表
        
        Args:
            metrics: 形态学指标对象
            organelle_type: 细胞器类型
            
        Returns:
            matplotlib图形对象
        """
        # 创建子图
        fig, axes = plt.subplots(2, 3, figsize=self.figure_size, dpi=self.dpi)
        fig.suptitle(f'Morphological Metrics Summary - {organelle_type or "Unknown"}', fontsize=16)
        
        # 1. 面积分布直方图
        if metrics.areas:
            axes[0, 0].hist(metrics.areas, bins=min(20, len(metrics.areas)), alpha=0.7, edgecolor='black')
            axes[0, 0].set_title('Area Distribution')
            axes[0, 0].set_xlabel('Area (μm²)')
            axes[0, 0].set_ylabel('Frequency')
            axes[0, 0].axvline(metrics.mean_area, color='red', linestyle='--', label=f'Mean: {metrics.mean_area:.2f}')
            axes[0, 0].legend()
        else:
            axes[0, 0].text(0.5, 0.5, 'No data', ha='center', va='center', transform=axes[0, 0].transAxes)
            axes[0, 0].set_title('Area Distribution')
        
        # 2. 直径分布（如果有）
        if metrics.diameters:
            axes[0, 1].hist(metrics.diameters, bins=min(20, len(metrics.diameters)), alpha=0.7, edgecolor='black')
            axes[0, 1].set_title('Diameter Distribution')
            axes[0, 1].set_xlabel('Diameter (μm)')
            axes[0, 1].set_ylabel('Frequency')
            mean_diameter = np.mean(metrics.diameters)
            axes[0, 1].axvline(mean_diameter, color='red', linestyle='--', label=f'Mean: {mean_diameter:.2f}')
            axes[0, 1].legend()
        else:
            axes[0, 1].text(0.5, 0.5, 'No diameter data', ha='center', va='center', transform=axes[0, 1].transAxes)
            axes[0, 1].set_title('Diameter Distribution')
        
        # 3. 紧致度分布（如果有）
        if metrics.compactness:
            axes[0, 2].hist(metrics.compactness, bins=min(20, len(metrics.compactness)), alpha=0.7, edgecolor='black')
            axes[0, 2].set_title('Compactness Distribution')
            axes[0, 2].set_xlabel('Compactness')
            axes[0, 2].set_ylabel('Frequency')
            mean_compactness = np.mean(metrics.compactness)
            axes[0, 2].axvline(mean_compactness, color='red', linestyle='--', label=f'Mean: {mean_compactness:.3f}')
            axes[0, 2].legend()
        else:
            axes[0, 2].text(0.5, 0.5, 'No compactness data', ha='center', va='center', transform=axes[0, 2].transAxes)
            axes[0, 2].set_title('Compactness Distribution')
        
        # 4. 基础统计信息
        stats_text = f"""
        Count: {metrics.count}
        Total Area: {metrics.total_area:.2f} μm²
        Mean Area: {metrics.mean_area:.2f} μm²
        """
        
        if metrics.area_std is not None:
            stats_text += f"Area Std: {metrics.area_std:.2f} μm²\n"
        if metrics.area_cv is not None:
            stats_text += f"Area CV: {metrics.area_cv:.3f}\n"
        
        axes[1, 0].text(0.1, 0.9, stats_text, transform=axes[1, 0].transAxes, fontsize=10, 
                       verticalalignment='top', bbox=dict(boxstyle='round', facecolor='lightgray'))
        axes[1, 0].set_title('Basic Statistics')
        axes[1, 0].axis('off')
        
        # 5. 拓扑指标（如果有）
        if any([metrics.total_length, metrics.branch_count, metrics.network_density]):
            topo_text = "Topology Metrics:\n"
            if metrics.total_length is not None:
                topo_text += f"Total Length: {metrics.total_length:.2f} μm\n"
            if metrics.branch_count is not None:
                topo_text += f"Branch Count: {metrics.branch_count}\n"
            if metrics.network_density is not None:
                topo_text += f"Network Density: {metrics.network_density:.4f}\n"
            
            axes[1, 1].text(0.1, 0.9, topo_text, transform=axes[1, 1].transAxes, fontsize=10,
                           verticalalignment='top', bbox=dict(boxstyle='round', facecolor='lightblue'))
            axes[1, 1].set_title('Topology Metrics')
        else:
            axes[1, 1].text(0.5, 0.5, 'No topology data', ha='center', va='center', transform=axes[1, 1].transAxes)
            axes[1, 1].set_title('Topology Metrics')
        axes[1, 1].axis('off')
        
        # 6. 特殊指标（如果有）
        special_text = "Special Metrics:\n"
        has_special = False
        
        if metrics.fragmentation_index is not None:
            special_text += f"Fragmentation Index: {metrics.fragmentation_index:.3f}\n"
            has_special = True
        
        if metrics.position_preference is not None:
            special_text += "Position Preference:\n"
            for key, value in metrics.position_preference.items():
                special_text += f"  {key}: {value:.3f}\n"
            has_special = True
        
        if has_special:
            axes[1, 2].text(0.1, 0.9, special_text, transform=axes[1, 2].transAxes, fontsize=10,
                           verticalalignment='top', bbox=dict(boxstyle='round', facecolor='lightgreen'))
        else:
            axes[1, 2].text(0.5, 0.5, 'No special metrics', ha='center', va='center', transform=axes[1, 2].transAxes)
        
        axes[1, 2].set_title('Special Metrics')
        axes[1, 2].axis('off')
        
        plt.tight_layout()
        return fig
    
    def plot_multi_channel_comparison(self, metrics_dict: Dict[str, MorphologyMetrics]) -> plt.Figure:
        """
        生成多通道指标对比图
        
        Args:
            metrics_dict: 多个通道的指标字典
            
        Returns:
            matplotlib图形对象
        """
        if not metrics_dict:
            fig, ax = plt.subplots(figsize=self.figure_size, dpi=self.dpi)
            ax.text(0.5, 0.5, 'No data to plot', ha='center', va='center', transform=ax.transAxes)
            return fig
        
        # 创建子图
        fig, axes = plt.subplots(2, 2, figsize=self.figure_size, dpi=self.dpi)
        fig.suptitle('Multi-Channel Metrics Comparison', fontsize=16)
        
        channels = list(metrics_dict.keys())
        
        # 1. 对象数量对比
        counts = [metrics_dict[ch].count for ch in channels]
        axes[0, 0].bar(channels, counts, alpha=0.7)
        axes[0, 0].set_title('Object Count by Channel')
        axes[0, 0].set_ylabel('Count')
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        # 2. 总面积对比
        total_areas = [metrics_dict[ch].total_area for ch in channels]
        axes[0, 1].bar(channels, total_areas, alpha=0.7, color='orange')
        axes[0, 1].set_title('Total Area by Channel')
        axes[0, 1].set_ylabel('Total Area (μm²)')
        axes[0, 1].tick_params(axis='x', rotation=45)
        
        # 3. 平均面积对比
        mean_areas = [metrics_dict[ch].mean_area for ch in channels]
        axes[1, 0].bar(channels, mean_areas, alpha=0.7, color='green')
        axes[1, 0].set_title('Mean Area by Channel')
        axes[1, 0].set_ylabel('Mean Area (μm²)')
        axes[1, 0].tick_params(axis='x', rotation=45)
        
        # 4. 面积分布箱线图
        area_data = []
        area_labels = []
        for ch in channels:
            if metrics_dict[ch].areas:
                area_data.extend(metrics_dict[ch].areas)
                area_labels.extend([ch] * len(metrics_dict[ch].areas))
        
        if area_data:
            import pandas as pd
            df = pd.DataFrame({'Channel': area_labels, 'Area': area_data})
            sns.boxplot(data=df, x='Channel', y='Area', ax=axes[1, 1])
            axes[1, 1].set_title('Area Distribution by Channel')
            axes[1, 1].tick_params(axis='x', rotation=45)
        else:
            axes[1, 1].text(0.5, 0.5, 'No area data', ha='center', va='center', transform=axes[1, 1].transAxes)
            axes[1, 1].set_title('Area Distribution by Channel')
        
        plt.tight_layout()
        return fig


class VisualizationManager:
    """可视化管理器类"""
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化可视化管理器
        
        Args:
            config: 可视化配置参数
        """
        self.config = config
        
        # 初始化各个组件
        overlay_config = config.get('overlay', {})
        self.overlay_generator = OverlayGenerator(overlay_config)
        
        plotting_config = config.get('plotting', {})
        self.metrics_plotter = MetricsPlotter(plotting_config)
        
        # 输出配置
        self.save_results = config.get('save_results', False)
        self.output_dir = config.get('output_dir', './output')
        
    def generate_segmentation_overlay(self, original: np.ndarray, 
                                    mask: np.ndarray,
                                    skeleton: Optional[np.ndarray] = None) -> np.ndarray:
        """
        生成分割结果叠加图
        
        Args:
            original: 原始图像
            mask: 分割掩码
            skeleton: 骨架图像（可选）
            
        Returns:
            叠加图像
        """
        return self.overlay_generator.generate_overlay(original, mask, skeleton)
    
    def plot_metrics_summary(self, metrics: MorphologyMetrics, 
                           organelle_type: str = None,
                           save_path: Optional[str] = None) -> plt.Figure:
        """
        生成形态学指标统计图表
        
        Args:
            metrics: 形态学指标对象
            organelle_type: 细胞器类型
            save_path: 保存路径（可选）
            
        Returns:
            matplotlib图形对象
        """
        fig = self.metrics_plotter.plot_metrics_summary(metrics, organelle_type)
        
        if save_path:
            fig.savefig(save_path, dpi=self.metrics_plotter.dpi, 
                       format=self.metrics_plotter.save_format, bbox_inches='tight')
        
        return fig
    
    def plot_multi_channel_comparison(self, metrics_dict: Dict[str, MorphologyMetrics],
                                    save_path: Optional[str] = None) -> plt.Figure:
        """
        生成多通道指标对比图
        
        Args:
            metrics_dict: 多个通道的指标字典
            save_path: 保存路径（可选）
            
        Returns:
            matplotlib图形对象
        """
        fig = self.metrics_plotter.plot_multi_channel_comparison(metrics_dict)
        
        if save_path:
            fig.savefig(save_path, dpi=self.metrics_plotter.dpi,
                       format=self.metrics_plotter.save_format, bbox_inches='tight')
        
        return fig
    
    def create_comprehensive_report(self, results: Dict[str, Any],
                                  save_dir: Optional[str] = None) -> Dict[str, Any]:
        """
        创建综合可视化报告
        
        Args:
            results: 分割结果字典
            save_dir: 保存目录（可选）
            
        Returns:
            可视化结果字典
        """
        visualization_results = {}
        
        # 为每个通道生成叠加图
        for channel_name, result in results.items():
            if 'error' in result:
                continue
                
            # 生成叠加图
            overlay = self.generate_segmentation_overlay(
                result.get('original_image', np.zeros((100, 100))),
                result.get('mask', np.zeros((100, 100))),
                result.get('skeleton')
            )
            
            visualization_results[f'{channel_name}_overlay'] = overlay
            
            # 生成指标图表
            if result.get('metrics'):
                metrics_fig = self.plot_metrics_summary(
                    result['metrics'], 
                    result.get('organelle_type')
                )
                visualization_results[f'{channel_name}_metrics_plot'] = metrics_fig
        
        # 生成多通道对比图
        metrics_dict = {}
        for channel_name, result in results.items():
            if 'error' not in result and result.get('metrics'):
                metrics_dict[channel_name] = result['metrics']
        
        if metrics_dict:
            comparison_fig = self.plot_multi_channel_comparison(metrics_dict)
            visualization_results['multi_channel_comparison'] = comparison_fig
        
        # 保存结果（如果指定了保存目录）
        if save_dir:
            import os
            os.makedirs(save_dir, exist_ok=True)
            
            for key, value in visualization_results.items():
                if isinstance(value, np.ndarray):
                    # 保存图像
                    save_path = os.path.join(save_dir, f'{key}.png')
                    cv2.imwrite(save_path, cv2.cvtColor(value, cv2.COLOR_RGB2BGR))
                elif isinstance(value, plt.Figure):
                    # 保存图表
                    save_path = os.path.join(save_dir, f'{key}.png')
                    value.savefig(save_path, dpi=self.metrics_plotter.dpi,
                                 format='png', bbox_inches='tight')
                    plt.close(value)  # 关闭图形以释放内存
        
        return visualization_results
    
    def get_visualization_info(self) -> Dict[str, Any]:
        """获取可视化管理器信息"""
        return {
            'overlay_config': self.overlay_generator.__dict__,
            'plotting_config': self.metrics_plotter.__dict__,
            'save_results': self.save_results,
            'output_dir': self.output_dir
        }
