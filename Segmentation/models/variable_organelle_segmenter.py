"""
可变型细胞器分割器

用于分割线粒体等可变型细胞器。
根据线粒体的形态状态（碎片化或网络化）自动选择相应的分割策略。
"""

from typing import List, Dict, Any, Optional, Tuple
import numpy as np
import cv2
from scipy import ndimage
from skimage import filters, measure, morphology, segmentation
from skimage.morphology import skeletonize
from .segmentation_strategy import SegmentationStrategy
from ..utils.image_utils import ImageUtils

try:
    from cellpose import models
    CELLPOSE_AVAILABLE = True
except ImportError:
    CELLPOSE_AVAILABLE = False

try:
    import torch
    from .continuous_organelle_segmenter import SimpleUNet
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


class MitochondriaMorphologyDetector:
    """线粒体形态状态检测器"""
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化形态检测器
        
        Args:
            config: 检测器配置参数
        """
        self.fragmentation_threshold = config.get('fragmentation_threshold', 0.5)
        self.min_object_area = config.get('min_object_area', 20)
        self.skeleton_length_threshold = config.get('skeleton_length_threshold', 100)
        self.branch_density_threshold = config.get('branch_density_threshold', 0.1)
        
    def detect_morphology_state(self, image: np.ndarray) -> str:
        """
        检测线粒体形态状态
        
        Args:
            image: 输入图像
            
        Returns:
            'fragmented' 或 'networked'
        """
        # 简单的阈值分割用于形态分析
        threshold = filters.threshold_otsu(image)
        binary_mask = image > threshold
        
        # 形态学操作清理掩码
        kernel = morphology.disk(2)
        binary_mask = morphology.opening(binary_mask, kernel)
        binary_mask = morphology.closing(binary_mask, kernel)
        
        # 计算形态特征
        features = self._extract_morphology_features(binary_mask)
        
        # 基于特征判断形态状态
        fragmentation_score = self._calculate_fragmentation_score(features)
        
        if fragmentation_score > self.fragmentation_threshold:
            return 'fragmented'
        else:
            return 'networked'
    
    def _extract_morphology_features(self, binary_mask: np.ndarray) -> Dict[str, float]:
        """提取形态特征"""
        features = {}
        
        # 连通域分析
        labeled_mask = ImageUtils.label_binary_mask(binary_mask, connectivity=8)
        regions = measure.regionprops(labeled_mask)
        
        # 基础特征
        total_area = np.sum(binary_mask)
        num_objects = len(regions)
        
        if num_objects > 0:
            areas = [region.area for region in regions if region.area >= self.min_object_area]
            
            features['object_count'] = len(areas)
            features['mean_area'] = np.mean(areas) if areas else 0
            features['area_std'] = np.std(areas) if areas else 0
            features['total_area'] = total_area
            
            # 形状特征
            eccentricities = [region.eccentricity for region in regions if region.area >= self.min_object_area]
            features['mean_eccentricity'] = np.mean(eccentricities) if eccentricities else 0
            
            # 紧致度特征
            compactness = []
            for region in regions:
                if region.area >= self.min_object_area:
                    perimeter = region.perimeter
                    if perimeter > 0:
                        comp = 4 * np.pi * region.area / (perimeter ** 2)
                        compactness.append(comp)
            
            features['mean_compactness'] = np.mean(compactness) if compactness else 0
        else:
            features.update({
                'object_count': 0,
                'mean_area': 0,
                'area_std': 0,
                'total_area': 0,
                'mean_eccentricity': 0,
                'mean_compactness': 0
            })
        
        # 骨架特征
        if total_area > 0:
            skeleton = skeletonize(binary_mask)
            skeleton_length = np.sum(skeleton)
            
            features['skeleton_length'] = skeleton_length
            features['skeleton_density'] = skeleton_length / total_area if total_area > 0 else 0
            
            # 分支点检测（简化版）
            branch_points = self._count_branch_points(skeleton)
            features['branch_count'] = branch_points
            features['branch_density'] = branch_points / skeleton_length if skeleton_length > 0 else 0
        else:
            features.update({
                'skeleton_length': 0,
                'skeleton_density': 0,
                'branch_count': 0,
                'branch_density': 0
            })
        
        return features
    
    def _count_branch_points(self, skeleton: np.ndarray) -> int:
        """计算分支点数量（简化版）"""
        # 使用3x3卷积核检测分支点
        kernel = np.array([[1, 1, 1],
                          [1, 0, 1],
                          [1, 1, 1]], dtype=np.uint8)
        
        # 计算每个像素的邻居数量
        neighbor_count = cv2.filter2D(skeleton.astype(np.uint8), -1, kernel)
        
        # 分支点：骨架像素且邻居数量>=3
        branch_points = np.logical_and(skeleton, neighbor_count >= 3)
        
        return np.sum(branch_points)
    
    def _calculate_fragmentation_score(self, features: Dict[str, float]) -> float:
        """计算碎片化分数"""
        score = 0.0
        
        # 对象数量贡献（更多小对象 = 更碎片化）
        if features['total_area'] > 0:
            object_density = features['object_count'] / features['total_area'] * 1000  # 归一化
            score += min(1.0, object_density / 10.0) * 0.4
        
        # 平均面积贡献（更小的平均面积 = 更碎片化）
        if features['mean_area'] > 0:
            area_score = max(0.0, 1.0 - features['mean_area'] / 500.0)  # 假设500为理想面积
            score += area_score * 0.3
        
        # 紧致度贡献（更高的紧致度 = 更碎片化）
        score += features['mean_compactness'] * 0.2
        
        # 骨架密度贡献（更低的骨架密度 = 更碎片化）
        if features['skeleton_density'] > 0:
            skeleton_score = max(0.0, 1.0 - features['skeleton_density'] / 0.5)  # 假设0.5为理想密度
            score += skeleton_score * 0.1
        
        return min(1.0, score)


class VariableOrganelleSegmenter(SegmentationStrategy):
    """可变型细胞器分割器"""
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化可变型分割器
        
        Args:
            config: 分割配置参数
        """
        super().__init__(config)
        
        # 获取配置参数
        params = config.get('parameters', {})
        
        # 形态检测器配置
        detector_config = params.get('detector', {})
        self.morphology_detector = MitochondriaMorphologyDetector(detector_config)
        
        # 离散型分割配置（用于碎片化状态）
        self.discrete_params = params.get('discrete_params', {})
        self.discrete_cellpose_diameter = self.discrete_params.get('cellpose_diameter', 20)
        self.discrete_log_sigma_min = self.discrete_params.get('log_sigma_min', 1)
        self.discrete_log_sigma_max = self.discrete_params.get('log_sigma_max', 10)
        self.discrete_threshold_method = self.discrete_params.get('threshold_method', 'otsu')
        
        # 连续型分割配置（用于网络化状态）
        self.continuous_params = params.get('continuous_params', {})
        self.continuous_threshold = self.continuous_params.get('threshold', 0.3)
        self.continuous_skeleton_method = self.continuous_params.get('skeleton_method', 'zhang')
        self.network_method = self.continuous_params.get('network_method', 'threshold')
        self.force_network_method = self.continuous_params.get('force_network_method', False)
        self.tubeness_sigma_min = self.continuous_params.get('tubeness_sigma_min', 1.0)
        self.tubeness_sigma_max = self.continuous_params.get('tubeness_sigma_max', 5.0)
        self.tubeness_sigma_step = self.continuous_params.get('tubeness_sigma_step', 1.0)
        self.tubeness_threshold = self.continuous_params.get('tubeness_threshold', 0.08)
        self.tubeness_percentile = self.continuous_params.get('tubeness_percentile', 85.0)
        self.tubeness_intensity_weight = self.continuous_params.get('tubeness_intensity_weight', 0.25)
        self.tubeness_support_threshold = self.continuous_params.get('tubeness_support_threshold', 0.03)
        self.tubeness_support_threshold_method = self.continuous_params.get('tubeness_support_threshold_method', 'manual')
        self.tubeness_support_threshold_scale = self.continuous_params.get('tubeness_support_threshold_scale', 1.0)
        self.tubeness_closing_radius = self.continuous_params.get('tubeness_closing_radius', 2)
        self.tubeness_dilation_radius = self.continuous_params.get('tubeness_dilation_radius', 1)
        self.background_subtraction = self.continuous_params.get('background_subtraction', False)
        self.background_sigma = self.continuous_params.get('background_sigma', 20.0)
        self.semantic_mask = self.continuous_params.get('semantic_mask', False)
        self.unet_model_path = ImageUtils.resolve_optional_path(
            self.continuous_params.get('unet_model_path')
        )
        
        # 通用配置
        self.use_gpu = params.get('use_gpu', False)
        self.min_area = params.get('min_area', 20)
        self.max_area = params.get('max_area', 20000)
        self.connectivity = params.get('connectivity', 8)
        self.last_used_method = None
        
        # 形态学操作配置
        self.morphology_kernel_size = params.get('morphology_kernel_size', 2)
        
        # 初始化Cellpose模型（用于碎片化状态）
        self.cellpose_model = None
        if CELLPOSE_AVAILABLE:
            try:
                if hasattr(models, 'Cellpose'):
                    self.cellpose_model = models.Cellpose(
                        gpu=self.use_gpu,
                        model_type='cyto'
                    )
                elif hasattr(models, 'CellposeModel'):
                    self.cellpose_model = models.CellposeModel(
                        gpu=self.use_gpu,
                        model_type='cyto'
                    )
                else:
                    raise RuntimeError('No compatible Cellpose model class found')
            except Exception as e:
                print(f"Warning: Failed to initialize Cellpose model: {e}")
        
        # 初始化U-Net模型（用于网络化状态）
        self.unet_model = None
        self.device = None
        if TORCH_AVAILABLE:
            self.device = torch.device('cuda' if self.use_gpu and torch.cuda.is_available() else 'cpu')
            if self.unet_model_path and self.unet_model_path.exists():
                try:
                    self.unet_model = SimpleUNet()
                    self.unet_model.load_state_dict(torch.load(self.unet_model_path, map_location=self.device))
                    self.unet_model.to(self.device)
                    self.unet_model.eval()
                except Exception as e:
                    print(f"Warning: Failed to load mitochondria U-Net model: {e}")
        
    def segment(self, image: np.ndarray) -> np.ndarray:
        """
        执行可变型细胞器分割
        
        分割流程:
        1. 检测线粒体形态状态（碎片化/网络化）
        2. 根据状态选择相应的分割策略
        3. 执行分割和后处理
        
        Args:
            image: 输入图像，形状为 (H, W) 或 (H, W, C)
            
        Returns:
            分割掩码，形状为 (H, W)，值为0（背景）或正整数（不同实例）
        """
        if not self.validate_input(image):
            raise ValueError("Invalid input image")
        
        # 确保图像是2D灰度图像
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        
        # 归一化图像到0-1范围
        image_normalized = self._normalize_image(image)
        
        # 检测形态状态
        morphology_state = self.morphology_detector.detect_morphology_state(image_normalized)
        if self.force_network_method:
            morphology_state = 'networked'
        print(f"Detected mitochondria morphology state: {morphology_state}")
        
        # 根据形态状态选择分割策略
        if morphology_state == 'fragmented':
            mask = self._segment_fragmented_mitochondria(image_normalized)
        else:  # networked
            mask = self._segment_networked_mitochondria(image_normalized)
        
        # 后处理
        if self.semantic_mask and self.last_used_method == 'tubeness':
            return mask

        mask = self._postprocess_mask(mask)
        
        return mask
    
    def _normalize_image(self, image: np.ndarray) -> np.ndarray:
        """归一化图像到0-1范围"""
        if image.dtype == np.uint8:
            return image.astype(np.float32) / 255.0
        elif image.dtype == np.uint16:
            return image.astype(np.float32) / 65535.0
        else:
            # 已经是浮点数，进行min-max归一化
            img_min, img_max = image.min(), image.max()
            if img_max > img_min:
                return (image - img_min) / (img_max - img_min)
            else:
                return image
    
    def _segment_fragmented_mitochondria(self, image: np.ndarray) -> np.ndarray:
        """分割碎片化线粒体（使用离散型策略）"""
        try:
            # 尝试使用Cellpose
            if self.cellpose_model is not None:
                self.last_used_method = 'cellpose'
                return self._segment_with_cellpose(image)
            else:
                # 使用连通域分析
                self.last_used_method = 'connected_components'
                return self._segment_with_connected_components(image)
        except Exception as e:
            print(f"Fragmented segmentation failed: {e}. Using fallback method.")
            self.last_used_method = 'connected_components'
            return self._segment_with_connected_components(image)
    
    def _segment_networked_mitochondria(self, image: np.ndarray) -> np.ndarray:
        """分割网络化线粒体（使用连续型策略）"""
        try:
            # 尝试使用U-Net
            if self.unet_model is not None and TORCH_AVAILABLE:
                self.last_used_method = 'unet'
                return self._segment_with_unet(image)
            else:
                if self.network_method == 'tubeness':
                    self.last_used_method = 'tubeness'
                    return self._segment_with_tubeness(image)
                # 使用阈值分割
                self.last_used_method = 'threshold'
                return self._segment_with_threshold(image)
        except Exception as e:
            print(f"Networked segmentation failed: {e}. Using fallback method.")
            self.last_used_method = 'threshold'
            return self._segment_with_threshold(image)

    def _segment_with_tubeness(self, image: np.ndarray) -> np.ndarray:
        """Segment tubular/networked mitochondria with a Frangi tubeness response."""
        sigmas = np.arange(
            self.tubeness_sigma_min,
            self.tubeness_sigma_max + 0.5 * self.tubeness_sigma_step,
            self.tubeness_sigma_step,
        )
        sigmas = sigmas[sigmas > 0]
        if sigmas.size == 0:
            sigmas = np.array([1.0], dtype=np.float32)

        work_image = self._subtract_background(image) if self.background_subtraction else image

        smoothed = filters.gaussian(work_image, sigma=0.7, preserve_range=True)
        response = filters.frangi(smoothed, sigmas=sigmas, black_ridges=False)
        response = np.nan_to_num(response, nan=0.0, posinf=0.0, neginf=0.0)
        response = self._normalize_image(response.astype(np.float32))

        if self.tubeness_intensity_weight > 0:
            response = (
                (1.0 - self.tubeness_intensity_weight) * response
                + self.tubeness_intensity_weight * work_image
            )
            response = self._normalize_image(response.astype(np.float32))

        positive = response[response > 0]
        if positive.size > 0:
            percentile_threshold = np.percentile(positive, self.tubeness_percentile)
            threshold = max(float(self.tubeness_threshold), float(percentile_threshold))
        else:
            threshold = float(self.tubeness_threshold)

        binary_mask = response > threshold
        support_threshold = self._resolve_support_threshold(work_image)
        if support_threshold > 0:
            binary_mask &= work_image > support_threshold

        if self.tubeness_closing_radius > 0:
            binary_mask = morphology.binary_closing(
                binary_mask, morphology.disk(self.tubeness_closing_radius)
            )
        if self.tubeness_dilation_radius > 0:
            binary_mask = morphology.binary_dilation(
                binary_mask, morphology.disk(self.tubeness_dilation_radius)
            )

        binary_mask = morphology.remove_small_objects(
            binary_mask,
            min_size=max(1, int(self.min_area)),
            connectivity=ImageUtils.normalize_connectivity(self.connectivity, 2),
        )
        if self.semantic_mask:
            semantic_mask = np.zeros_like(binary_mask, dtype=np.uint16)
            semantic_mask[binary_mask] = 1
            return semantic_mask
        return ImageUtils.label_binary_mask(binary_mask, connectivity=self.connectivity)

    def _subtract_background(self, image: np.ndarray) -> np.ndarray:
        """Remove broad diffuse fluorescence before ridge enhancement."""
        sigma = max(1.0, float(self.background_sigma))
        background = filters.gaussian(image, sigma=sigma, preserve_range=True)
        foreground = np.clip(image - background, 0, None)
        return self._normalize_image(foreground.astype(np.float32))

    def _resolve_support_threshold(self, image: np.ndarray) -> float:
        """Resolve the auxiliary intensity support threshold."""
        method = self.tubeness_support_threshold_method
        positive = image[image > 0]
        auto_threshold = 0.0
        if positive.size > 0:
            if method == 'mean':
                auto_threshold = float(positive.mean())
            elif method == 'otsu':
                auto_threshold = float(filters.threshold_otsu(image))
            elif method == 'triangle':
                auto_threshold = float(filters.threshold_triangle(image))

        scaled_threshold = auto_threshold * float(self.tubeness_support_threshold_scale)
        return max(float(self.tubeness_support_threshold), scaled_threshold)
    
    def _segment_with_cellpose(self, image: np.ndarray) -> np.ndarray:
        """??Cellpose????"""
        if self.cellpose_model is None:
            raise RuntimeError("Cellpose model not available")

        # Cellpose??0-255?????
        image_uint8 = (image * 255).astype(np.uint8)

        # ????
        result = self.cellpose_model.eval(
            image_uint8,
            diameter=self.discrete_cellpose_diameter,
            channels=[0, 0]  # ????
        )

        if len(result) == 4:
            masks, flows, styles, diams = result
        elif len(result) == 3:
            masks, flows, styles = result
            diams = None
        else:
            raise RuntimeError(f"Unexpected Cellpose eval output length: {len(result)}")

        return masks.astype(np.uint16)
    
    def _segment_with_connected_components(self, image: np.ndarray) -> np.ndarray:
        """使用连通域分析进行分割"""
        # 阈值分割
        if self.discrete_threshold_method == 'otsu':
            threshold = filters.threshold_otsu(image)
        elif self.discrete_threshold_method == 'triangle':
            threshold = filters.threshold_triangle(image)
        else:
            threshold = filters.threshold_otsu(image)
        
        binary_mask = image > threshold
        
        # 形态学操作
        kernel = morphology.disk(self.morphology_kernel_size)
        binary_mask = morphology.opening(binary_mask, kernel)
        binary_mask = morphology.closing(binary_mask, kernel)
        
        # 标记连通域
        return ImageUtils.label_binary_mask(binary_mask, connectivity=self.connectivity)
    
    def _segment_with_unet(self, image: np.ndarray) -> np.ndarray:
        """使用U-Net进行分割"""
        padded_image, original_shape = ImageUtils.pad_to_multiple(image, multiple=8)

        # 准备输入张量
        input_tensor = torch.from_numpy(padded_image).float().unsqueeze(0).unsqueeze(0).to(self.device)
        
        # 执行推理
        with torch.no_grad():
            output = self.unet_model(input_tensor)
            probability_map = output.squeeze().cpu().numpy()

        probability_map = ImageUtils.crop_to_shape(probability_map, original_shape)
        
        # 应用阈值
        binary_mask = probability_map > self.continuous_threshold
        
        # 形态学操作
        kernel = morphology.disk(self.morphology_kernel_size)
        binary_mask = morphology.opening(binary_mask, kernel)
        binary_mask = morphology.closing(binary_mask, kernel)
        
        # 标记连通域
        return ImageUtils.label_binary_mask(binary_mask, connectivity=self.connectivity)
    
    def _segment_with_threshold(self, image: np.ndarray) -> np.ndarray:
        """使用阈值分割"""
        threshold = filters.threshold_otsu(image)
        binary_mask = image > threshold
        
        # 形态学操作
        kernel = morphology.disk(self.morphology_kernel_size)
        binary_mask = morphology.opening(binary_mask, kernel)
        binary_mask = morphology.closing(binary_mask, kernel)
        
        # 标记连通域
        return ImageUtils.label_binary_mask(binary_mask, connectivity=self.connectivity)
    
    def _postprocess_mask(self, mask: np.ndarray) -> np.ndarray:
        """后处理分割掩码"""
        if mask.max() == 0:
            return mask
        
        # 尺寸过滤
        mask = self._filter_by_size(mask)
        
        # 重新标记以确保连续的标签
        mask = self._relabel_mask(mask)
        
        return mask
    
    def _filter_by_size(self, mask: np.ndarray) -> np.ndarray:
        """根据面积过滤连通域"""
        if mask.max() == 0:
            return mask
        
        # 获取区域属性
        regions = measure.regionprops(mask)
        
        # 创建新掩码
        filtered_mask = np.zeros_like(mask)
        
        for region in regions:
            if self.min_area <= region.area <= self.max_area:
                # 保留符合尺寸要求的区域
                coords = region.coords
                filtered_mask[coords[:, 0], coords[:, 1]] = region.label
        
        return filtered_mask
    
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
    
    def get_morphology_state(self, image: np.ndarray) -> str:
        """
        公共方法：获取线粒体形态状态
        
        Args:
            image: 输入图像
            
        Returns:
            形态状态：'fragmented' 或 'networked'
        """
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        
        image_normalized = self._normalize_image(image)
        return self.morphology_detector.detect_morphology_state(image_normalized)

    def get_skeleton(self, mask: np.ndarray) -> np.ndarray:
        """Return a 1-pixel centerline for network-style mitochondria masks."""
        if mask.max() == 0:
            return np.zeros_like(mask, dtype=np.uint8)

        skeleton = skeletonize(mask > 0)
        return skeleton.astype(np.uint8)
    
    def get_required_preprocessing(self) -> List[str]:
        """获取所需的预处理步骤"""
        return ['denoising', 'enhancement']
    
    def get_segmentation_info(self) -> Dict[str, Any]:
        """获取分割器信息"""
        return {
            'strategy_type': 'variable',
            'target_organelle': 'mitochondria',
            'cellpose_available': CELLPOSE_AVAILABLE,
            'torch_available': TORCH_AVAILABLE,
            'cellpose_model_loaded': self.cellpose_model is not None,
            'unet_model_loaded': self.unet_model is not None,
            'device': str(self.device) if self.device else None,
            'morphology_detector': {
                'fragmentation_threshold': self.morphology_detector.fragmentation_threshold
            },
            'discrete_params': self.discrete_params,
            'continuous_params': self.continuous_params,
            'size_filter': {
                'min_area': self.min_area,
                'max_area': self.max_area
            }
        }
