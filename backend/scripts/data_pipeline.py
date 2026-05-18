"""
数据预处理流水线 (Data Pipeline)
================================================================

【模块概述】
本模块实现YOLO训练数据的预处理优化：
1. SAHI切片辅助推理：增加小目标在训练集中的占比
2. 混合增强策略：Mosaic + Mixup 针对校园复杂背景
3. 在线数据增强：Albumentations模拟恶劣天气条件

【功能价值】
- 提升小目标检测能力（远距离行人）
- 增强模型对复杂光照的鲁棒性
- 避免在校园场景下过拟合

作者: 毕业设计项目组
日期: 2024
"""

import os
import sys
import json
import random
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
import cv2
from concurrent.futures import ThreadPoolExecutor

# ==================== SAHI切片处理 ====================

@dataclass
class SliceConfig:
    """
    SAHI切片配置
    
    【参数说明】
    slice_height: 切片高度（像素）
    slice_width: 切片宽度（像素）
    overlap_height_ratio: 垂直重叠比例
    overlap_width_ratio: 水平重叠比例
    min_area_ratio: 最小区域比例，过滤过小的切片
    """
    slice_height: int = 640
    slice_width: int = 640
    overlap_height_ratio: float = 0.2
    overlap_width_ratio: float = 0.2
    min_area_ratio: float = 0.1


class SAHISlicer:
    """
    SAHI切片辅助推理工具
    
    【功能说明】
    将大分辨率图像切片成多个小图，用于：
    1. 训练时：增加小目标样本数量
    2. 推理时：提升大图小目标检测精度
    
    【工作原理】
    ┌─────────────────────────────────────┐
    │         原始大图 (1920x1080)        │
    │  ┌─────┬─────┬─────┐               │
    │  │ S1  │ S2  │ S3  │  切片网格     │
    │  ├─────┼─────┼─────┤  (带重叠)     │
    │  │ S4  │ S5  │ S6  │               │
    │  ├─────┼─────┼─────┤               │
    │  │ S7  │ S8  │ S9  │               │
    │  └─────┴─────┴─────┘               │
    └─────────────────────────────────────┘
    
    【在校园安防中的应用】
    - 操场远端的小目标行人
    - 围墙边缘的翻越者
    - 教学楼窗口的人员
    """
    
    def __init__(self, config: SliceConfig = None):
        self.config = config or SliceConfig()
    
    def slice_image(
        self,
        image: np.ndarray,
        bboxes: List[List[float]] = None,
        classes: List[int] = None
    ) -> List[Dict]:
        """
        切片单张图像
        
        【参数】
        image: 输入图像 (H, W, C)
        bboxes: 标注框列表 [[x1,y1,x2,y2], ...]
        classes: 类别列表 [class_id, ...]
        
        【返回】
        切片列表，每个元素包含：
        - image: 切片图像
        - bboxes: 切片内的标注框（坐标已转换）
        - classes: 对应的类别
        - offset: 切片在原图中的偏移量
        """
        h, w = image.shape[:2]
        slices = []
        
        # 计算切片位置
        y_steps = self._get_slice_steps(h, self.config.slice_height, self.config.overlap_height_ratio)
        x_steps = self._get_slice_steps(w, self.config.slice_width, self.config.overlap_width_ratio)
        
        for i, y in enumerate(y_steps):
            for j, x in enumerate(x_steps):
                # 切片边界
                y1 = int(y)
                y2 = min(int(y + self.config.slice_height), h)
                x1 = int(x)
                x2 = min(int(x + self.config.slice_width), w)
                
                # 提取切片
                slice_img = image[y1:y2, x1:x2].copy()
                
                # 转换标注框坐标
                slice_bboxes = []
                slice_classes = []
                
                if bboxes is not None:
                    for bbox, cls in zip(bboxes, classes or []):
                        # 检查标注框是否与切片相交
                        if self._bbox_intersects_slice(bbox, x1, y1, x2, y2):
                            # 转换坐标到切片坐标系
                            new_bbox = [
                                max(0, bbox[0] - x1),
                                max(0, bbox[1] - y1),
                                min(x2 - x1, bbox[2] - x1),
                                min(y2 - y1, bbox[3] - y1)
                            ]
                            
                            # 检查有效性
                            if new_bbox[2] > new_bbox[0] and new_bbox[3] > new_bbox[1]:
                                slice_bboxes.append(new_bbox)
                                slice_classes.append(cls)
                
                slices.append({
                    'image': slice_img,
                    'bboxes': slice_bboxes,
                    'classes': slice_classes,
                    'offset': (x1, y1),
                    'slice_id': (i, j)
                })
        
        return slices
    
    def _get_slice_steps(self, length: int, slice_size: int, overlap: float) -> List[float]:
        """计算切片步进位置"""
        step = slice_size * (1 - overlap)
        steps = []
        pos = 0
        
        while pos < length - slice_size:
            steps.append(pos)
            pos += step
        
        # 确保最后一个切片覆盖边界
        if steps[-1] + slice_size < length:
            steps.append(length - slice_size)
        
        return steps
    
    def _bbox_intersects_slice(
        self,
        bbox: List[float],
        x1: int, y1: int, x2: int, y2: int
    ) -> bool:
        """检查标注框是否与切片相交"""
        return not (bbox[2] < x1 or bbox[0] > x2 or bbox[3] < y1 or bbox[1] > y2)
    
    def process_dataset(
        self,
        images_dir: str,
        labels_dir: str,
        output_dir: str,
        keep_original: bool = True
    ):
        """
        处理整个数据集
        
        【参数】
        images_dir: 图像目录
        labels_dir: 标注目录（YOLO格式）
        output_dir: 输出目录
        keep_original: 是否保留原始图像
        """
        images_path = Path(images_dir)
        labels_path = Path(labels_dir)
        output_path = Path(output_dir)
        
        output_path.mkdir(parents=True, exist_ok=True)
        (output_path / 'images').mkdir(exist_ok=True)
        (output_path / 'labels').mkdir(exist_ok=True)
        
        image_files = list(images_path.glob('*.jpg')) + list(images_path.glob('*.png'))
        
        print(f"处理 {len(image_files)} 张图像...")
        
        slice_count = 0
        
        for img_file in image_files:
            # 读取图像
            image = cv2.imread(str(img_file))
            if image is None:
                continue
            
            # 读取标注
            label_file = labels_path / f"{img_file.stem}.txt"
            bboxes = []
            classes = []
            
            if label_file.exists():
                with open(label_file, 'r') as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) >= 5:
                            cls = int(parts[0])
                            # YOLO格式转像素坐标
                            cx = float(parts[1]) * image.shape[1]
                            cy = float(parts[2]) * image.shape[0]
                            w = float(parts[3]) * image.shape[1]
                            h = float(parts[4]) * image.shape[0]
                            
                            bboxes.append([cx - w/2, cy - h/2, cx + w/2, cy + h/2])
                            classes.append(cls)
            
            # 切片
            slices = self.slice_image(image, bboxes, classes)
            
            # 保存切片
            for idx, slice_data in enumerate(slices):
                slice_name = f"{img_file.stem}_slice_{idx}"
                
                # 保存图像
                cv2.imwrite(
                    str(output_path / 'images' / f"{slice_name}.jpg"),
                    slice_data['image']
                )
                
                # 保存标注
                if slice_data['bboxes']:
                    h, w = slice_data['image'].shape[:2]
                    
                    with open(output_path / 'labels' / f"{slice_name}.txt", 'w') as f:
                        for bbox, cls in zip(slice_data['bboxes'], slice_data['classes']):
                            # 转回YOLO格式
                            cx = (bbox[0] + bbox[2]) / 2 / w
                            cy = (bbox[1] + bbox[3]) / 2 / h
                            bw = (bbox[2] - bbox[0]) / w
                            bh = (bbox[3] - bbox[1]) / h
                            
                            f.write(f"{cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")
                
                slice_count += 1
            
            # 保留原始图像
            if keep_original:
                cv2.imwrite(
                    str(output_path / 'images' / img_file.name),
                    image
                )
                if label_file.exists():
                    import shutil
                    shutil.copy(str(label_file), str(output_path / 'labels' / label_file.name))
        
        print(f"完成！生成 {slice_count} 个切片")
        
        return slice_count


# ==================== 混合增强策略 ====================

class CampusAugmentationConfig:
    """
    校园场景数据增强配置
    
    【增强策略说明】
    针对校园复杂背景（操场、围墙、教学楼）：
    1. Mosaic: 4图拼接，增加场景多样性
    2. Mixup: 图像混合，提升泛化能力
    3. 随机裁剪/缩放: 模拟不同距离视角
    
    【防过拟合策略】
    - 降低Mosaic概率 (0.5 -> 0.3)
    - 增加HSV增强范围
    - 启用RandomErasing模拟遮挡
    """
    
    # Mosaic增强参数
    mosaic_prob = 0.3          # 降低概率，避免过度拼接
    mosaic_scale = (0.3, 1.0)  # 缩放范围
    
    # Mixup增强参数
    mixup_prob = 0.1           # 低概率混合
    mixup_beta = 32.0          # Beta分布参数
    
    # 几何变换
    degrees = 10.0             # 旋转角度
    translate = 0.1            # 平移比例
    scale = (0.5, 1.5)         # 缩放范围
    shear = 0.0                # 剪切角度
    flipud = 0.0               # 上下翻转概率
    fliplr = 0.5               # 左右翻转概率
    
    # HSV色彩增强
    hsv_h = 0.015              # 色调变化
    hsv_s = 0.7                # 饱和度变化
    hsv_v = 0.4                # 明度变化
    
    # 随机擦除（模拟遮挡）
    erasing_prob = 0.2         # 擦除概率
    erasing_scale = (0.02, 0.2) # 擦除区域大小


def apply_mosaic(
    images: List[np.ndarray],
    bboxes_list: List[List[np.ndarray]],
    classes_list: List[List[int]],
    target_size: int = 640
) -> Tuple[np.ndarray, List[np.ndarray], List[int]]:
    """
    Mosaic数据增强
    
    【功能说明】
    将4张图像拼接成一张，增加场景多样性。
    特别适合校园场景，可以同时展示多个区域。
    
    【拼接布局】
    ┌─────────┬─────────┐
    │    A    │    B    │
    ├─────────┼─────────┤
    │    C    │    D    │
    └─────────┴─────────┘
    
    【参数】
    images: 4张输入图像
    bboxes_list: 每张图的标注框列表
    classes_list: 每张图的类别列表
    target_size: 输出尺寸
    
    【返回】
    mosaic_image: 拼接后的图像
    mosaic_bboxes: 转换后的标注框
    mosaic_classes: 对应的类别
    """
    # 创建输出画布
    mosaic_image = np.zeros((target_size * 2, target_size * 2, 3), dtype=np.uint8)
    mosaic_bboxes = []
    mosaic_classes = []
    
    # 随机选择中心点
    cx = random.randint(target_size // 2, target_size * 3 // 2)
    cy = random.randint(target_size // 2, target_size * 3 // 2)
    
    # 放置4张图像
    positions = [
        (cx - target_size, cy - target_size),  # 左上
        (cx, cy - target_size),                 # 右上
        (cx - target_size, cy),                 # 左下
        (cx, cy)                                # 右下
    ]
    
    for i, (img, bboxes, classes) in enumerate(zip(images, bboxes_list, classes_list)):
        if img is None:
            continue
        
        h, w = img.shape[:2]
        x_offset, y_offset = positions[i]
        
        # 计算放置区域
        x1 = max(0, x_offset)
        y1 = max(0, y_offset)
        x2 = min(target_size * 2, x_offset + w)
        y2 = min(target_size * 2, y_offset + h)
        
        # 计算源图像裁剪区域
        src_x1 = max(0, -x_offset)
        src_y1 = max(0, -y_offset)
        src_x2 = src_x1 + (x2 - x1)
        src_y2 = src_y1 + (y2 - y1)
        
        # 放置图像
        mosaic_image[y1:y2, x1:x2] = img[src_y1:src_y2, src_x1:src_x2]
        
        # 转换标注框坐标
        for bbox, cls in zip(bboxes, classes):
            new_bbox = [
                bbox[0] + x_offset,
                bbox[1] + y_offset,
                bbox[2] + x_offset,
                bbox[3] + y_offset
            ]
            
            # 裁剪到有效区域
            new_bbox = [
                max(0, min(target_size * 2, new_bbox[0])),
                max(0, min(target_size * 2, new_bbox[1])),
                max(0, min(target_size * 2, new_bbox[2])),
                max(0, min(target_size * 2, new_bbox[3]))
            ]
            
            # 检查有效性
            if new_bbox[2] > new_bbox[0] and new_bbox[3] > new_bbox[1]:
                mosaic_bboxes.append(new_bbox)
                mosaic_classes.append(cls)
    
    return mosaic_image, mosaic_bboxes, mosaic_classes


def apply_mixup(
    image1: np.ndarray,
    image2: np.ndarray,
    bboxes1: List[np.ndarray],
    bboxes2: List[np.ndarray],
    classes1: List[int],
    classes2: List[int],
    alpha: float = 32.0
) -> Tuple[np.ndarray, List[np.ndarray], List[int]]:
    """
    Mixup数据增强
    
    【功能说明】
    将两张图像按比例混合，提升模型泛化能力。
    
    【数学公式】
    mixed_image = λ * image1 + (1 - λ) * image2
    其中 λ ~ Beta(alpha, alpha)
    
    【参数】
    image1, image2: 输入图像
    bboxes1, bboxes2: 对应的标注框
    classes1, classes2: 对应的类别
    alpha: Beta分布参数
    
    【返回】
    mixed_image: 混合后的图像
    mixed_bboxes: 合并的标注框
    mixed_classes: 合并的类别
    """
    # 采样混合比例
    lam = np.random.beta(alpha, alpha)
    
    # 调整图像尺寸一致
    h = max(image1.shape[0], image2.shape[0])
    w = max(image1.shape[1], image2.shape[1])
    
    img1 = cv2.resize(image1, (w, h))
    img2 = cv2.resize(image2, (w, h))
    
    # 混合图像
    mixed_image = (lam * img1 + (1 - lam) * img2).astype(np.uint8)
    
    # 合并标注
    mixed_bboxes = bboxes1 + bboxes2
    mixed_classes = classes1 + classes2
    
    return mixed_image, mixed_bboxes, mixed_classes


# ==================== Albumentations恶劣天气模拟 ====================

class CampusWeatherAugmentation:
    """
    校园恶劣天气数据增强
    
    【功能说明】
    使用Albumentations库模拟校园常见恶劣条件：
    1. 晨昏场景：低光照、色温偏移
    2. 大雾天气：能见度降低
    3. 逆光条件：强光对比
    4. 雨雪天气：雨滴/雪花遮挡
    
    【使用场景】
    - 清晨/傍晚的监控画面
    - 雾霾天气的操场
    - 逆光下的围墙区域
    """
    
    def __init__(self):
        try:
            import albumentations as A
            self.A = A
            self.available = True
        except ImportError:
            print("警告: albumentations未安装，部分功能不可用")
            self.available = False
    
    def get_transforms(self, mode: str = 'train') -> 'Compose':
        """
        获取数据增强变换
        
        【参数】
        mode: 'train' 或 'val'
        
        【返回】
        Albumentations Compose对象
        """
        if not self.available:
            return None
        
        if mode == 'train':
            return self.A.Compose([
                # ===== 晨昏场景模拟 =====
                self.A.OneOf([
                    # 黄昏：暖色调、低对比度
                    self.A.Sequential([
                        self.A.RandomBrightnessContrast(
                            brightness_limit=(-0.3, -0.1),
                            contrast_limit=(-0.2, 0.0),
                            p=1.0
                        ),
                        self.A.HueSaturationValue(
                            hue_shift_limit=(0, 20),  # 暖色调偏移
                            sat_shift_limit=(0, 20),
                            val_shift_limit=(-30, 0),
                            p=1.0
                        )
                    ], p=0.3),
                    
                    # 清晨：冷色调、雾气
                    self.A.Sequential([
                        self.A.RandomBrightnessContrast(
                            brightness_limit=(-0.2, 0.0),
                            contrast_limit=(-0.3, -0.1),
                            p=1.0
                        ),
                        self.A.HueSaturationValue(
                            hue_shift_limit=(-20, 0),  # 冷色调偏移
                            sat_shift_limit=(-20, 0),
                            val_shift_limit=(-20, 10),
                            p=1.0
                        )
                    ], p=0.3),
                ], p=0.4),
                
                # ===== 大雾天气模拟 =====
                self.A.OneOf([
                    self.A.RandomFog(fog_coef_lower=0.2, fog_coef_upper=0.5, p=1.0),
                    self.A.GaussianBlur(blur_limit=(3, 7), p=1.0),
                    self.A.MotionBlur(blur_limit=5, p=1.0),
                ], p=0.2),
                
                # ===== 逆光条件模拟 =====
                self.A.OneOf([
                    # 强光过曝
                    self.A.Sequential([
                        self.A.RandomBrightnessContrast(
                            brightness_limit=(0.2, 0.5),
                            contrast_limit=(0.2, 0.5),
                            p=1.0
                        ),
                        self.A.RandomSunFlare(
                            src_radius=100,
                            src_color=(255, 255, 255),
                            p=0.5
                        )
                    ], p=0.5),
                    
                    # 阴影区域
                    self.A.RandomShadow(
                        shadow_roi=(0, 0, 1, 1),
                        num_shadows_lower=1,
                        num_shadows_upper=3,
                        shadow_dimension=5,
                        p=0.5
                    ),
                ], p=0.2),
                
                # ===== 雨雪天气模拟 =====
                self.A.OneOf([
                    self.A.RandomRain(
                        slant_lower=-10,
                        slant_upper=10,
                        drop_length=20,
                        drop_width=1,
                        drop_color=(200, 200, 200),
                        blur_value=3,
                        brightness_coefficient=0.8,
                        p=1.0
                    ),
                    self.A.RandomSnow(
                        snow_point_lower=0.1,
                        snow_point_upper=0.3,
                        brightness_coeff=2.5,
                        p=1.0
                    ),
                ], p=0.15),
                
                # ===== 噪声和压缩 =====
                self.A.OneOf([
                    self.A.GaussNoise(var_limit=(10.0, 50.0), p=1.0),
                    self.A.ISONoise(intensity=(0.1, 0.5), p=1.0),
                    self.A.ImageCompression(quality_lower=60, quality_upper=100, p=1.0),
                ], p=0.2),
                
                # ===== 基础几何变换 =====
                self.A.HorizontalFlip(p=0.5),
                self.A.ShiftScaleRotate(
                    shift_limit=0.1,
                    scale_limit=0.2,
                    rotate_limit=10,
                    border_mode=cv2.BORDER_CONSTANT,
                    p=0.5
                ),
                
                # ===== 随机擦除（模拟遮挡） =====
                self.A.CoarseDropout(
                    max_holes=8,
                    max_height=32,
                    max_width=32,
                    min_holes=1,
                    min_height=8,
                    min_width=8,
                    fill_value=0,
                    p=0.2
                ),
                
            ], bbox_params=self.A.BboxParams(
                format='pascal_voc',
                label_fields=['class_labels'],
                min_visibility=0.3
            ))
        
        else:  # val mode
            return self.A.Compose([
                self.A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
            ], bbox_params=self.A.BboxParams(
                format='pascal_voc',
                label_fields=['class_labels']
            ))
    
    def apply(
        self,
        image: np.ndarray,
        bboxes: List[List[float]],
        classes: List[int],
        mode: str = 'train'
    ) -> Tuple[np.ndarray, List[List[float]], List[int]]:
        """
        应用数据增强
        
        【参数】
        image: 输入图像
        bboxes: 标注框列表
        classes: 类别列表
        mode: 'train' 或 'val'
        
        【返回】
        augmented_image: 增强后的图像
        augmented_bboxes: 转换后的标注框
        augmented_classes: 对应的类别
        """
        if not self.available:
            return image, bboxes, classes
        
        transforms = self.get_transforms(mode)
        
        if transforms is None:
            return image, bboxes, classes
        
        try:
            transformed = transforms(
                image=image,
                bboxes=bboxes,
                class_labels=classes
            )
            
            return (
                transformed['image'],
                list(transformed['bboxes']),
                transformed['class_labels']
            )
        except Exception as e:
            print(f"增强失败: {e}")
            return image, bboxes, classes


# ==================== 自定义YOLO数据集类 ====================

class CampusDataset:
    """
    校园安防数据集类
    
    【功能说明】
    整合SAHI切片、混合增强、恶劣天气模拟的完整数据集类。
    可直接集成到YOLO训练流程中。
    
    【使用方法】
    在data.yaml中配置：
    ```yaml
    path: ./data/campus
    train: images/train
    val: images/val
    
    # 增强配置
    augmentation:
      mosaic: 0.3
      mixup: 0.1
      weather: 0.3
      sahi_slice: true
    ```
    """
    
    def __init__(
        self,
        images_dir: str,
        labels_dir: str,
        config: CampusAugmentationConfig = None,
        slice_config: SliceConfig = None
    ):
        self.images_dir = Path(images_dir)
        self.labels_dir = Path(labels_dir)
        self.config = config or CampusAugmentationConfig()
        
        # 初始化组件
        self.slicer = SAHISlicer(slice_config)
        self.weather_aug = CampusWeatherAugmentation()
        
        # 加载图像列表
        self.image_files = list(self.images_dir.glob('*.jpg')) + list(self.images_dir.glob('*.png'))
        
        print(f"加载数据集: {len(self.image_files)} 张图像")
    
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        """
        获取单个样本
        
        【返回】
        image: 图像
        target: {'bboxes': [...], 'classes': [...]}
        """
        img_file = self.image_files[idx]
        
        # 读取图像
        image = cv2.imread(str(img_file))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # 读取标注
        label_file = self.labels_dir / f"{img_file.stem}.txt"
        bboxes = []
        classes = []
        
        if label_file.exists():
            with open(label_file, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        cls = int(parts[0])
                        cx = float(parts[1]) * image.shape[1]
                        cy = float(parts[2]) * image.shape[0]
                        w = float(parts[3]) * image.shape[1]
                        h = float(parts[4]) * image.shape[0]
                        
                        bboxes.append([cx - w/2, cy - h/2, cx + w/2, cy + h/2])
                        classes.append(cls)
        
        # 应用数据增强
        if random.random() < self.config.weather_aug_prob:
            image, bboxes, classes = self.weather_aug.apply(image, bboxes, classes)
        
        target = {
            'bboxes': bboxes,
            'classes': classes,
            'image_id': img_file.stem
        }
        
        return image, target
    
    def get_mosaic_batch(self, indices: List[int] = None):
        """
        获取Mosaic增强的批次
        
        【参数】
        indices: 4个图像索引，为None时随机选择
        
        【返回】
        mosaic_image: 拼接后的图像
        target: {'bboxes': [...], 'classes': [...]}
        """
        if indices is None:
            indices = random.sample(range(len(self)), 4)
        
        images = []
        bboxes_list = []
        classes_list = []
        
        for idx in indices:
            img, target = self[idx]
            images.append(img)
            bboxes_list.append(target['bboxes'])
            classes_list.append(target['classes'])
        
        mosaic_img, mosaic_bboxes, mosaic_classes = apply_mosaic(
            images, bboxes_list, classes_list
        )
        
        return mosaic_img, {
            'bboxes': mosaic_bboxes,
            'classes': mosaic_classes
        }


# ==================== 命令行工具 ====================

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='数据预处理流水线')
    parser.add_argument('--mode', type=str, default='slice',
                       choices=['slice', 'augment', 'all'],
                       help='处理模式')
    parser.add_argument('--images', type=str, required=True,
                       help='图像目录')
    parser.add_argument('--labels', type=str, required=True,
                       help='标注目录')
    parser.add_argument('--output', type=str, required=True,
                       help='输出目录')
    
    args = parser.parse_args()
    
    if args.mode in ['slice', 'all']:
        print("\n=== SAHI切片处理 ===")
        slicer = SAHISlicer()
        slicer.process_dataset(args.images, args.labels, args.output)
    
    if args.mode in ['augment', 'all']:
        print("\n=== 数据增强处理 ===")
        weather_aug = CampusWeatherAugmentation()
        
        images_path = Path(args.images)
        output_path = Path(args.output) / 'augmented'
        output_path.mkdir(parents=True, exist_ok=True)
        
        for img_file in list(images_path.glob('*.jpg'))[:10]:  # 示例处理10张
            image = cv2.imread(str(img_file))
            aug_img, _, _ = weather_aug.apply(image, [], [], mode='train')
            
            cv2.imwrite(str(output_path / f"aug_{img_file.name}"), aug_img)
        
        print(f"增强图像已保存到: {output_path}")


if __name__ == '__main__':
    main()
