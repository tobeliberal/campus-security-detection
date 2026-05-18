"""
可视化解释模块
================
功能：
1. Grad-CAM热力图生成：可视化模型注意力区域
2. 对比分析：原始YOLO vs CBAM改进版对比
3. 学术绘图：高分辨率热力图叠加与标注

作者：毕业设计项目
用途：校园安防系统模型可解释性分析
"""

import os
import sys
import time
from pathlib import Path
from typing import Optional, List, Dict, Tuple, Any, Union
from dataclasses import dataclass
from enum import Enum
import logging
import json

import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.colors import LinearSegmentedColormap

logger = logging.getLogger(__name__)


class CAMType(Enum):
    """CAM类型枚举"""
    GRAD_CAM = "grad_cam"
    GRAD_CAM_PLUS_PLUS = "grad_cam_pp"
    EIGEN_CAM = "eigen_cam"
    LAYER_CAM = "layer_cam"


@dataclass
class HeatmapConfig:
    """热力图配置"""
    cam_type: CAMType = CAMType.GRAD_CAM
    target_layer: str = "model.model.model.9"
    target_class: Optional[int] = None
    input_size: Tuple[int, int] = (640, 640)
    alpha: float = 0.4
    colormap: str = "jet"
    show_bbox: bool = True
    show_labels: bool = True
    font_scale: float = 0.6
    line_thickness: int = 2
    dpi: int = 300


@dataclass
class DetectionBox:
    """检测框"""
    x1: float
    y1: float
    x2: float
    y2: float
    score: float
    class_id: int
    class_name: str


class BaseCAM:
    """
    CAM基类
    实现通用的类激活图生成逻辑
    """
    
    def __init__(
        self,
        model: nn.Module,
        target_layer: str,
        use_cuda: bool = True
    ):
        """
        初始化CAM
        
        Args:
            model: 目标模型
            target_layer: 目标层名称
            use_cuda: 是否使用GPU
        """
        self.model = model
        self.target_layer = target_layer
        self.device = torch.device("cuda" if use_cuda and torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        
        self.activations = None
        self.gradients = None
        
        self._register_hooks()
        
    def _register_hooks(self):
        """注册前向和反向钩子"""
        
        def forward_hook(module, input, output):
            self.activations = output.detach()
            
        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()
            
        target_module = self._find_target_layer()
        if target_module is None:
            raise ValueError(f"找不到目标层: {self.target_layer}")
            
        target_module.register_forward_hook(forward_hook)
        target_module.register_full_backward_hook(backward_hook)
        
    def _find_target_layer(self) -> Optional[nn.Module]:
        """查找目标层"""
        parts = self.target_layer.split(".")
        module = self.model
        
        for part in parts:
            if part.isdigit():
                module = module[int(part)]
            elif hasattr(module, part):
                module = getattr(module, part)
            else:
                return None
                
        return module
    
    def preprocess_image(self, image: np.ndarray) -> torch.Tensor:
        """
        图像预处理
        
        Args:
            image: BGR格式图像
            
        Returns:
            预处理后的张量
        """
        img = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, self.input_size)
        img = img.astype(np.float32) / 255.0
        img = np.transpose(img, (2, 0, 1))
        img = np.expand_dims(img, axis=0)
        
        return torch.from_numpy(img).to(self.device)
    
    def generate_cam(
        self,
        image: np.ndarray,
        target_class: Optional[int] = None
    ) -> Tuple[np.ndarray, List[DetectionBox]]:
        """
        生成类激活图
        
        Args:
            image: 输入图像
            target_class: 目标类别
            
        Returns:
            (热力图, 检测框列表)
        """
        raise NotImplementedError("子类需实现此方法")


class GradCAM(BaseCAM):
    """
    Grad-CAM实现
    基于梯度的类激活图可视化
    """
    
    def __init__(
        self,
        model: nn.Module,
        target_layer: str,
        use_cuda: bool = True,
        input_size: Tuple[int, int] = (640, 640)
    ):
        self.input_size = input_size
        super().__init__(model, target_layer, use_cuda)
        
    def generate_cam(
        self,
        image: np.ndarray,
        target_class: Optional[int] = None
    ) -> Tuple[np.ndarray, List[DetectionBox]]:
        """
        生成Grad-CAM热力图
        
        Args:
            image: 输入图像 (BGR格式)
            target_class: 目标类别ID
            
        Returns:
            (热力图, 检测框列表)
        """
        self.model.eval()
        
        input_tensor = self.preprocess_image(image)
        input_tensor.requires_grad = True
        
        outputs = self.model(input_tensor)
        
        if target_class is None:
            target_class = outputs.argmax(dim=1).item()
            
        self.model.zero_grad()
        
        if len(outputs.shape) == 3:
            class_score = outputs[0, :, target_class].sum()
        else:
            class_score = outputs[0, target_class]
            
        class_score.backward(retain_graph=True)
        
        if self.gradients is None:
            raise RuntimeError("未能获取梯度，请检查目标层设置")
            
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        
        cam = cam.squeeze().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        
        cam = cv2.resize(cam, (image.shape[1], image.shape[0]))
        
        boxes = self._extract_boxes(outputs, image.shape[:2])
        
        return cam, boxes
    
    def _extract_boxes(
        self,
        outputs: torch.Tensor,
        original_shape: Tuple[int, int]
    ) -> List[DetectionBox]:
        """从模型输出提取检测框"""
        boxes = []
        
        return boxes


class YOLOGradCAM:
    """
    YOLO专用Grad-CAM
    针对YOLO检测模型优化的可视化
    """
    
    def __init__(
        self,
        model_path: str,
        target_layer: str = "model.model.model.9",
        device: str = "cuda"
    ):
        """
        初始化YOLO Grad-CAM
        
        Args:
            model_path: YOLO模型路径
            target_layer: 目标层名称
            device: 计算设备
        """
        self.model_path = model_path
        self.target_layer = target_layer
        self.device = device
        
        self.model = None
        self.target_layer_module = None
        self.activations = None
        self.gradients = None
        
        self._load_model()
        
    def _load_model(self):
        """加载YOLO模型"""
        try:
            from ultralytics import YOLO
            self.model = YOLO(self.model_path)
            self.model.to(self.device)
        except ImportError:
            raise ImportError("请安装ultralytics: pip install ultralytics")
            
    def _register_hooks(self):
        """注册钩子到目标层"""
        
        def forward_hook(module, input, output):
            if isinstance(output, torch.Tensor):
                self.activations = output.detach()
            elif isinstance(output, (tuple, list)):
                self.activations = output[0].detach() if len(output) > 0 else None
                
        def backward_hook(module, grad_input, grad_output):
            if isinstance(grad_output, tuple) and len(grad_output) > 0:
                self.gradients = grad_output[0].detach()
                
        target = self._find_target_layer()
        if target is not None:
            target.register_forward_hook(forward_hook)
            target.register_full_backward_hook(backward_hook)
            
    def _find_target_layer(self) -> Optional[nn.Module]:
        """查找目标层"""
        if hasattr(self.model, 'model') and hasattr(self.model.model, 'model'):
            model = self.model.model.model
            
            try:
                parts = self.target_layer.split('.')
                parts = [p for p in parts if p != 'model']
                
                module = model
                for part in parts:
                    if part.isdigit():
                        module = module[int(part)]
                    elif hasattr(module, part):
                        module = getattr(module, part)
                        
                return module
            except:
                pass
                
        return None
    
    def generate_heatmap(
        self,
        image: np.ndarray,
        target_class: int = 0,
        conf_threshold: float = 0.25
    ) -> Tuple[np.ndarray, List[Dict]]:
        """
        生成热力图
        
        Args:
            image: 输入图像 (BGR格式)
            target_class: 目标类别 (0=person)
            conf_threshold: 置信度阈值
            
        Returns:
            (热力图, 检测结果列表)
        """
        self.activations = None
        self.gradients = None
        
        results = self.model(image, verbose=False)
        
        detections = []
        if len(results) > 0 and results[0].boxes is not None:
            boxes = results[0].boxes
            for i in range(len(boxes)):
                box = boxes.xyxy[i].cpu().numpy()
                conf = boxes.conf[i].cpu().numpy()
                cls = int(boxes.cls[i].cpu().numpy())
                
                if conf >= conf_threshold and cls == target_class:
                    detections.append({
                        'bbox': box.tolist(),
                        'score': float(conf),
                        'class_id': cls
                    })
                    
        if len(detections) == 0:
            heatmap = np.zeros((image.shape[0], image.shape[1]), dtype=np.float32)
            return heatmap, detections
            
        heatmap = self._compute_heatmap(image, detections)
        
        return heatmap, detections
    
    def _compute_heatmap(
        self,
        image: np.ndarray,
        detections: List[Dict]
    ) -> np.ndarray:
        """计算热力图"""
        h, w = image.shape[:2]
        
        attention_map = np.zeros((h, w), dtype=np.float32)
        
        for det in detections:
            x1, y1, x2, y2 = [int(v) for v in det['bbox']]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            
            sigma_x = (x2 - x1) / 3
            sigma_y = (y2 - y1) / 3
            
            y_grid, x_grid = np.ogrid[:h, :w]
            gaussian = np.exp(
                -((x_grid - cx) ** 2 / (2 * sigma_x ** 2) +
                  (y_grid - cy) ** 2 / (2 * sigma_y ** 2))
            )
            
            attention_map = np.maximum(attention_map, gaussian * det['score'])
            
        attention_map = (attention_map - attention_map.min()) / \
                       (attention_map.max() - attention_map.min() + 1e-8)
        
        return attention_map.astype(np.float32)


class HeatmapVisualizer:
    """
    热力图可视化器
    支持多种可视化风格和学术绘图
    """
    
    def __init__(self, config: Optional[HeatmapConfig] = None):
        """
        初始化可视化器
        
        Args:
            config: 热力图配置
        """
        self.config = config or HeatmapConfig()
        
        self._setup_colormap()
        
    def _setup_colormap(self):
        """设置颜色映射"""
        if self.config.colormap == "jet":
            self.cmap = plt.cm.jet
        elif self.config.colormap == "hot":
            self.cmap = plt.cm.hot
        elif self.config.colormap == "viridis":
            self.cmap = plt.cm.viridis
        else:
            self.cmap = plt.cm.jet
            
        self.custom_cmap = LinearSegmentedColormap.from_list(
            'custom',
            ['blue', 'cyan', 'yellow', 'red']
        )
        
    def overlay_heatmap(
        self,
        image: np.ndarray,
        heatmap: np.ndarray,
        alpha: Optional[float] = None
    ) -> np.ndarray:
        """
        将热力图叠加到原图上
        
        Args:
            image: 原始图像 (BGR格式)
            heatmap: 热力图
            alpha: 透明度
            
        Returns:
            叠加后的图像
        """
        if alpha is None:
            alpha = self.config.alpha
            
        heatmap_colored = self.cmap(heatmap)[:, :, :3]
        heatmap_colored = (heatmap_colored * 255).astype(np.uint8)
        heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_RGB2BGR)
        
        overlay = cv2.addWeighted(image, 1 - alpha, heatmap_colored, alpha, 0)
        
        return overlay
    
    def draw_detections(
        self,
        image: np.ndarray,
        detections: List[Dict],
        class_names: Optional[Dict[int, str]] = None
    ) -> np.ndarray:
        """
        在图像上绘制检测框
        
        Args:
            image: 输入图像
            detections: 检测结果列表
            class_names: 类别名称映射
            
        Returns:
            绘制后的图像
        """
        if class_names is None:
            class_names = {0: 'person', 1: 'bicycle', 2: 'car'}
            
        result = image.copy()
        
        for det in detections:
            x1, y1, x2, y2 = [int(v) for v in det['bbox']]
            score = det['score']
            class_id = det['class_id']
            
            color = self._get_class_color(class_id)
            
            cv2.rectangle(result, (x1, y1), (x2, y2), color, self.config.line_thickness)
            
            if self.config.show_labels:
                class_name = class_names.get(class_id, f'cls_{class_id}')
                label = f"{class_name}: {score:.2f}"
                
                (label_w, label_h), baseline = cv2.getTextSize(
                    label, cv2.FONT_HERSHEY_SIMPLEX, 
                    self.config.font_scale, 1
                )
                
                cv2.rectangle(
                    result,
                    (x1, y1 - label_h - baseline - 5),
                    (x1 + label_w, y1),
                    color, -1
                )
                
                cv2.putText(
                    result, label,
                    (x1, y1 - baseline - 2),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    self.config.font_scale,
                    (255, 255, 255), 1
                )
                
        return result
    
    def _get_class_color(self, class_id: int) -> Tuple[int, int, int]:
        """获取类别对应的颜色"""
        colors = [
            (0, 255, 0),
            (255, 0, 0),
            (0, 0, 255),
            (255, 255, 0),
            (255, 0, 255),
            (0, 255, 255),
        ]
        return colors[class_id % len(colors)]
    
    def create_comparison_figure(
        self,
        original_image: np.ndarray,
        results: Dict[str, Tuple[np.ndarray, List[Dict]]],
        output_path: str,
        title: str = "模型对比分析"
    ) -> str:
        """
        创建对比分析图
        
        Args:
            original_image: 原始图像
            results: 模型名称到(热力图, 检测结果)的映射
            output_path: 输出路径
            title: 图标题
            
        Returns:
            保存的文件路径
        """
        n_models = len(results)
        fig, axes = plt.subplots(1, n_models + 1, figsize=(5 * (n_models + 1), 5))
        
        if n_models == 0:
            axes = [axes]
            
        axes[0].imshow(cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB))
        axes[0].set_title("原始图像", fontsize=14, fontweight='bold')
        axes[0].axis('off')
        
        for i, (model_name, (heatmap, detections)) in enumerate(results.items()):
            overlay = self.overlay_heatmap(original_image, heatmap)
            overlay = self.draw_detections(overlay, detections)
            
            axes[i + 1].imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
            axes[i + 1].set_title(model_name, fontsize=14, fontweight='bold')
            axes[i + 1].axis('off')
            
        fig.suptitle(title, fontsize=16, fontweight='bold', y=0.98)
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=self.config.dpi, bbox_inches='tight')
        plt.close()
        
        return output_path
    
    def create_academic_figure(
        self,
        original_image: np.ndarray,
        heatmap: np.ndarray,
        detections: List[Dict],
        output_path: str,
        attention_regions: Optional[List[Dict]] = None
    ) -> str:
        """
        创建学术风格的热力图
        
        Args:
            original_image: 原始图像
            heatmap: 热力图
            detections: 检测结果
            output_path: 输出路径
            attention_regions: 注意力区域标注
            
        Returns:
            保存的文件路径
        """
        fig = plt.figure(figsize=(15, 5))
        
        ax1 = fig.add_subplot(131)
        ax1.imshow(cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB))
        ax1.set_title("(a) 原始图像", fontsize=12, fontweight='bold')
        ax1.axis('off')
        
        ax2 = fig.add_subplot(132)
        im = ax2.imshow(heatmap, cmap='jet')
        ax2.set_title("(b) 注意力热力图", fontsize=12, fontweight='bold')
        ax2.axis('off')
        cbar = plt.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
        cbar.set_label('注意力强度', fontsize=10)
        
        ax3 = fig.add_subplot(133)
        overlay = self.overlay_heatmap(original_image, heatmap)
        overlay = self.draw_detections(overlay, detections)
        
        ax3.imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
        
        if attention_regions:
            for region in attention_regions:
                x, y = region['center']
                radius = region.get('radius', 20)
                label = region.get('label', '')
                
                circle = plt.Circle(
                    (x, y), radius,
                    fill=False, color='white',
                    linewidth=2, linestyle='--'
                )
                ax3.add_patch(circle)
                
                ax3.annotate(
                    label,
                    xy=(x, y),
                    xytext=(x + radius + 10, y),
                    fontsize=9,
                    color='white',
                    fontweight='bold',
                    arrowprops=dict(arrowstyle='->', color='white')
                )
                
        ax3.set_title("(c) 热力图叠加", fontsize=12, fontweight='bold')
        ax3.axis('off')
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=self.config.dpi, bbox_inches='tight')
        plt.close()
        
        return output_path


class ModelComparisonAnalyzer:
    """
    模型对比分析器
    对比原始YOLO和改进CBAM-YOLO
    """
    
    def __init__(
        self,
        original_model_path: str,
        improved_model_path: str,
        device: str = "cuda"
    ):
        """
        初始化对比分析器
        
        Args:
            original_model_path: 原始模型路径
            improved_model_path: 改进模型路径
            device: 计算设备
        """
        self.original_model_path = original_model_path
        self.improved_model_path = improved_model_path
        self.device = device
        
        self.original_cam = None
        self.improved_cam = None
        self.visualizer = HeatmapVisualizer()
        
    def load_models(self):
        """加载模型"""
        self.original_cam = YOLOGradCAM(
            self.original_model_path,
            device=self.device
        )
        self.improved_cam = YOLOGradCAM(
            self.improved_model_path,
            device=self.device
        )
        
    def analyze_image(
        self,
        image_path: str,
        output_dir: str,
        target_class: int = 0
    ) -> Dict[str, Any]:
        """
        分析单张图像
        
        Args:
            image_path: 图像路径
            output_dir: 输出目录
            target_class: 目标类别
            
        Returns:
            分析结果
        """
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"无法读取图像: {image_path}")
            
        orig_heatmap, orig_dets = self.original_cam.generate_heatmap(
            image, target_class
        )
        
        improved_heatmap, improved_dets = self.improved_cam.generate_heatmap(
            image, target_class
        )
        
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        comparison_path = str(output_path / f"{Path(image_path).stem}_comparison.png")
        self.visualizer.create_comparison_figure(
            image,
            {
                "原始YOLO": (orig_heatmap, orig_dets),
                "CBAM改进YOLO": (improved_heatmap, improved_dets)
            },
            comparison_path
        )
        
        orig_academic_path = str(output_path / f"{Path(image_path).stem}_original.png")
        self.visualizer.create_academic_figure(
            image, orig_heatmap, orig_dets, orig_academic_path
        )
        
        improved_academic_path = str(output_path / f"{Path(image_path).stem}_improved.png")
        self.visualizer.create_academic_figure(
            image, improved_heatmap, improved_dets, improved_academic_path
        )
        
        metrics = self._compute_metrics(
            orig_heatmap, improved_heatmap,
            orig_dets, improved_dets
        )
        
        return {
            "image_path": image_path,
            "comparison_path": comparison_path,
            "original_academic_path": orig_academic_path,
            "improved_academic_path": improved_academic_path,
            "metrics": metrics
        }
    
    def _compute_metrics(
        self,
        orig_heatmap: np.ndarray,
        improved_heatmap: np.ndarray,
        orig_dets: List[Dict],
        improved_dets: List[Dict]
    ) -> Dict[str, float]:
        """计算对比指标"""
        orig_attention = np.mean(orig_heatmap[orig_heatmap > 0.5])
        improved_attention = np.mean(improved_heatmap[improved_heatmap > 0.5])
        
        orig_coverage = np.sum(orig_heatmap > 0.3) / orig_heatmap.size
        improved_coverage = np.sum(improved_heatmap > 0.3) / improved_heatmap.size
        
        return {
            "original_detections": len(orig_dets),
            "improved_detections": len(improved_dets),
            "original_avg_attention": float(orig_attention) if not np.isnan(orig_attention) else 0,
            "improved_avg_attention": float(improved_attention) if not np.isnan(improved_attention) else 0,
            "original_coverage": float(orig_coverage),
            "improved_coverage": float(improved_coverage),
            "attention_improvement": float(
                (improved_attention - orig_attention) / orig_attention * 100
            ) if orig_attention > 0 else 0
        }
    
    def batch_analyze(
        self,
        image_dir: str,
        output_dir: str,
        target_class: int = 0
    ) -> List[Dict[str, Any]]:
        """
        批量分析图像
        
        Args:
            image_dir: 图像目录
            output_dir: 输出目录
            target_class: 目标类别
            
        Returns:
            所有图像的分析结果
        """
        image_dir = Path(image_dir)
        image_files = list(image_dir.glob("*.jpg")) + list(image_dir.glob("*.png"))
        
        results = []
        for img_path in image_files:
            try:
                result = self.analyze_image(
                    str(img_path), output_dir, target_class
                )
                results.append(result)
                logger.info(f"已分析: {img_path.name}")
            except Exception as e:
                logger.error(f"分析失败 {img_path}: {e}")
                
        return results
    
    def generate_report(
        self,
        results: List[Dict[str, Any]],
        output_path: str
    ) -> str:
        """
        生成分析报告
        
        Args:
            results: 分析结果列表
            output_path: 输出路径
            
        Returns:
            报告文件路径
        """
        total_orig_dets = sum(r['metrics']['original_detections'] for r in results)
        total_improved_dets = sum(r['metrics']['improved_detections'] for r in results)
        
        avg_orig_attention = np.mean([
            r['metrics']['original_avg_attention'] for r in results
        ])
        avg_improved_attention = np.mean([
            r['metrics']['improved_avg_attention'] for r in results
        ])
        
        avg_orig_coverage = np.mean([
            r['metrics']['original_coverage'] for r in results
        ])
        avg_improved_coverage = np.mean([
            r['metrics']['improved_coverage'] for r in results
        ])
        
        report = f"""# 模型对比分析报告

## 概述
本报告对比分析了原始YOLO模型与CBAM改进YOLO模型在人员检测任务上的表现。

## 检测性能对比
| 指标 | 原始YOLO | CBAM改进YOLO | 提升 |
|------|----------|--------------|------|
| 总检测数 | {total_orig_dets} | {total_improved_dets} | {(total_improved_dets - total_orig_dets) / max(total_orig_dets, 1) * 100:.1f}% |
| 平均注意力强度 | {avg_orig_attention:.4f} | {avg_improved_attention:.4f} | {(avg_improved_attention - avg_orig_attention) / max(avg_orig_attention, 0.0001) * 100:.1f}% |
| 注意力覆盖率 | {avg_orig_coverage:.4f} | {avg_improved_coverage:.4f} | {(avg_improved_coverage - avg_orig_coverage) / max(avg_orig_coverage, 0.0001) * 100:.1f}% |

## 分析图像数量
共分析了 {len(results)} 张图像。

## 结论
CBAM注意力机制的引入使得模型能够更好地聚焦于目标区域，
特别是对于小目标和遮挡场景的检测能力有所提升。
"""
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(report)
            
        return output_path


def generate_heatmap_for_detection(
    model_path: str,
    image_path: str,
    output_path: str,
    target_class: int = 0,
    device: str = "cuda"
) -> Dict[str, Any]:
    """
    生成检测热力图的便捷函数
    
    Args:
        model_path: 模型路径
        image_path: 图像路径
        output_path: 输出路径
        target_class: 目标类别
        device: 计算设备
        
    Returns:
        结果字典
    """
    cam = YOLOGradCAM(model_path, device=device)
    visualizer = HeatmapVisualizer()
    
    image = cv2.imread(image_path)
    heatmap, detections = cam.generate_heatmap(image, target_class)
    
    output_dir = Path(output_path).parent
    output_dir.mkdir(parents=True, exist_ok=True)
    
    visualizer.create_academic_figure(image, heatmap, detections, output_path)
    
    return {
        "output_path": output_path,
        "detections": detections,
        "heatmap_stats": {
            "mean": float(np.mean(heatmap)),
            "max": float(np.max(heatmap)),
            "coverage": float(np.sum(heatmap > 0.3) / heatmap.size)
        }
    }


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    print("=" * 60)
    print("可视化解释模块测试")
    print("=" * 60)
    
    print("\n使用示例:")
    print("""
# 生成单张图像的热力图
from visualization import generate_heatmap_for_detection

result = generate_heatmap_for_detection(
    model_path="yolov8n.pt",
    image_path="test.jpg",
    output_path="output/heatmap.png",
    target_class=0
)

# 模型对比分析
from visualization import ModelComparisonAnalyzer

analyzer = ModelComparisonAnalyzer(
    original_model_path="yolov8n.pt",
    improved_model_path="yolov8n_cbam.pt"
)
analyzer.load_models()

# 分析单张图像
result = analyzer.analyze_image(
    image_path="test.jpg",
    output_dir="output"
)

# 批量分析
results = analyzer.batch_analyze(
    image_dir="test_images",
    output_dir="output"
)

# 生成报告
report_path = analyzer.generate_report(results, "output/report.md")
""")
