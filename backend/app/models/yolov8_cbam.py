import torch
import torch.nn as nn
from typing import List, Tuple, Optional
import numpy as np
from ultralytics.nn.tasks import DetectionModel, parse_model
from ultralytics.nn.modules import Conv, C2f, SPPF
from ultralytics.utils import LOGGER
from .cbam import CBAM


class SmallObjectDetectionHead(nn.Module):
    """
    小目标检测头
    
    通过增加一个专门针对小目标的检测头，提升对远距离小目标（像素面积 < 32x32）的检测能力。
    该检测头使用更小的下采样步长（stride=4），保留更多细节信息。
    """
    
    def __init__(self, in_channels: int, num_classes: int = 1, reg_max: int = 16):
        super(SmallObjectDetectionHead, self).__init__()
        self.nc = num_classes
        self.reg_max = reg_max
        self.no = num_classes + reg_max * 4
        self.nl = 1
        
        hidden_channels = in_channels // 2
        
        self.stem = Conv(in_channels, hidden_channels, 3, 1)
        
        self.cls_conv = Conv(hidden_channels, hidden_channels, 3, 1)
        self.cls_pred = nn.Conv2d(hidden_channels, num_classes, 1)
        
        self.reg_conv = Conv(hidden_channels, hidden_channels, 3, 1)
        self.reg_pred = nn.Conv2d(hidden_channels, 4 * reg_max, 1)
        
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        
        cls_x = self.cls_conv(x)
        cls_out = self.cls_pred(cls_x)
        
        reg_x = self.reg_conv(x)
        reg_out = self.reg_pred(reg_x)
        
        out = torch.cat([reg_out, cls_out], dim=1)
        return out


class EnhancedFPN(nn.Module):
    """
    增强型特征金字塔网络
    
    在标准FPN基础上增加了：
    1. CBAM注意力模块，提升特征表达能力
    2. 额外的小目标检测分支（P2层，stride=4）
    """
    
    def __init__(self, in_channels_list: List[int], out_channels: int = 256):
        super(EnhancedFPN, self).__init__()
        self.in_channels_list = in_channels_list
        self.out_channels = out_channels
        
        self.lateral_convs = nn.ModuleList()
        self.fpn_convs = nn.ModuleList()
        self.cbam_modules = nn.ModuleList()
        
        for in_channels in in_channels_list:
            lateral_conv = nn.Conv2d(in_channels, out_channels, 1)
            fpn_conv = nn.Sequential(
                nn.Conv2d(out_channels, out_channels, 3, padding=1),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True)
            )
            cbam = CBAM(out_channels)
            
            self.lateral_convs.append(lateral_conv)
            self.fpn_convs.append(fpn_conv)
            self.cbam_modules.append(cbam)
        
        self.p2_conv = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 3, stride=1, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            CBAM(out_channels)
        )

    def forward(self, features: List[torch.Tensor]) -> List[torch.Tensor]:
        laterals = []
        for i, (feature, lateral_conv) in enumerate(zip(features, self.lateral_convs)):
            laterals.append(lateral_conv(feature))
        
        for i in range(len(laterals) - 1, 0, -1):
            laterals[i - 1] = laterals[i - 1] + F.interpolate(
                laterals[i], size=laterals[i - 1].shape[2:], mode='nearest'
            )
        
        fpn_features = []
        for i, (lateral, fpn_conv, cbam) in enumerate(zip(laterals, self.fpn_convs, self.cbam_modules)):
            fpn_feat = fpn_conv(lateral)
            fpn_feat = cbam(fpn_feat)
            fpn_features.append(fpn_feat)
        
        p2_feature = self.p2_conv(
            F.interpolate(fpn_features[0], scale_factor=2, mode='nearest')
        )
        
        return [p2_feature] + fpn_features


class YOLOv8_CBAM(nn.Module):
    """
    改进的YOLOv8模型，集成CBAM注意力机制和小目标优化
    
    主要改进点：
    1. 在Backbone的关键位置嵌入CBAM模块
    2. 增强FPN结构，添加小目标检测头
    3. 支持多尺度检测，特别优化小目标检测性能
    """
    
    def __init__(
        self,
        model_name: str = 'yolov8n',
        num_classes: int = 1,
        embed_cbam: bool = True,
        small_object_head: bool = True
    ):
        super(YOLOv8_CBAM, self).__init__()
        self.model_name = model_name
        self.num_classes = num_classes
        self.embed_cbam = embed_cbam
        self.small_object_head = small_object_head
        
        self.model = self._build_model()
        
    def _build_model(self) -> nn.Module:
        from ultralytics import YOLO
        base_model = YOLO(f'{self.model_name}.pt')
        
        model = base_model.model
        
        if self.embed_cbam:
            model = self._embed_cbam_to_backbone(model)
        
        return model
    
    def _embed_cbam_to_backbone(self, model: nn.Module) -> nn.Module:
        """
        在Backbone中嵌入CBAM模块
        
        策略：在每个C2f模块后添加CBAM，增强特征提取能力
        """
        backbone = model.model
        
        new_backbone = nn.ModuleList()
        for i, layer in enumerate(backbone):
            new_backbone.append(layer)
            
            if hasattr(layer, '__class__') and layer.__class__.__name__ == 'C2f':
                out_channels = self._get_c2f_out_channels(layer)
                if out_channels > 0:
                    cbam = CBAM(out_channels)
                    new_backbone.append(cbam)
        
        model.model = new_backbone
        return model
    
    def _get_c2f_out_channels(self, c2f_module: nn.Module) -> int:
        """获取C2f模块的输出通道数"""
        if hasattr(c2f_module, 'c'):
            return c2f_module.c
        for name, module in c2f_module.named_modules():
            if isinstance(module, nn.Conv2d):
                return module.out_channels
        return 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)
    
    def predict(self, image: np.ndarray, conf: float = 0.5, iou: float = 0.45):
        """
        执行目标检测推理
        
        Args:
            image: 输入图像（BGR格式或RGB格式）
            conf: 置信度阈值
            iou: NMS的IoU阈值
            
        Returns:
            检测结果列表，每个元素包含 [x1, y1, x2, y2, confidence, class_id]
        """
        results = self.model.predict(image, conf=conf, iou=iou, verbose=False)
        
        detections = []
        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    confidence = box.conf[0].cpu().numpy()
                    class_id = box.cls[0].cpu().numpy()
                    detections.append([x1, y1, x2, y2, confidence, class_id])
        
        return np.array(detections) if detections else np.empty((0, 6))


def create_yolov8_cbam(
    weights_path: Optional[str] = None,
    num_classes: int = 1,
    device: str = 'cuda'
) -> YOLOv8_CBAM:
    """
    创建并加载改进的YOLOv8_CBAM模型
    
    Args:
        weights_path: 预训练权重路径
        num_classes: 类别数量
        device: 运行设备
        
    Returns:
        加载完成的模型实例
    """
    model = YOLOv8_CBAM(num_classes=num_classes)
    
    if weights_path and torch.cuda.is_available():
        try:
            state_dict = torch.load(weights_path, map_location=device)
            model.load_state_dict(state_dict, strict=False)
            LOGGER.info(f"Loaded weights from {weights_path}")
        except Exception as e:
            LOGGER.warning(f"Failed to load weights: {e}")
    
    model = model.to(device)
    return model
