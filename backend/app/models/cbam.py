"""
CBAM (Convolutional Block Attention Module) 注意力机制实现
================================================================

【论文背景】
CBAM出自论文《CBAM: Convolutional Block Attention Module》(ECCV 2018)
作者: Sanghyun Woo, Jongchan Park, Joon-Young Lee, In So Kweon

【核心思想】
CBAM是一种轻量级的注意力模块，通过依次应用通道注意力和空间注意力，
自适应地细化特征图，使网络更加关注重要特征，抑制无关信息。

【模块结构】
输入特征图 → 通道注意力模块(CAM) → 空间注意力模块(SAM) → 输出特征图

【在校园安防中的应用价值】
1. 晨昏/逆光场景：通过注意力机制增强对关键区域的关注，降低光照影响
2. 复杂背景：抑制背景噪声，突出前景目标特征
3. 小目标检测：增强对小目标特征的响应能力

【数学原理】
通道注意力: Mc(F) = σ(MLP(AvgPool(F)) + MLP(MaxPool(F)))
空间注意力: Ms(F) = σ(f^7x7([AvgPool(F); MaxPool(F)]))

其中:
- F: 输入特征图，形状为 C×H×W
- σ: Sigmoid激活函数
- MLP: 多层感知机，包含一个隐藏层
- f^7x7: 7×7卷积核

作者: 毕业设计项目组
日期: 2024
"""

import torch
import torch.nn as nn


class ChannelAttention(nn.Module):
    """
    通道注意力模块 (Channel Attention Module, CAM)
    
    【功能说明】
    通道注意力用于学习不同通道（特征图）的重要性权重。
    在目标检测中，不同通道对应不同的语义特征（如边缘、纹理、形状等），
    CAM可以自适应地增强有用通道，抑制无用通道。
    
    【计算流程】
    1. 全局平均池化: 获取每个通道的全局统计信息
    2. 全局最大池化: 获取每个通道的显著特征
    3. 共享MLP: 对两种池化结果进行非线性变换
    4. 元素级求和: 融合两种注意力信息
    5. Sigmoid激活: 生成0-1之间的注意力权重
    
    【参数说明】
    in_channels: 输入特征图的通道数
    reduction_ratio: 降维比例，用于减少MLP参数量，默认16
    """
    
    def __init__(self, in_channels: int, reduction_ratio: int = 16):
        super(ChannelAttention, self).__init__()
        
        # 自适应平均池化：将任意尺寸的特征图池化为1×1
        # 输出形状: (batch, channels, 1, 1)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        
        # 自适应最大池化：保留每个通道的最显著特征
        # 与平均池化互补，捕获不同的特征信息
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        
        # 共享多层感知机(MLP)
        # 结构: Linear(in_channels, hidden) -> ReLU -> Linear(hidden, in_channels)
        # hidden = in_channels // reduction_ratio，实现降维减少参数
        reduced_channels = max(in_channels // reduction_ratio, 8)
        self.fc = nn.Sequential(
            nn.Conv2d(in_channels, reduced_channels, 1, bias=False),  # 降维
            nn.ReLU(inplace=True),                                      # 激活
            nn.Conv2d(reduced_channels, in_channels, 1, bias=False)   # 升维
        )
        
        # Sigmoid激活函数，将输出映射到[0,1]区间
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        【输入】
        x: 输入特征图，形状为 (batch_size, channels, height, width)
        
        【输出】
        通道注意力加权后的特征图，形状与输入相同
        
        【计算步骤】
        1. 对输入特征图分别进行平均池化和最大池化
        2. 将两种池化结果分别通过共享MLP
        3. 将两个输出相加，通过Sigmoid得到通道注意力权重
        4. 将权重与原始特征图相乘，得到加权特征图
        """
        # 平均池化分支
        avg_out = self.fc(self.avg_pool(x))  # 形状: (B, C, 1, 1)
        
        # 最大池化分支
        max_out = self.fc(self.max_pool(x))  # 形状: (B, C, 1, 1)
        
        # 融合两个分支，生成通道注意力权重
        # 两种池化方式互补，提高注意力估计的鲁棒性
        channel_attention = self.sigmoid(avg_out + max_out)
        
        # 将注意力权重应用到原始特征图
        # 广播机制: (B, C, 1, 1) * (B, C, H, W) -> (B, C, H, W)
        return x * channel_attention


class SpatialAttention(nn.Module):
    """
    空间注意力模块 (Spatial Attention Module, SAM)
    
    【功能说明】
    空间注意力用于学习特征图中不同空间位置的重要性权重。
    在目标检测中，SAM可以帮助网络聚焦于目标所在的区域，
    抑制背景区域的干扰。
    
    【计算流程】
    1. 沿通道维度计算平均值和最大值
    2. 将两个结果在通道维度拼接
    3. 通过7×7卷积生成空间注意力图
    4. Sigmoid激活得到空间权重
    
    【参数说明】
    kernel_size: 卷积核大小，默认7×7
                 较大的卷积核可以捕获更大范围的空间关系
    """
    
    def __init__(self, kernel_size: int = 7):
        super(SpatialAttention, self).__init__()
        
        # 填充大小，保持特征图尺寸不变
        padding = kernel_size // 2
        
        # 7×7卷积层
        # 输入通道: 2 (平均池化和最大池化的拼接)
        # 输出通道: 1 (空间注意力图)
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        
        # Sigmoid激活函数
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        【输入】
        x: 输入特征图，形状为 (batch_size, channels, height, width)
        
        【输出】
        空间注意力加权后的特征图，形状与输入相同
        
        【计算步骤】
        1. 沿通道维度计算平均值和最大值
        2. 将两个结果拼接成2通道特征图
        3. 通过卷积生成单通道空间注意力图
        4. Sigmoid激活后与原始特征图相乘
        """
        # 沿通道维度计算平均值
        # 形状变化: (B, C, H, W) -> (B, 1, H, W)
        avg_out = torch.mean(x, dim=1, keepdim=True)
        
        # 沿通道维度计算最大值
        # 形状变化: (B, C, H, W) -> (B, 1, H, W)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        
        # 拼接两个结果
        # 形状: (B, 2, H, W)
        spatial_input = torch.cat([avg_out, max_out], dim=1)
        
        # 卷积生成空间注意力图
        # 形状: (B, 1, H, W)
        spatial_attention = self.sigmoid(self.conv(spatial_input))
        
        # 将注意力权重应用到原始特征图
        # 广播机制: (B, 1, H, W) * (B, C, H, W) -> (B, C, H, W)
        return x * spatial_attention


class CBAM(nn.Module):
    """
    CBAM: 卷积块注意力模块
    
    【模块概述】
    CBAM依次应用通道注意力(CAM)和空间注意力(SAM)，
    从"什么(what)"和"哪里(where)"两个维度增强特征表示。
    
    【在YOLOv8中的应用】
    将CBAM嵌入到YOLOv8的Backbone或Neck部分，可以：
    1. 增强对校园安防场景中目标的特征提取能力
    2. 提高晨昏、逆光等复杂光照条件下的检测精度
    3. 改善远距离小目标的检测效果
    
    【网络结构图】
    ┌─────────────────────────────────────────────────────┐
    │                    输入特征图 F                      │
    │                  (C × H × W)                        │
    └─────────────────────┬───────────────────────────────┘
                          │
                          ▼
    ┌─────────────────────────────────────────────────────┐
    │              通道注意力模块 (CAM)                    │
    │  ┌──────────┐    ┌──────────┐                      │
    │  │ AvgPool  │    │ MaxPool  │                      │
    │  └────┬─────┘    └────┬─────┘                      │
    │       │               │                            │
    │       └───────┬───────┘                            │
    │               ▼                                    │
    │        ┌──────────┐                                │
    │        │ SharedMLP│                                │
    │        └────┬─────┘                                │
    │             ▼                                      │
    │        ┌──────────┐                                │
    │        │ Sigmoid  │ → Mc                          │
    │        └──────────┘                                │
    └─────────────────────┬───────────────────────────────┘
                          │
                          ▼
                    F' = F ⊗ Mc (通道加权)
                          │
                          ▼
    ┌─────────────────────────────────────────────────────┐
    │              空间注意力模块 (SAM)                    │
    │  ┌──────────┐    ┌──────────┐                      │
    │  │AvgPool(C)│    │MaxPool(C)│                      │
    │  └────┬─────┘    └────┬─────┘                      │
    │       │    Concat    │                            │
    │       └───────┬───────┘                            │
    │               ▼                                    │
    │        ┌──────────┐                                │
    │        │ Conv 7×7 │                                │
    │        └────┬─────┘                                │
    │             ▼                                      │
    │        ┌──────────┐                                │
    │        │ Sigmoid  │ → Ms                          │
    │        └──────────┘                                │
    └─────────────────────┬───────────────────────────────┘
                          │
                          ▼
                    F'' = F' ⊗ Ms (空间加权)
                          │
                          ▼
    ┌─────────────────────────────────────────────────────┐
    │                   输出特征图                        │
    └─────────────────────────────────────────────────────┘
    
    【参数说明】
    in_channels: 输入特征图的通道数
    reduction_ratio: 通道注意力中的降维比例，控制MLP隐藏层大小
    kernel_size: 空间注意力中的卷积核大小
    
    【使用示例】
    >>> cbam = CBAM(in_channels=256)
    >>> x = torch.randn(1, 256, 64, 64)
    >>> y = cbam(x)
    >>> print(y.shape)  # torch.Size([1, 256, 64, 64])
    """
    
    def __init__(self, in_channels: int, reduction_ratio: int = 16, kernel_size: int = 7):
        super(CBAM, self).__init__()
        
        # 初始化通道注意力模块
        self.channel_attention = ChannelAttention(in_channels, reduction_ratio)
        
        # 初始化空间注意力模块
        self.spatial_attention = SpatialAttention(kernel_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播：依次应用通道注意力和空间注意力
        
        【输入】
        x: 输入特征图
        
        【输出】
        经过CBAM增强的特征图
        
        【计算流程】
        1. 通道注意力: 学习"什么特征重要"
        2. 空间注意力: 学习"哪个位置重要"
        """
        # 第一步：通道注意力
        # 增强重要的特征通道，抑制不重要的通道
        x = self.channel_attention(x)
        
        # 第二步：空间注意力
        # 增强重要的空间位置，抑制背景区域
        x = self.spatial_attention(x)
        
        return x


class CBAMBlock(nn.Module):
    """
    带残差连接的CBAM模块
    
    【功能说明】
    在CBAM基础上添加残差连接，可以：
    1. 缓解梯度消失问题，便于深层网络训练
    2. 保留原始特征信息，避免注意力机制过度抑制有用特征
    3. 提高模型的稳定性和收敛速度
    
    【数学表达式】
    output = input + CBAM(input)
    
    【使用场景】
    适用于需要保持特征图尺寸不变的场景，
    如嵌入到ResNet等残差网络结构中。
    """
    
    def __init__(self, in_channels: int, reduction_ratio: int = 16, kernel_size: int = 7):
        super(CBAMBlock, self).__init__()
        self.cbam = CBAM(in_channels, reduction_ratio, kernel_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播：残差连接 + CBAM
        
        【计算公式】
        y = x + CBAM(x)
        """
        return x + self.cbam(x)
