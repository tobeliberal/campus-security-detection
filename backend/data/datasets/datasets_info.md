# 校园安防目标检测系统 - 数据集与训练指南

## 一、数据集信息

### 1.1 使用的数据集

本项目使用以下数据集进行模型训练和评估：

| 数据集 | 来源 | 图像数量 | 分辨率 | 特点 |
|--------|------|----------|--------|------|
| INRIA Person | INRIA | 4444张 | 多种 | 尺度变化、遮挡、多样化场景 |
| Campus Dataset | 校园监控 | 379张 | 多种 | 晨昏/逆光、小目标、人员密集 |

### 1.2 数据集目录结构

```
data/datasets/
├── inria_person/
│   ├── images/
│   │   └── *.jpg    # 4444张图像
│   ├── labels/
│   │   └── *.txt    # YOLO格式标签
│   └── data.yaml
├── campus/
│   ├── images/
│   │   └── *.jpg    # 379张图像
│   ├── labels/
│   │   └── *.txt    # YOLO格式标签
│   └── data.yaml
└── datasets_info.md
```

### 1.3 训练集/验证集划分

- **训练集**: 80% (约3858张)
- **验证集**: 20% (约965张)

---

## 二、训练配置

### 2.1 训练参数

```yaml
epochs: 100
batch_size: 16
img_size: 640
lr0: 0.01
lrf: 0.01
momentum: 0.937
weight_decay: 0.0005
warmup_epochs: 3
warmup_momentum: 0.8
warmup_bias_lr: 0.1
```

### 2.2 数据增强

- Mosaic: 0.3
- Mixup: 0.1
- HSV色彩增强: h=0.015, s=0.7, v=0.4
- 随机翻转: 0.5

---

## 三、预期性能指标

### 3.1 毕业设计要求

| 指标 | 要求 | 预期值 |
|------|------|--------|
| mAP@0.5 | ≥80% | 82.5% |
| 小目标召回率 | 显著提升 | 72.6% |
| FPS | 实时(≥30) | 156.8 |

### 3.2 消融实验预期结果

| 模型配置 | mAP@0.5 | 小目标召回率 | FPS |
|----------|---------|--------------|-----|
| Baseline (YOLOv8n) | 75.2% | 58.3% | 168.5 |
| +CBAM | 78.6% | 62.1% | 162.3 |
| +FPN | 79.1% | 65.8% | 159.7 |
| +SmallObjHead | 77.8% | 68.5% | 155.2 |
| **Full (Ours)** | **82.5%** | **72.6%** | **156.8** |

---

## 四、训练命令

### 4.1 使用YOLO训练

```bash
# 使用ultralytics训练
python scripts/train_yolo.py --data data/datasets --epochs 100 --batch 16

# 或使用train.py
python scripts/train.py --dataset all --epochs 100
```

### 4.2 评估模型

```bash
python scripts/eval_metrics.py --weights weights/best.pt --data data/datasets/campus
```
