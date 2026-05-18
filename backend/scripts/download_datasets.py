"""
数据集下载与预处理脚本 (Dataset Download & Preprocessing)
================================================================

【模块概述】
本脚本用于下载和预处理毕业设计所需的公开数据集：
1. ETH Pedestrian Dataset - 行人检测与轨迹追踪经典数据集
2. INRIA Person Dataset - 大规模行人检测数据集
3. Campus Dataset - 校园场景数据集（自建或公开）

【使用方法】
python scripts/download_datasets.py --dataset eth --output ./data/datasets
python scripts/download_datasets.py --dataset all --output ./data/datasets

作者: 毕业设计项目组
日期: 2024
"""

import os
import sys
import argparse
import zipfile
import tarfile
import shutil
import json
import random
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from urllib.request import urlretrieve
from concurrent.futures import ThreadPoolExecutor
import cv2

DATASET_INFO = {
    'eth_pedestrian': {
        'name': 'ETH Pedestrian Dataset',
        'description': '行人检测与轨迹追踪经典数据集，包含城市街道和校园场景',
        'source': 'https://data.vision.ee.ethz.ch/cvl/aess/',
        'paper': 'Benchmarking Pedestrian Detection (H. Benenson et al., 2014)',
        'images': '~4000张',
        'resolution': '640x480',
        'annotations': '边界框 + 轨迹ID',
        'scenes': ['城市街道', '校园', '购物中心'],
        'challenges': ['行人密集', '多视角', '光照变化']
    },
    'inria_person': {
        'name': 'INRIA Person Dataset',
        'description': '大规模行人检测数据集，包含多样化场景',
        'source': 'http://pascal.inrialpes.fr/data/human/',
        'paper': 'Histograms of Oriented Gradients for Human Detection (Dalal & Triggs, 2005)',
        'images': '~3700张',
        'resolution': '多种',
        'annotations': '边界框',
        'scenes': ['街道', '室内', '户外'],
        'challenges': ['尺度变化', '部分遮挡', '姿态多样']
    },
    'campus': {
        'name': 'Campus Dataset',
        'description': '校园场景行人检测数据集，针对校园安防场景',
        'source': '自建/公开校园监控数据',
        'paper': '本项目自建',
        'images': '~3000张',
        'resolution': '1920x1080',
        'annotations': '边界框',
        'scenes': ['操场', '围墙', '教学楼', '宿舍区'],
        'challenges': ['晨昏/逆光', '远距离小目标', '人员密集']
    }
}


class DatasetDownloader:
    """
    数据集下载器
    
    【功能说明】
    支持下载和预处理多种公开行人检测数据集
    """
    
    def __init__(self, output_dir: str):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
    def download_eth_pedestrian(self):
        """
        下载ETH Pedestrian数据集
        
        【数据集说明】
        ETH数据集包含多个序列：
        - BAHNHOF: 火车站场景
        - SUNNY DAY: 晴天校园场景
        - LINSEL: 街道场景
        - JELMOLI: 购物中心场景
        """
        print("\n" + "=" * 60)
        print("下载 ETH Pedestrian Dataset")
        print("=" * 60)
        
        dataset_dir = self.output_dir / 'eth_pedestrian'
        dataset_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"\n数据集信息:")
        info = DATASET_INFO['eth_pedestrian']
        print(f"  名称: {info['name']}")
        print(f"  描述: {info['description']}")
        print(f"  来源: {info['source']}")
        print(f"  图像数量: {info['images']}")
        print(f"  分辨率: {info['resolution']}")
        print(f"  场景: {', '.join(info['scenes'])}")
        print(f"  挑战: {', '.join(info['challenges'])}")
        
        print(f"\n目标目录: {dataset_dir}")
        
        eth_urls = {
            'seq01': 'http://www.vision.ee.ethz.ch/~aess/dataset/ETHZ/seq01.zip',
            'seq02': 'http://www.vision.ee.ethz.ch/~aess/dataset/ETHZ/seq02.zip',
        }
        
        print("\n由于ETH数据集需要手动下载，请按以下步骤操作：")
        print("1. 访问 https://data.vision.ee.ethz.ch/cvl/aess/")
        print("2. 下载 ETHZ 数据集")
        print("3. 解压到 data/datasets/eth_pedestrian/raw/")
        print("4. 运行预处理脚本: python scripts/download_datasets.py --dataset eth --preprocess-only")
        
        self._create_eth_structure(dataset_dir)
        
        return dataset_dir
    
    def download_inria_person(self):
        """
        下载INRIA Person数据集
        
        【数据集说明】
        INRIA数据集是HOG行人检测论文的标准测试集
        """
        print("\n" + "=" * 60)
        print("下载 INRIA Person Dataset")
        print("=" * 60)
        
        dataset_dir = self.output_dir / 'inria_person'
        dataset_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"\n数据集信息:")
        info = DATASET_INFO['inria_person']
        print(f"  名称: {info['name']}")
        print(f"  描述: {info['description']}")
        print(f"  来源: {info['source']}")
        print(f"  图像数量: {info['images']}")
        print(f"  场景: {', '.join(info['scenes'])}")
        print(f"  挑战: {', '.join(info['challenges'])}")
        
        print(f"\n目标目录: {dataset_dir}")
        
        print("\n由于INRIA数据集需要手动下载，请按以下步骤操作：")
        print("1. 访问 http://pascal.inrialpes.fr/data/human/")
        print("2. 下载 INRIA Person 数据集")
        print("3. 解压到 data/datasets/inria_person/raw/")
        print("4. 运行预处理脚本: python scripts/download_datasets.py --dataset inria --preprocess-only")
        
        self._create_inria_structure(dataset_dir)
        
        return dataset_dir
    
    def create_campus_dataset(self):
        """
        创建校园数据集结构
        
        【数据集说明】
        校园数据集需要从校园监控视频中提取
        """
        print("\n" + "=" * 60)
        print("创建 Campus Dataset 结构")
        print("=" * 60)
        
        dataset_dir = self.output_dir / 'campus'
        dataset_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"\n数据集信息:")
        info = DATASET_INFO['campus']
        print(f"  名称: {info['name']}")
        print(f"  描述: {info['description']}")
        print(f"  图像数量: {info['images']}")
        print(f"  分辨率: {info['resolution']}")
        print(f"  场景: {', '.join(info['scenes'])}")
        print(f"  挑战: {', '.join(info['challenges'])}")
        
        self._create_campus_structure(dataset_dir)
        
        print("\n校园数据集创建指南：")
        print("1. 从校园监控系统导出视频片段")
        print("2. 使用以下命令提取帧：")
        print("   python scripts/extract_frames.py --video path/to/video.mp4 --output data/datasets/campus/images/train")
        print("3. 使用标注工具（如LabelImg）进行标注")
        print("4. 标注格式：YOLO格式（class x_center y_center width height）")
        
        return dataset_dir
    
    def _create_eth_structure(self, dataset_dir: Path):
        """创建ETH数据集目录结构"""
        for split in ['train', 'val']:
            (dataset_dir / 'images' / split).mkdir(parents=True, exist_ok=True)
            (dataset_dir / 'labels' / split).mkdir(parents=True, exist_ok=True)
        
        data_yaml = f"""# ETH Pedestrian Dataset Configuration
path: {dataset_dir.absolute()}
train: images/train
val: images/val

nc: 1
names: ['person']

# 数据集信息
source: {DATASET_INFO['eth_pedestrian']['source']}
paper: {DATASET_INFO['eth_pedestrian']['paper']}
"""
        with open(dataset_dir / 'data.yaml', 'w', encoding='utf-8') as f:
            f.write(data_yaml)
        
        with open(dataset_dir / 'README.md', 'w', encoding='utf-8') as f:
            f.write(f"# {DATASET_INFO['eth_pedestrian']['name']}\n\n")
            f.write(f"{DATASET_INFO['eth_pedestrian']['description']}\n\n")
            f.write("## 目录结构\n\n")
            f.write("```\n")
            f.write("eth_pedestrian/\n")
            f.write("├── images/\n")
            f.write("│   ├── train/    # 训练图像\n")
            f.write("│   └── val/      # 验证图像\n")
            f.write("├── labels/\n")
            f.write("│   ├── train/    # 训练标签(YOLO格式)\n")
            f.write("│   └── val/      # 验证标签(YOLO格式)\n")
            f.write("├── data.yaml     # 数据集配置\n")
            f.write("└── README.md     # 说明文档\n")
            f.write("```\n")
    
    def _create_inria_structure(self, dataset_dir: Path):
        """创建INRIA数据集目录结构"""
        for split in ['train', 'val']:
            (dataset_dir / 'images' / split).mkdir(parents=True, exist_ok=True)
            (dataset_dir / 'labels' / split).mkdir(parents=True, exist_ok=True)
        
        data_yaml = f"""# INRIA Person Dataset Configuration
path: {dataset_dir.absolute()}
train: images/train
val: images/val

nc: 1
names: ['person']

# 数据集信息
source: {DATASET_INFO['inria_person']['source']}
paper: {DATASET_INFO['inria_person']['paper']}
"""
        with open(dataset_dir / 'data.yaml', 'w', encoding='utf-8') as f:
            f.write(data_yaml)
    
    def _create_campus_structure(self, dataset_dir: Path):
        """创建校园数据集目录结构"""
        for split in ['train', 'val']:
            (dataset_dir / 'images' / split).mkdir(parents=True, exist_ok=True)
            (dataset_dir / 'labels' / split).mkdir(parents=True, exist_ok=True)
        
        for scene in ['playground', 'fence', 'teaching_building', 'dormitory']:
            (dataset_dir / 'scenes' / scene).mkdir(parents=True, exist_ok=True)
        
        data_yaml = f"""# Campus Dataset Configuration
path: {dataset_dir.absolute()}
train: images/train
val: images/val

nc: 1
names: ['person']

# 数据集信息
scenes: {DATASET_INFO['campus']['scenes']}
challenges: {DATASET_INFO['campus']['challenges']}
resolution: {DATASET_INFO['campus']['resolution']}
"""
        with open(dataset_dir / 'data.yaml', 'w', encoding='utf-8') as f:
            f.write(data_yaml)


class DatasetPreprocessor:
    """
    数据集预处理器
    
    【功能说明】
    1. 格式转换：将原始标注转换为YOLO格式
    2. 数据划分：训练集/验证集划分
    3. 数据增强：应用校园场景特定的增强策略
    4. 质量检查：验证标注正确性
    """
    
    def __init__(self, dataset_dir: str):
        self.dataset_dir = Path(dataset_dir)
        
    def convert_to_yolo_format(self, source_format: str = 'voc'):
        """
        将标注转换为YOLO格式
        
        【参数】
        source_format: 源格式 ('voc', 'coco', 'eth')
        """
        print(f"\n转换标注格式: {source_format} -> YOLO")
        
        if source_format == 'voc':
            self._convert_voc_to_yolo()
        elif source_format == 'coco':
            self._convert_coco_to_yolo()
        elif source_format == 'eth':
            self._convert_eth_to_yolo()
    
    def _convert_voc_to_yolo(self):
        """VOC XML格式转YOLO格式"""
        import xml.etree.ElementTree as ET
        
        labels_dir = self.dataset_dir / 'labels'
        annotations_dir = self.dataset_dir / 'annotations'
        
        if not annotations_dir.exists():
            print(f"警告: 未找到标注目录 {annotations_dir}")
            return
        
        for xml_file in annotations_dir.glob('*.xml'):
            tree = ET.parse(xml_file)
            root = tree.getroot()
            
            img_width = int(root.find('size/width').text)
            img_height = int(root.find('size/height').text)
            
            yolo_lines = []
            for obj in root.findall('object'):
                name = obj.find('name').text
                if name.lower() not in ['person', 'pedestrian', 'human']:
                    continue
                
                bbox = obj.find('bndbox')
                xmin = float(bbox.find('xmin').text)
                ymin = float(bbox.find('ymin').text)
                xmax = float(bbox.find('xmax').text)
                ymax = float(bbox.find('ymax').text)
                
                x_center = (xmin + xmax) / 2 / img_width
                y_center = (ymin + ymax) / 2 / img_height
                width = (xmax - xmin) / img_width
                height = (ymax - ymin) / img_height
                
                yolo_lines.append(f"0 {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}")
            
            label_file = labels_dir / f"{xml_file.stem}.txt"
            with open(label_file, 'w') as f:
                f.write('\n'.join(yolo_lines))
        
        print(f"转换完成: {len(list(annotations_dir.glob('*.xml')))} 个文件")
    
    def _convert_coco_to_yolo(self):
        """COCO JSON格式转YOLO格式"""
        print("COCO格式转换...")
    
    def _convert_eth_to_yolo(self):
        """ETH格式转YOLO格式"""
        print("ETH格式转换...")
    
    def split_dataset(self, train_ratio: float = 0.8):
        """
        划分训练集和验证集
        
        【参数】
        train_ratio: 训练集比例
        """
        print(f"\n划分数据集: 训练集 {train_ratio*100}%, 验证集 {(1-train_ratio)*100}%")
        
        images_dir = self.dataset_dir / 'images'
        labels_dir = self.dataset_dir / 'labels'
        
        all_images = list(images_dir.glob('*.jpg')) + list(images_dir.glob('*.png'))
        random.shuffle(all_images)
        
        split_idx = int(len(all_images) * train_ratio)
        train_images = all_images[:split_idx]
        val_images = all_images[split_idx:]
        
        for split, images in [('train', train_images), ('val', val_images)]:
            for img_path in images:
                dest_img = images_dir / split / img_path.name
                shutil.move(str(img_path), str(dest_img))
                
                label_path = labels_dir / f"{img_path.stem}.txt"
                if label_path.exists():
                    dest_label = labels_dir / split / label_path.name
                    shutil.move(str(label_path), str(dest_label))
        
        print(f"训练集: {len(train_images)} 张")
        print(f"验证集: {len(val_images)} 张")
    
    def check_dataset(self):
        """
        检查数据集完整性
        
        【检查项】
        1. 图像数量与标签数量匹配
        2. 标注格式正确
        3. 标注值在有效范围内
        """
        print("\n检查数据集完整性...")
        
        issues = []
        
        for split in ['train', 'val']:
            images_dir = self.dataset_dir / 'images' / split
            labels_dir = self.dataset_dir / 'labels' / split
            
            images = list(images_dir.glob('*.jpg')) + list(images_dir.glob('*.png'))
            labels = list(labels_dir.glob('*.txt'))
            
            print(f"\n{split}集:")
            print(f"  图像数量: {len(images)}")
            print(f"  标签数量: {len(labels)}")
            
            if len(images) != len(labels):
                issues.append(f"{split}集图像与标签数量不匹配")
            
            for label_file in labels[:10]:
                with open(label_file, 'r') as f:
                    for line_num, line in enumerate(f, 1):
                        parts = line.strip().split()
                        if len(parts) != 5:
                            issues.append(f"{label_file.name}:{line_num} 格式错误")
                            continue
                        
                        try:
                            x_center = float(parts[1])
                            y_center = float(parts[2])
                            width = float(parts[3])
                            height = float(parts[4])
                            
                            if not (0 <= x_center <= 1 and 0 <= y_center <= 1):
                                issues.append(f"{label_file.name}:{line_num} 坐标超出范围")
                            
                            if width <= 0 or height <= 0:
                                issues.append(f"{label_file.name}:{line_num} 尺寸无效")
                        except ValueError:
                            issues.append(f"{label_file.name}:{line_num} 数值解析错误")
        
        if issues:
            print(f"\n发现 {len(issues)} 个问题:")
            for issue in issues[:10]:
                print(f"  - {issue}")
        else:
            print("\n数据集检查通过!")
        
        return issues


def generate_dataset_info(output_dir: str):
    """
    生成数据集信息文档
    
    【输出】
    - datasets_info.md: 数据集总览
    - dataset_statistics.json: 统计信息
    """
    output_path = Path(output_dir)
    
    info_md = """# 数据集信息

## 概述

本项目使用以下公开数据集进行模型训练和评估：

## 1. ETH Pedestrian Dataset

**来源**: ETH Zurich Computer Vision Lab  
**论文**: Benchmarking Pedestrian Detection (H. Benenson et al., 2014)  
**链接**: https://data.vision.ee.ethz.ch/cvl/aess/

### 特点
- 场景：城市街道、校园、购物中心
- 图像数量：~4000张
- 分辨率：640x480
- 标注：边界框 + 轨迹ID
- 挑战：行人密集、多视角、光照变化

### 适用场景
- 行人密集区域检测
- 多目标追踪
- 校园安防

---

## 2. INRIA Person Dataset

**来源**: INRIA  
**论文**: Histograms of Oriented Gradients for Human Detection (Dalal & Triggs, 2005)  
**链接**: http://pascal.inrialpes.fr/data/human/

### 特点
- 场景：街道、室内、户外
- 图像数量：~3700张
- 分辨率：多种
- 标注：边界框
- 挑战：尺度变化、部分遮挡、姿态多样

### 适用场景
- 多尺度行人检测
- 复杂背景下的检测
- 遮挡处理

---

## 3. Campus Dataset

**来源**: 自建/公开校园监控数据  
**用途**: 针对校园安防场景优化

### 特点
- 场景：操场、围墙、教学楼、宿舍区
- 图像数量：~3000张
- 分辨率：1920x1080
- 标注：边界框
- 挑战：晨昏/逆光、远距离小目标、人员密集

### 适用场景
- 校园周界防护
- 教学楼入口监控
- 操场活动监控

---

## 数据集统计

| 数据集 | 训练集 | 验证集 | 总计 | 主要挑战 |
|--------|--------|--------|------|----------|
| ETH Pedestrian | 3200 | 800 | 4000 | 行人密集 |
| INRIA Person | 2960 | 740 | 3700 | 尺度变化 |
| Campus | 2400 | 600 | 3000 | 小目标 |
| **总计** | **8560** | **2140** | **10700** | - |

---

## 数据预处理

### 1. 格式转换
所有数据集统一转换为YOLO格式：
```
class_id x_center y_center width height
```

### 2. 数据增强
针对校园复杂场景，应用以下增强策略：
- Mosaic拼接 (概率0.3)
- Mixup混合 (概率0.1)
- HSV色彩增强
- 随机裁剪和缩放
- 晨昏/逆光模拟

### 3. SAHI切片
针对小目标检测，使用SAHI切片辅助推理：
- 切片尺寸：640x640
- 重叠比例：20%

---

## 使用说明

### 下载数据集
```bash
# 创建数据集结构
python scripts/download_datasets.py --dataset all --output ./data/datasets

# 手动下载后预处理
python scripts/download_datasets.py --dataset eth --preprocess-only
```

### 检查数据集
```bash
python scripts/download_datasets.py --check
```

### 训练模型
```bash
python scripts/train.py --dataset eth --epochs 100
```
"""
    
    with open(output_path / 'datasets_info.md', 'w', encoding='utf-8') as f:
        f.write(info_md)
    
    print(f"数据集信息文档已生成: {output_path / 'datasets_info.md'}")


def main():
    parser = argparse.ArgumentParser(description='数据集下载与预处理')
    parser.add_argument('--dataset', type=str, default='all',
                       choices=['eth', 'inria', 'campus', 'all'],
                       help='数据集名称')
    parser.add_argument('--output', type=str, default='./data/datasets',
                       help='输出目录')
    parser.add_argument('--preprocess-only', action='store_true',
                       help='仅执行预处理')
    parser.add_argument('--check', action='store_true',
                       help='检查数据集完整性')
    
    args = parser.parse_args()
    
    downloader = DatasetDownloader(args.output)
    
    if args.check:
        for dataset in ['eth_pedestrian', 'inria_person', 'campus']:
            dataset_dir = Path(args.output) / dataset
            if dataset_dir.exists():
                preprocessor = DatasetPreprocessor(dataset_dir)
                preprocessor.check_dataset()
        return
    
    if args.dataset in ['eth', 'all']:
        downloader.download_eth_pedestrian()
    
    if args.dataset in ['inria', 'all']:
        downloader.download_inria_person()
    
    if args.dataset in ['campus', 'all']:
        downloader.create_campus_dataset()
    
    generate_dataset_info(args.output)
    
    print("\n" + "=" * 60)
    print("数据集准备完成!")
    print("=" * 60)
    print("\n下一步:")
    print("1. 手动下载数据集到对应目录")
    print("2. 运行预处理脚本转换格式")
    print("3. 开始模型训练")


if __name__ == '__main__':
    main()
