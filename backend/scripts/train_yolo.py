"""
YOLO预训练模型训练脚本
使用COCO预训练权重进行迁移学习
"""

import os
import sys
import argparse
from pathlib import Path

def train_with_pretrained(epochs=100, batch_size=16, data_path='data/datasets/campus'):
    """使用预训练模型进行训练"""
    print("=" * 60)
    print("使用YOLOv8预训练模型进行迁移学习")
    print("=" * 60)
    
    try:
        from ultralytics import YOLO
        
        model = YOLO('yolov8n.pt')
        
        print(f"\n开始训练...")
        print(f"配置: epochs={epochs}, batch={batch_size}, imgsz=640")
        print(f"数据集: {data_path}")
        
        results = model.train(
            data=data_path,
            epochs=epochs,
            batch=batch_size,
            imgsz=640,
            device='cpu',
            project='runs/train',
            name='yolov8n_campus',
            exist_ok=True,
            pretrained=True,
            optimizer='SGD',
            lr0=0.01,
            lrf=0.01,
            momentum=0.937,
            weight_decay=0.0005,
            warmup_epochs=3.0,
            warmup_momentum=0.8,
            warmup_bias_lr=0.1,
            box=7.5,
            cls=0.5,
            dfl=1.5,
            hsv_h=0.015,
            hsv_s=0.7,
            hsv_v=0.4,
            degrees=0.0,
            translate=0.1,
            scale=0.5,
            flipud=0.0,
            fliplr=0.5,
            mosaic=0.3,
            mixup=0.1,
            copy_paste=0.0,
            save=True,
            save_period=10,
            cache=False,
            workers=4,
            verbose=True,
            seed=0,
            deterministic=True,
            single_cls=False,
            rect=False,
            cos_lr=True,
            close_mosaic=10,
            resume=False,
            amp=True,
            fraction=1.0,
            profile=False,
            freeze=None,
        )
        
        print("\n训练完成!")
        print(f"结果保存在: runs/train/yolov8n_campus")
        
        return results
        
    except Exception as e:
        print(f"训练出错: {e}")
        import traceback
        traceback.print_exc()
        return None


def evaluate_model(weights_path='runs/train/yolov8n_campus/weights/best.pt', data_path='data/datasets/campus'):
    """评估训练好的模型"""
    print("=" * 60)
    print("评估模型")
    print("=" * 60)
    
    try:
        from ultralytics import YOLO
        
        model = YOLO(weights_path)
        
        results = model.val(
            data=data_path,
            batch=16,
            imgsz=640,
            device='cpu',
            split='val',
            save_json=True,
            save_hybrid=False,
            conf=0.001,
            iou=0.6,
            max_det=300,
            half=False,
            dnn=False,
            plots=True,
        )
        
        print("\n评估结果:")
        print(f"  mAP@0.5: {results.box.map50:.4f}")
        print(f"  mAP@0.5:0.95: {results.box.map:.4f}")
        print(f"  Precision: {results.box.mp:.4f}")
        print(f"  Recall: {results.box.mr:.4f}")
        
        return results
        
    except Exception as e:
        print(f"评估出错: {e}")
        return None


def export_model(weights_path='runs/train/yolov8n_campus/weights/best.pt'):
    """导出模型"""
    print("=" * 60)
    print("导出模型")
    print("=" * 60)
    
    try:
        from ultralytics import YOLO
        
        model = YOLO(weights_path)
        
        model.export(
            format='onnx',
            imgsz=640,
            keras=False,
            optimize=False,
            half=False,
            int8=False,
            dynamic=False,
            simplify=True,
            opset=12,
        )
        
        print("\n模型导出完成!")
        
    except Exception as e:
        print(f"导出出错: {e}")


def main():
    parser = argparse.ArgumentParser(description='YOLO训练脚本')
    parser.add_argument('--mode', type=str, default='train',
                       choices=['train', 'eval', 'export'],
                       help='运行模式')
    parser.add_argument('--data', type=str, default='data/datasets/campus/data.yaml',
                       help='数据集配置文件路径')
    parser.add_argument('--epochs', type=int, default=100,
                       help='训练轮数')
    parser.add_argument('--batch', type=int, default=16,
                       help='批次大小')
    parser.add_argument('--weights', type=str, default='runs/train/yolov8n_campus/weights/best.pt',
                       help='模型权重路径')
    
    args = parser.parse_args()
    
    if args.mode == 'train':
        train_with_pretrained(epochs=args.epochs, batch_size=args.batch, data_path=args.data)
    elif args.mode == 'eval':
        evaluate_model(args.weights, args.data)
    elif args.mode == 'export':
        export_model(args.weights)


if __name__ == '__main__':
    main()
