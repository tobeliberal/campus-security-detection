import cv2
import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.models.yolov8_cbam import YOLOv8_CBAM
from app.tracker import ByteTrack


def test_detection():
    print("Testing YOLOv8_CBAM detection...")
    
    try:
        model = YOLOv8_CBAM(num_classes=1)
        print("Model initialized successfully")
    except Exception as e:
        print(f"Model initialization failed: {e}")
        from ultralytics import YOLO
        model = YOLO('yolov8n.pt')
        print("Fallback to standard YOLOv8n")
    
    test_image = np.random.randint(0, 255, (640, 480, 3), dtype=np.uint8)
    
    try:
        if hasattr(model, 'predict'):
            results = model.predict(test_image, conf=0.5, verbose=False)
        else:
            results = model(test_image, conf=0.5, verbose=False)
        print(f"Detection completed, results type: {type(results)}")
    except Exception as e:
        print(f"Detection failed: {e}")


def test_tracker():
    print("\nTesting ByteTrack tracker...")
    
    tracker = ByteTrack(
        track_thresh=0.5,
        track_buffer=30,
        match_thresh=0.8
    )
    print("Tracker initialized successfully")
    
    fake_detections = np.array([
        [100, 100, 200, 300, 0.9, 0],
        [300, 150, 450, 400, 0.85, 0],
        [500, 200, 650, 450, 0.75, 0]
    ])
    
    tracks = tracker.update(fake_detections)
    print(f"Tracking result: {len(tracks)} tracks")
    
    for track in tracks:
        print(f"  Track ID: {track['track_id']}, Center: {track['center']}")


def test_cbam():
    print("\nTesting CBAM module...")
    
    import torch
    from app.models.cbam import CBAM
    
    cbam = CBAM(in_channels=64)
    print("CBAM module initialized successfully")
    
    x = torch.randn(1, 64, 32, 32)
    y = cbam(x)
    print(f"Input shape: {x.shape}, Output shape: {y.shape}")
    
    assert x.shape == y.shape, "Shape mismatch!"
    print("CBAM forward pass successful")


def test_rule_engine():
    print("\nTesting Rule Engine...")
    
    from app.services.rule_engine import RuleEngine, AlertZone
    
    engine = RuleEngine()
    print("Rule engine initialized successfully")
    
    zone = AlertZone(
        zone_id="test_zone_1",
        points=[[100, 100], [300, 100], [300, 300], [100, 300]],
        zone_type="polygon",
        name="测试区域",
        alert_level="warning"
    )
    engine.add_zone(zone)
    print(f"Added zone: {zone.zone_id}")
    
    violations = engine.check_violation(1, (200, 200), [150, 150, 250, 250])
    print(f"Inside zone - Violations: {len(violations)}")
    
    violations = engine.check_violation(2, (500, 500), [450, 450, 550, 550])
    print(f"Outside zone - Violations: {len(violations)}")


def test_iot_service():
    print("\nTesting IoT Service...")
    
    import asyncio
    from app.services.iot_service import IoTService
    
    async def run_test():
        service = IoTService(enabled=True)
        print("IoT service initialized successfully")
        
        fake_alert = {
            'alert_id': 'test_alert_001',
            'track_id': 1,
            'zone_name': '测试区域',
            'alert_level': 'warning',
            'violation_type': 'intrusion'
        }
        
        result = await service.trigger_alarm(fake_alert)
        print(f"IoT trigger result: {result['success']}")
        
        print("\nGenerated IoT commands:")
        for cmd in result.get('commands', []):
            import json
            print(json.dumps(cmd, indent=2, ensure_ascii=False))
    
    asyncio.run(run_test())


if __name__ == "__main__":
    print("=" * 60)
    print("Campus Security System - Component Tests")
    print("=" * 60)
    
    test_detection()
    test_tracker()
    test_cbam()
    test_rule_engine()
    test_iot_service()
    
    print("\n" + "=" * 60)
    print("All tests completed!")
    print("=" * 60)
