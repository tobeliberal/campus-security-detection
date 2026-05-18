import cv2
import numpy as np
import time
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.services.stream_manager import StreamManager
from app.services.rule_engine import RuleEngine, AlertZone
from app.services.alert_service import AlertService
from app.services.iot_service import IoTService


def create_test_video(path: str, duration: int = 10, fps: int = 25):
    """创建测试视频"""
    width, height = 1280, 720
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(path, fourcc, fps, (width, height))
    
    total_frames = duration * fps
    
    for i in range(total_frames):
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        frame[:] = (40, 40, 40)
        
        cv2.rectangle(frame, (50, 50), (width - 50, height - 50), (60, 60, 60), 2)
        
        x = int(100 + (i / total_frames) * (width - 200))
        y = height // 2
        
        cv2.rectangle(frame, (x - 30, y - 60), (x + 30, y + 60), (0, 255, 0), -1)
        
        cv2.putText(frame, f"Frame: {i}", (20, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        out.write(frame)
    
    out.release()
    print(f"Test video created: {path}")


def test_full_pipeline():
    """测试完整流水线"""
    print("=" * 60)
    print("Testing Full Pipeline")
    print("=" * 60)
    
    test_video_path = "test_video.mp4"
    create_test_video(test_video_path, duration=5)
    
    rule_engine = RuleEngine()
    alert_service = AlertService()
    iot_service = IoTService(enabled=True)
    
    test_zone = AlertZone(
        zone_id="test_zone",
        points=[[400, 200], [800, 200], [800, 500], [400, 500]],
        zone_type="polygon",
        name="测试警戒区",
        alert_level="warning"
    )
    rule_engine.add_zone(test_zone)
    print(f"Added test zone: {test_zone.name}")
    
    stream_manager = StreamManager(
        source=test_video_path,
        conf_threshold=0.3
    )
    
    frame_count = [0]
    violation_count = [0]
    
    def on_frame(frame, tracks):
        frame_count[0] += 1
        
        for track in tracks:
            track_id = track['track_id']
            center = tuple(track['center'])
            bbox = track['bbox']
            
            violations = rule_engine.check_violation(track_id, center, bbox)
            
            for violation in violations:
                violation_count[0] += 1
                print(f"Violation detected: Track {track_id} at {center}")
                
                alert = alert_service.create_alert(violation, frame, track)
                print(f"Alert created: {alert['alert_id']}")
    
    stream_manager.set_frame_callback(on_frame)
    
    print("\nStarting video processing...")
    stream_manager.start()
    
    time.sleep(6)
    
    stream_manager.stop()
    
    print(f"\nProcessed {frame_count[0]} frames")
    print(f"Detected {violation_count[0]} violations")
    print(f"Total alerts: {len(alert_service.alerts)}")
    
    if os.path.exists(test_video_path):
        os.remove(test_video_path)
        print(f"Cleaned up test video: {test_video_path}")
    
    print("\n" + "=" * 60)
    print("Pipeline test completed!")
    print("=" * 60)


def test_zone_drawing():
    """测试区域绘制"""
    print("\nTesting zone drawing...")
    
    rule_engine = RuleEngine()
    
    zones = [
        AlertZone("zone1", [[100, 100], [300, 100], [300, 300], [100, 300]], "polygon", "区域A"),
        AlertZone("zone2", [[400, 100], [600, 100], [600, 300], [400, 300]], "polygon", "区域B"),
        AlertZone("line1", [[100, 400], [600, 400]], "line", "警戒线1"),
    ]
    
    for zone in zones:
        rule_engine.add_zone(zone)
    
    print(f"Added {len(zones)} zones")
    
    rule_engine.save_config()
    print("Saved zone configuration")
    
    rule_engine2 = RuleEngine()
    loaded_zones = rule_engine2.get_all_zones()
    print(f"Loaded {len(loaded_zones)} zones from config")


if __name__ == "__main__":
    test_zone_drawing()
    test_full_pipeline()
