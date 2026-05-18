from pydantic_settings import BaseSettings
from typing import List, Optional
from pathlib import Path
import os

_BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class Settings(BaseSettings):
    APP_NAME: str = "校园安防目标检测与越界预警系统"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = True
    
    MODEL_PATH: str = os.path.join(_BASE_DIR, "weights", "yolov8n_cbam.pt")
    CONFIDENCE_THRESHOLD: float = 0.5
    IOU_THRESHOLD: float = 0.45
    SMALL_OBJECT_SIZE: int = 32
    
    TRACKER_TYPE: str = "bytetrack"
    TRACK_BUFFER: int = 30
    MATCH_THRESH: float = 0.8
    
    VIDEO_SOURCE: str = "0"
    RTSP_URL: Optional[str] = None
    FRAME_WIDTH: int = 1920
    FRAME_HEIGHT: int = 1080
    FPS: int = 25
    
    DATABASE_URL: str = f"sqlite+aiosqlite:///{os.path.join(_BASE_DIR, 'data', 'alerts.db')}"
    REDIS_URL: str = "redis://localhost:6379/0"
    
    CORS_ORIGINS: List[str] = ["*"]
    
    ALERT_SOUND_PATH: str = "assets/alert.wav"
    SNAPSHOT_DIR: str = os.path.join(_BASE_DIR, "data", "snapshots")
    LOG_DIR: str = os.path.join(_BASE_DIR, "logs")
    DATA_DIR: str = os.path.join(_BASE_DIR, "data")
    
    IoT_ENABLED: bool = True
    IoT_WEBHOOK_URL: Optional[str] = None

    FIGHT_DETECTION_ENABLED: bool = True
    FIGHT_MODEL_PATH: str = os.path.join(_BASE_DIR, "weights", "yolov8n-pose.pt")
    FIGHT_HAND_FACE_THRESHOLD: float = 0.6
    FIGHT_KEYPOINT_CONFIDENCE: float = 0.1
    FIGHT_MAX_PERSON_DISTANCE: float = 2.5
    FIGHT_MIN_CONTINUOUS_FRAMES: int = 5
    FIGHT_ALERT_COOLDOWN_FRAMES: int = 30
    FIGHT_LOW_ALERT_FRAMES: int = 3
    FIGHT_MEDIUM_ALERT_FRAMES: int = 5
    FIGHT_HIGH_ALERT_FRAMES: int = 10

    MAX_UPLOAD_SIZE: int = 500 * 1024 * 1024
    
    class Config:
        env_file = ".env"
        case_sensitive = True


settings = Settings()

Path(settings.SNAPSHOT_DIR).mkdir(parents=True, exist_ok=True)
Path(settings.LOG_DIR).mkdir(parents=True, exist_ok=True)
Path(settings.DATA_DIR).mkdir(parents=True, exist_ok=True)
