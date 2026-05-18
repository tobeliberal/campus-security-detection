from pydantic import BaseModel
from typing import List, Optional, Dict, Any
from datetime import datetime


class PointModel(BaseModel):
    x: float
    y: float


class ZoneCreate(BaseModel):
    zone_id: str
    points: List[List[float]]
    zone_type: str = "polygon"
    name: str = ""
    description: str = ""
    alert_level: str = "warning"


class ZoneUpdate(BaseModel):
    points: Optional[List[List[float]]] = None
    zone_type: Optional[str] = None
    name: Optional[str] = None
    description: Optional[str] = None
    alert_level: Optional[str] = None


class DetectionResult(BaseModel):
    bbox: List[float]
    confidence: float
    class_id: int
    class_name: str


class TrackResult(BaseModel):
    track_id: int
    bbox: List[float]
    tlwh: List[float]
    score: float
    center: List[float]
    age: int
    hit_streak: int


class AlertModel(BaseModel):
    alert_id: str
    track_id: Optional[int]
    zone_id: Optional[str]
    zone_name: str
    violation_type: str
    alert_level: str
    timestamp: str
    snapshot_path: Optional[str]
    snapshot_base64: Optional[str]
    bbox: Optional[List[float]]
    center: Optional[List[float]]


class StreamStatus(BaseModel):
    is_running: bool
    is_paused: bool
    source: str
    frame_width: int
    frame_height: int
    fps: int
    frame_count: int
    elapsed_time: float
    active_tracks: int
    websocket_clients: int
    fight_detection_enabled: bool = False
    fight_model_loaded: bool = False
    active_fights: int = 0


class FightDetectionConfig(BaseModel):
    enabled: bool = True
    hand_face_distance_threshold: float = 0.35
    keypoint_confidence_threshold: float = 0.5
    max_person_distance_ratio: float = 2.0
    min_continuous_frames: int = 5
    alert_cooldown_frames: int = 30
    low_alert_frames: int = 3
    medium_alert_frames: int = 5
    high_alert_frames: int = 10


class StreamConfig(BaseModel):
    source: Optional[str] = None
    conf_threshold: Optional[float] = None
    iou_threshold: Optional[float] = None


class IoTCommand(BaseModel):
    device_id: str
    device_type: str
    action: str
    parameters: Dict[str, Any] = {}
    metadata: Dict[str, Any] = {}


class AlertStatistics(BaseModel):
    total: int
    by_level: Dict[str, int]
    by_type: Dict[str, int]
    by_zone: Dict[str, int]


class ResponseModel(BaseModel):
    success: bool
    message: str = ""
    data: Optional[Any] = None


class WebSocketMessage(BaseModel):
    type: str
    data: Any
    timestamp: Optional[str] = None
