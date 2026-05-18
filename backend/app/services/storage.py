"""
数据库存储管理模块
==================
功能：
1. SQLAlchemy持久化：报警日志存储
2. 视频剪辑：告警前后5秒视频截取
3. 定时清理：30天数据自动清理
4. API文档：Pydantic模型定义

作者：毕业设计项目
用途：校园安防系统数据持久化
"""

import os
import time
import asyncio
import threading
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional, List, Dict, Any, Tuple
from dataclasses import dataclass
from enum import Enum
import logging
import json
import shutil

from sqlalchemy import (
    create_engine, Column, Integer, String, Float, DateTime, 
    Boolean, Text, ForeignKey, Index, and_, or_
)
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, Session, relationship
from sqlalchemy.pool import StaticPool
from pydantic import BaseModel, Field, validator
import cv2
import numpy as np

logger = logging.getLogger(__name__)

Base = declarative_base()


class AlertType(Enum):
    """告警类型枚举"""
    INTRUSION = "intrusion"
    LOITERING = "loitering"
    CROWDING = "crowding"
    FIGHTING = "fighting"
    FALLING = "falling"
    CUSTOM = "custom"


class AlertLevel(Enum):
    """告警级别枚举"""
    LOW = 1
    MEDIUM = 2
    HIGH = 3
    CRITICAL = 4


class Alert(Base):
    """告警记录表"""
    __tablename__ = "alerts"
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    alert_id = Column(String(36), unique=True, nullable=False, index=True)
    timestamp = Column(DateTime, nullable=False, index=True)
    zone_name = Column(String(100), nullable=False)
    zone_id = Column(String(50), nullable=True)
    alert_type = Column(String(50), nullable=False)
    alert_level = Column(Integer, default=2)
    description = Column(Text, nullable=True)
    
    original_image_path = Column(String(500), nullable=True)
    annotated_image_path = Column(String(500), nullable=True)
    video_clip_path = Column(String(500), nullable=True)
    
    person_count = Column(Integer, default=0)
    confidence = Column(Float, default=0.0)
    
    is_processed = Column(Boolean, default=False)
    is_false_alarm = Column(Boolean, default=False)
    processed_by = Column(String(100), nullable=True)
    processed_at = Column(DateTime, nullable=True)
    notes = Column(Text, nullable=True)
    
    camera_id = Column(String(50), nullable=True)
    camera_name = Column(String(100), nullable=True)
    fight_info = Column(Text, nullable=True)
    
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    __table_args__ = (
        Index('idx_alert_timestamp', 'timestamp'),
        Index('idx_alert_zone', 'zone_name'),
        Index('idx_alert_type', 'alert_type'),
    )


class DetectionRecord(Base):
    """检测记录表"""
    __tablename__ = "detection_records"
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    alert_id = Column(Integer, ForeignKey('alerts.id'), nullable=True)
    timestamp = Column(DateTime, nullable=False, index=True)
    
    track_id = Column(Integer, nullable=True)
    class_id = Column(Integer, nullable=False)
    class_name = Column(String(50), nullable=False)
    
    bbox_x1 = Column(Float, nullable=False)
    bbox_y1 = Column(Float, nullable=False)
    bbox_x2 = Column(Float, nullable=False)
    bbox_y2 = Column(Float, nullable=False)
    
    confidence = Column(Float, nullable=False)
    
    camera_id = Column(String(50), nullable=True)
    frame_id = Column(Integer, nullable=True)
    
    created_at = Column(DateTime, default=datetime.utcnow)
    
    alert = relationship("Alert", backref="detections")
    
    __table_args__ = (
        Index('idx_detection_timestamp', 'timestamp'),
    )


class SystemLog(Base):
    """系统日志表"""
    __tablename__ = "system_logs"
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    timestamp = Column(DateTime, default=datetime.utcnow, index=True)
    level = Column(String(20), nullable=False)
    module = Column(String(100), nullable=True)
    message = Column(Text, nullable=False)
    details = Column(Text, nullable=True)
    
    created_at = Column(DateTime, default=datetime.utcnow)


class ZoneConfig(Base):
    """区域配置表"""
    __tablename__ = "zone_configs"
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    zone_id = Column(String(50), unique=True, nullable=False)
    zone_name = Column(String(100), nullable=False)
    zone_type = Column(String(50), default="polygon")
    coordinates = Column(Text, nullable=False)
    
    is_active = Column(Boolean, default=True)
    alert_enabled = Column(Boolean, default=True)
    alert_types = Column(Text, default="[]")
    
    min_loitering_time = Column(Integer, default=30)
    max_person_count = Column(Integer, default=10)
    
    camera_id = Column(String(50), nullable=True)
    
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)


class PydanticModels:
    """Pydantic模型定义（用于FastAPI文档）"""
    
    class AlertBase(BaseModel):
        """告警基础模型"""
        zone_name: str = Field(..., description="区域名称", max_length=100)
        zone_id: Optional[str] = Field(None, description="区域ID", max_length=50)
        alert_type: str = Field(..., description="告警类型", max_length=50)
        alert_level: int = Field(2, ge=1, le=4, description="告警级别(1-4)")
        description: Optional[str] = Field(None, description="告警描述")
        person_count: int = Field(0, ge=0, description="检测到的人数")
        confidence: float = Field(0.0, ge=0.0, le=1.0, description="置信度")
        camera_id: Optional[str] = Field(None, description="摄像头ID")
        camera_name: Optional[str] = Field(None, description="摄像头名称")
        
    class AlertCreate(AlertBase):
        """创建告警请求模型"""
        original_image_path: Optional[str] = None
        annotated_image_path: Optional[str] = None
        fight_info: Optional[str] = None
        
    class AlertResponse(AlertBase):
        """告警响应模型"""
        id: int
        alert_id: str
        timestamp: datetime
        original_image_path: Optional[str]
        annotated_image_path: Optional[str]
        video_clip_path: Optional[str]
        is_processed: bool
        is_false_alarm: bool
        processed_by: Optional[str]
        processed_at: Optional[datetime]
        notes: Optional[str]
        created_at: datetime
        
        class Config:
            from_attributes = True
            
    class AlertUpdate(BaseModel):
        """更新告警请求模型"""
        is_processed: Optional[bool] = None
        is_false_alarm: Optional[bool] = None
        processed_by: Optional[str] = None
        notes: Optional[str] = None
        
    class AlertListResponse(BaseModel):
        """告警列表响应模型"""
        total: int
        items: List["PydanticModels.AlertResponse"]
        page: int
        page_size: int
        
    class DetectionBase(BaseModel):
        """检测记录基础模型"""
        class_id: int
        class_name: str
        bbox: List[float] = Field(..., min_length=4, max_length=4)
        confidence: float = Field(..., ge=0.0, le=1.0)
        track_id: Optional[int] = None
        
    class DetectionCreate(DetectionBase):
        """创建检测记录请求模型"""
        alert_id: Optional[int] = None
        camera_id: Optional[str] = None
        frame_id: Optional[int] = None
        
    class DetectionResponse(DetectionBase):
        """检测记录响应模型"""
        id: int
        timestamp: datetime
        alert_id: Optional[int]
        camera_id: Optional[str]
        frame_id: Optional[int]
        
        class Config:
            from_attributes = True
            
    class ZoneConfigBase(BaseModel):
        """区域配置基础模型"""
        zone_id: str
        zone_name: str
        zone_type: str = "polygon"
        coordinates: str
        is_active: bool = True
        alert_enabled: bool = True
        alert_types: List[str] = []
        min_loitering_time: int = 30
        max_person_count: int = 10
        camera_id: Optional[str] = None
        
        @validator('coordinates')
        def validate_coordinates(cls, v):
            try:
                coords = json.loads(v)
                if not isinstance(coords, list):
                    raise ValueError("坐标必须是列表格式")
            except json.JSONDecodeError:
                raise ValueError("坐标必须是有效的JSON格式")
            return v
            
    class ZoneConfigCreate(ZoneConfigBase):
        """创建区域配置请求模型"""
        pass
        
    class ZoneConfigResponse(ZoneConfigBase):
        """区域配置响应模型"""
        id: int
        created_at: datetime
        updated_at: datetime
        
        class Config:
            from_attributes = True
            
    class SystemLogCreate(BaseModel):
        """创建系统日志请求模型"""
        level: str
        module: Optional[str] = None
        message: str
        details: Optional[str] = None
        
    class SystemLogResponse(BaseModel):
        """系统日志响应模型"""
        id: int
        timestamp: datetime
        level: str
        module: Optional[str]
        message: str
        details: Optional[str]
        
        class Config:
            from_attributes = True
            
    class StatisticsResponse(BaseModel):
        """统计响应模型"""
        total_alerts: int
        alerts_today: int
        alerts_this_week: int
        alerts_by_type: Dict[str, int]
        alerts_by_zone: Dict[str, int]
        false_alarm_rate: float
        avg_response_time: Optional[float]


class DatabaseManager:
    """
    数据库管理器
    支持SQLite和PostgreSQL
    """
    
    def __init__(
        self,
        database_url: str = "sqlite:///./data/alerts.db",
        echo: bool = False
    ):
        """
        初始化数据库管理器
        
        Args:
            database_url: 数据库连接URL
            echo: 是否打印SQL语句
        """
        self.database_url = database_url
        
        if database_url.startswith("sqlite"):
            self.engine = create_engine(
                database_url,
                echo=echo,
                connect_args={"check_same_thread": False},
                poolclass=StaticPool
            )
        else:
            self.engine = create_engine(database_url, echo=echo)
            
        self.SessionLocal = sessionmaker(
            autocommit=False,
            autoflush=False,
            bind=self.engine
        )
        
        self._create_tables()
        
    def _create_tables(self):
        """创建数据表"""
        Base.metadata.create_all(bind=self.engine)
        logger.info("数据库表创建完成")
        
    def get_session(self) -> Session:
        """获取数据库会话"""
        return self.SessionLocal()
    
    def close(self):
        """关闭数据库连接"""
        self.engine.dispose()


class AlertRepository:
    """告警数据仓库"""
    
    def __init__(self, db_manager: DatabaseManager):
        self.db_manager = db_manager
        
    def create_alert(
        self,
        alert_data: PydanticModels.AlertCreate,
        alert_id: Optional[str] = None
    ) -> Alert:
        """创建告警记录"""
        import uuid
        
        session = self.db_manager.get_session()
        try:
            alert = Alert(
                alert_id=alert_id or str(uuid.uuid4()),
                timestamp=datetime.utcnow(),
                zone_name=alert_data.zone_name,
                zone_id=alert_data.zone_id,
                alert_type=alert_data.alert_type,
                alert_level=alert_data.alert_level,
                description=alert_data.description,
                original_image_path=alert_data.original_image_path,
                annotated_image_path=alert_data.annotated_image_path,
                person_count=alert_data.person_count,
                confidence=alert_data.confidence,
                camera_id=alert_data.camera_id,
                camera_name=alert_data.camera_name,
                fight_info=getattr(alert_data, 'fight_info', None)
            )
            
            session.add(alert)
            session.commit()
            session.refresh(alert)
            
            return alert
        finally:
            session.close()
            
    def get_alert(self, alert_id: int) -> Optional[Alert]:
        """获取单个告警"""
        session = self.db_manager.get_session()
        try:
            return session.query(Alert).filter(Alert.id == alert_id).first()
        finally:
            session.close()
            
    def get_alert_by_uuid(self, alert_id: str) -> Optional[Alert]:
        """通过UUID获取告警"""
        session = self.db_manager.get_session()
        try:
            return session.query(Alert).filter(Alert.alert_id == alert_id).first()
        finally:
            session.close()
            
    def get_alerts(
        self,
        skip: int = 0,
        limit: int = 100,
        zone_name: Optional[str] = None,
        alert_type: Optional[str] = None,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
        is_processed: Optional[bool] = None
    ) -> Tuple[List[Alert], int]:
        """获取告警列表"""
        session = self.db_manager.get_session()
        try:
            query = session.query(Alert)
            
            if zone_name:
                query = query.filter(Alert.zone_name == zone_name)
            if alert_type:
                query = query.filter(Alert.alert_type == alert_type)
            if start_time:
                query = query.filter(Alert.timestamp >= start_time)
            if end_time:
                query = query.filter(Alert.timestamp <= end_time)
            if is_processed is not None:
                query = query.filter(Alert.is_processed == is_processed)
                
            total = query.count()
            alerts = query.order_by(Alert.timestamp.desc()).offset(skip).limit(limit).all()
            
            return alerts, total
        finally:
            session.close()
            
    def update_alert(
        self,
        alert_id: int,
        update_data: PydanticModels.AlertUpdate
    ) -> Optional[Alert]:
        """更新告警"""
        session = self.db_manager.get_session()
        try:
            alert = session.query(Alert).filter(Alert.id == alert_id).first()
            if not alert:
                return None
                
            if update_data.is_processed is not None:
                alert.is_processed = update_data.is_processed
            if update_data.is_false_alarm is not None:
                alert.is_false_alarm = update_data.is_false_alarm
            if update_data.processed_by is not None:
                alert.processed_by = update_data.processed_by
                alert.processed_at = datetime.utcnow()
            if update_data.notes is not None:
                alert.notes = update_data.notes
                
            session.commit()
            session.refresh(alert)
            
            return alert
        finally:
            session.close()
            
    def delete_alert(self, alert_id: int) -> bool:
        """删除告警"""
        session = self.db_manager.get_session()
        try:
            alert = session.query(Alert).filter(Alert.id == alert_id).first()
            if not alert:
                return False
                
            session.delete(alert)
            session.commit()
            
            return True
        finally:
            session.close()
    
    def clear_all_alerts(self) -> int:
        """清除所有告警记录
        
        Returns:
            删除的记录数
        """
        session = self.db_manager.get_session()
        try:
            count = session.query(Alert).count()
            session.query(Alert).delete()
            session.commit()
            print(f"[数据库] 已清除 {count} 条告警记录")
            return count
        finally:
            session.close()
    
    def delete_alerts_by_zone(self, zone_id: str) -> int:
        """删除指定区域的所有告警
        
        Args:
            zone_id: 区域ID
            
        Returns:
            删除的记录数
        """
        session = self.db_manager.get_session()
        try:
            # 同时匹配 zone_id 和 zone_name（兼容不同格式的区域标识）
            count = session.query(Alert).filter(
                (Alert.zone_id == zone_id) | (Alert.zone_name == zone_id)
            ).delete()
            session.commit()
            print(f"[数据库] 已清除区域 {zone_id} 的 {count} 条告警记录")
            return count
        finally:
            session.close()
            
    def get_statistics(
        self,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None
    ) -> Dict[str, Any]:
        """获取统计数据"""
        session = self.db_manager.get_session()
        try:
            if start_time is None:
                start_time = datetime.utcnow() - timedelta(days=30)
            if end_time is None:
                end_time = datetime.utcnow()
                
            total_alerts = session.query(Alert).filter(
                Alert.timestamp >= start_time,
                Alert.timestamp <= end_time
            ).count()
            
            today_start = datetime.utcnow().replace(
                hour=0, minute=0, second=0, microsecond=0
            )
            alerts_today = session.query(Alert).filter(
                Alert.timestamp >= today_start
            ).count()
            
            week_start = datetime.utcnow() - timedelta(days=7)
            alerts_this_week = session.query(Alert).filter(
                Alert.timestamp >= week_start
            ).count()
            
            from sqlalchemy import func
            
            alerts_by_type = dict(
                session.query(Alert.alert_type, func.count(Alert.id))
                .filter(Alert.timestamp >= start_time)
                .group_by(Alert.alert_type)
                .all()
            )
            
            alerts_by_zone = dict(
                session.query(Alert.zone_name, func.count(Alert.id))
                .filter(Alert.timestamp >= start_time)
                .group_by(Alert.zone_name)
                .all()
            )
            
            false_alarms = session.query(Alert).filter(
                Alert.timestamp >= start_time,
                Alert.is_false_alarm == True
            ).count()
            
            false_alarm_rate = false_alarms / total_alerts if total_alerts > 0 else 0
            
            return {
                "total_alerts": total_alerts,
                "alerts_today": alerts_today,
                "alerts_this_week": alerts_this_week,
                "alerts_by_type": alerts_by_type,
                "alerts_by_zone": alerts_by_zone,
                "false_alarm_rate": round(false_alarm_rate, 4)
            }
        finally:
            session.close()


class VideoClipper:
    """
    视频剪辑器
    自动截取告警前后视频片段
    """
    
    def __init__(
        self,
        video_source: str,
        output_dir: str = "data/video_clips",
        clip_duration: int = 5,
        fps: int = 25
    ):
        """
        初始化视频剪辑器
        
        Args:
            video_source: 视频源（文件路径或RTSP地址）
            output_dir: 输出目录
            clip_duration: 前后截取时长（秒）
            fps: 输出帧率
        """
        self.video_source = video_source
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.clip_duration = clip_duration
        self.fps = fps
        
        self._frame_buffer = []
        self._buffer_size = clip_duration * fps * 2
        self._lock = threading.Lock()
        self._recording = False
        
    def add_frame(self, frame: np.ndarray, timestamp: float):
        """
        添加帧到缓冲区
        
        Args:
            frame: 视频帧
            timestamp: 时间戳
        """
        with self._lock:
            self._frame_buffer.append((frame.copy(), timestamp))
            
            if len(self._frame_buffer) > self._buffer_size:
                self._frame_buffer.pop(0)
                
    def create_clip(
        self,
        alert_id: str,
        alert_time: Optional[float] = None,
        pre_duration: Optional[int] = None,
        post_duration: Optional[int] = None
    ) -> Optional[str]:
        """
        创建视频片段
        
        Args:
            alert_id: 告警ID
            alert_time: 告警时间戳
            pre_duration: 前置时长
            post_duration: 后置时长
            
        Returns:
            视频文件路径
        """
        pre_duration = pre_duration or self.clip_duration
        post_duration = post_duration or self.clip_duration
        
        with self._lock:
            if len(self._frame_buffer) == 0:
                logger.warning("帧缓冲区为空，无法创建视频片段")
                return None
                
            if alert_time is None:
                alert_time = self._frame_buffer[-1][1]
                
            start_time = alert_time - pre_duration
            end_time = alert_time + post_duration
            
            frames_to_save = [
                (frame, ts) for frame, ts in self._frame_buffer
                if start_time <= ts <= end_time
            ]
            
            if not frames_to_save:
                logger.warning("没有找到符合时间范围的帧")
                return None
                
        output_path = self.output_dir / f"{alert_id}.mp4"
        
        try:
            height, width = frames_to_save[0][0].shape[:2]
            
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(
                str(output_path),
                fourcc,
                self.fps,
                (width, height)
            )
            
            for frame, _ in frames_to_save:
                out.write(frame)
                
            out.release()
            
            logger.info(f"视频片段已保存: {output_path}")
            return str(output_path)
            
        except Exception as e:
            logger.error(f"创建视频片段失败: {e}")
            return None
            
    def start_recording(self, alert_id: str):
        """开始录制（告警后继续录制）"""
        self._recording = True
        
    def stop_recording(self):
        """停止录制"""
        self._recording = False


class DataCleanupScheduler:
    """
    数据清理调度器
    定时清理过期数据
    """
    
    def __init__(
        self,
        db_manager: DatabaseManager,
        data_dir: str = "data",
        retention_days: int = 30,
        check_interval_hours: int = 24
    ):
        """
        初始化清理调度器
        
        Args:
            db_manager: 数据库管理器
            data_dir: 数据目录
            retention_days: 数据保留天数
            check_interval_hours: 检查间隔（小时）
        """
        self.db_manager = db_manager
        self.data_dir = Path(data_dir)
        self.retention_days = retention_days
        self.check_interval = check_interval_hours * 3600
        
        self._running = False
        self._thread = None
        
    def start(self):
        """启动清理调度"""
        if self._running:
            return
            
        self._running = True
        self._thread = threading.Thread(target=self._cleanup_loop, daemon=True)
        self._thread.start()
        logger.info("数据清理调度器已启动")
        
    def stop(self):
        """停止清理调度"""
        self._running = False
        if self._thread:
            self._thread.join(timeout=5)
        logger.info("数据清理调度器已停止")
        
    def _cleanup_loop(self):
        """清理循环"""
        while self._running:
            try:
                self.cleanup()
            except Exception as e:
                logger.error(f"清理任务执行失败: {e}")
                
            time.sleep(self.check_interval)
            
    def cleanup(self):
        """执行清理"""
        cutoff_date = datetime.utcnow() - timedelta(days=self.retention_days)
        logger.info(f"开始清理 {cutoff_date} 之前的数据")
        
        self._cleanup_database(cutoff_date)
        self._cleanup_files(cutoff_date)
        
    def _cleanup_database(self, cutoff_date: datetime):
        """清理数据库记录"""
        session = self.db_manager.get_session()
        try:
            deleted_alerts = session.query(Alert).filter(
                Alert.timestamp < cutoff_date
            ).delete()
            
            deleted_detections = session.query(DetectionRecord).filter(
                DetectionRecord.timestamp < cutoff_date
            ).delete()
            
            deleted_logs = session.query(SystemLog).filter(
                SystemLog.timestamp < cutoff_date
            ).delete()
            
            session.commit()
            
            logger.info(
                f"数据库清理完成: 告警={deleted_alerts}, "
                f"检测记录={deleted_detections}, 日志={deleted_logs}"
            )
        finally:
            session.close()
            
    def _cleanup_files(self, cutoff_date: datetime):
        """清理文件"""
        cleanup_count = 0
        cleanup_size = 0
        
        for subdir in ["images", "video_clips", "annotated"]:
            dir_path = self.data_dir / subdir
            if not dir_path.exists():
                continue
                
            for file_path in dir_path.iterdir():
                if file_path.is_file():
                    file_mtime = datetime.fromtimestamp(file_path.stat().st_mtime)
                    if file_mtime < cutoff_date:
                        cleanup_size += file_path.stat().st_size
                        file_path.unlink()
                        cleanup_count += 1
                        
        logger.info(
            f"文件清理完成: 数量={cleanup_count}, "
            f"释放空间={cleanup_size / (1024*1024):.2f}MB"
        )
        
    def get_storage_info(self) -> Dict[str, Any]:
        """获取存储信息"""
        total_size = 0
        file_counts = {}
        
        for subdir in ["images", "video_clips", "annotated"]:
            dir_path = self.data_dir / subdir
            if dir_path.exists():
                count = 0
                size = 0
                for f in dir_path.iterdir():
                    if f.is_file():
                        count += 1
                        size += f.stat().st_size
                file_counts[subdir] = {"count": count, "size_mb": size / (1024*1024)}
                total_size += size
                
        return {
            "total_size_mb": total_size / (1024*1024),
            "retention_days": self.retention_days,
            "directories": file_counts
        }


class StorageService:
    """
    存储服务
    整合数据库、视频剪辑和清理功能
    """
    
    def __init__(
        self,
        database_url: str = "sqlite:///./data/alerts.db",
        data_dir: str = "data",
        retention_days: int = 30
    ):
        self.db_manager = DatabaseManager(database_url)
        self.alert_repo = AlertRepository(self.db_manager)
        self.cleanup_scheduler = DataCleanupScheduler(
            self.db_manager, data_dir, retention_days
        )
        
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
        (self.data_dir / "images").mkdir(exist_ok=True)
        (self.data_dir / "annotated").mkdir(exist_ok=True)
        (self.data_dir / "video_clips").mkdir(exist_ok=True)
        
        self._video_clippers: Dict[str, VideoClipper] = {}
        
    def start(self):
        """启动服务"""
        self.cleanup_scheduler.start()
        
    def stop(self):
        """停止服务"""
        self.cleanup_scheduler.stop()
        self.db_manager.close()
        
    def register_video_source(
        self,
        source_id: str,
        video_source: str,
        clip_duration: int = 5
    ):
        """注册视频源"""
        clipper = VideoClipper(
            video_source,
            str(self.data_dir / "video_clips"),
            clip_duration
        )
        self._video_clippers[source_id] = clipper
        
    def add_frame(self, source_id: str, frame: np.ndarray, timestamp: float):
        """添加帧到视频缓冲"""
        if source_id in self._video_clippers:
            self._video_clippers[source_id].add_frame(frame, timestamp)
            
    def save_alert(
        self,
        zone_name: str,
        alert_type: str,
        description: str,
        original_image: Optional[np.ndarray] = None,
        annotated_image: Optional[np.ndarray] = None,
        create_video_clip: bool = False,
        source_id: Optional[str] = None,
        alert_id: Optional[str] = None,
        **kwargs
    ) -> Alert:
        """
        保存告警
        
        Args:
            zone_name: 区域名称
            alert_type: 告警类型
            description: 描述
            original_image: 原始图像
            annotated_image: 标注图像
            create_video_clip: 是否创建视频片段
            source_id: 视频源ID
            alert_id: 可选的告警ID
            **kwargs: 其他参数
            
        Returns:
            告警记录
        """
        import uuid
        if alert_id is None:
            alert_id = str(uuid.uuid4())
        
        original_path = None
        annotated_path = None
        video_path = None
        
        if original_image is not None:
            original_path = str(self.data_dir / "images" / f"{alert_id}.jpg")
            cv2.imwrite(original_path, original_image)
            
        if annotated_image is not None:
            annotated_path = str(self.data_dir / "annotated" / f"{alert_id}.jpg")
            cv2.imwrite(annotated_path, annotated_image)
            
        if create_video_clip and source_id and source_id in self._video_clippers:
            video_path = self._video_clippers[source_id].create_clip(alert_id)
            
        alert_data = PydanticModels.AlertCreate(
            zone_name=zone_name,
            alert_type=alert_type,
            description=description,
            original_image_path=original_path,
            annotated_image_path=annotated_path,
            **kwargs
        )
        
        alert = self.alert_repo.create_alert(alert_data, alert_id)
        
        if video_path:
            session = self.db_manager.get_session()
            try:
                alert.video_clip_path = video_path
                session.commit()
            finally:
                session.close()
                
        return alert


def init_database(database_url: str = "sqlite:///./data/alerts.db") -> DatabaseManager:
    """初始化数据库"""
    return DatabaseManager(database_url)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    print("=" * 60)
    print("数据库存储管理模块测试")
    print("=" * 60)
    
    db = init_database("sqlite:///./test_data/alerts.db")
    alert_repo = AlertRepository(db)
    
    alert = alert_repo.create_alert(
        PydanticModels.AlertCreate(
            zone_name="操场入口",
            alert_type="intrusion",
            description="检测到人员越界",
            person_count=1,
            confidence=0.92
        )
    )
    print(f"\n创建告警: ID={alert.id}, UUID={alert.alert_id}")
    
    alerts, total = alert_repo.get_alerts(limit=10)
    print(f"查询告警: 总数={total}")
    
    stats = alert_repo.get_statistics()
    print(f"\n统计数据:")
    print(f"  总告警数: {stats['total_alerts']}")
    print(f"  今日告警: {stats['alerts_today']}")
    print(f"  本周告警: {stats['alerts_this_week']}")
    
    db.close()
    
    print("\n" + "=" * 60)
    print("使用示例:")
    print("=" * 60)
    print("""
# 初始化存储服务
from storage import StorageService

storage = StorageService(
    database_url="sqlite:///./data/alerts.db",
    data_dir="data",
    retention_days=30
)
storage.start()

# 保存告警
alert = storage.save_alert(
    zone_name="操场入口",
    alert_type="intrusion",
    description="检测到人员越界",
    original_image=frame,
    annotated_image=annotated_frame,
    create_video_clip=True,
    source_id="camera_01"
)

# 查询告警
alerts, total = storage.alert_repo.get_alerts(
    zone_name="操场入口",
    start_time=datetime.utcnow() - timedelta(days=7)
)

# 获取统计
stats = storage.alert_repo.get_statistics()

# 停止服务
storage.stop()
""")
