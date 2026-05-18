"""
完整API路由模块
================
整合所有服务，提供完整的REST API接口
包含Swagger文档支持

作者：毕业设计项目
"""

from fastapi import APIRouter, HTTPException, Query, Path, Depends, BackgroundTasks, UploadFile, File
from fastapi.responses import FileResponse
from typing import List, Optional
from datetime import datetime, timedelta
import json
import asyncio
import os
import shutil

from ..schemas import (
    ZoneCreate, ZoneUpdate, ResponseModel, StreamStatus,
    StreamConfig, AlertModel, AlertStatistics, FightDetectionConfig
)
from ..services import RuleEngine, StreamManager, AlertService, IoTService
from ..services.storage import (
    StorageService, DatabaseManager, AlertRepository,
    PydanticModels, VideoClipper, DataCleanupScheduler
)
from ..config import settings

router = APIRouter()

rule_engine = RuleEngine()
stream_manager = StreamManager()
alert_service = AlertService()
iot_service = IoTService()

storage_service = StorageService(
    database_url=f"sqlite:///{settings.DATA_DIR}/alerts.db",
    data_dir=str(settings.DATA_DIR),
    retention_days=30
)

alert_service.set_storage_service(storage_service)
alert_service.set_rule_engine(rule_engine)


def init_event_loop(loop):
    """初始化事件循环引用"""
    alert_service.set_event_loop(loop)
    stream_manager.set_event_loop(loop)


def get_alert_repo() -> AlertRepository:
    return storage_service.alert_repo


@router.post(
    "/zones/reload",
    response_model=ResponseModel,
    tags=["区域管理"],
    summary="强制重新加载配置",
    description="强制规则引擎从文件重新加载配置，清除所有缓存"
)
async def reload_zones_config():
    # 清除规则引擎所有缓存
    rule_engine.zones.clear()
    rule_engine.violation_records.clear()
    rule_engine.track_history.clear()
    
    # 重新加载配置
    rule_engine.reload_config_if_changed()
    rule_engine.load_config()
    
    # 清除告警服务缓存
    alert_service.clear_alerts()
    
    return ResponseModel(
        success=True, 
        message="配置已重新加载，所有缓存已清除",
        data={"zone_count": len(rule_engine.zones)}
    )


@router.get("/", tags=["系统"])
async def api_root():
    """API根路径"""
    return {
        "name": "校园安防系统API",
        "version": "v1.0",
        "docs": "/docs",
        "endpoints": {
            "zones": "/api/zones",
            "alerts": "/api/alerts",
            "stream": "/api/stream",
            "iot": "/api/iot",
            "storage": "/api/storage"
        }
    }


# ==================== 区域管理 ====================

@router.get(
    "/zones",
    response_model=ResponseModel,
    tags=["区域管理"],
    summary="获取所有警戒区域",
    description="获取系统中配置的所有警戒区域列表"
)
async def get_zones():
    zones = rule_engine.get_all_zones()
    return ResponseModel(success=True, data=zones)


@router.post(
    "/zones",
    response_model=ResponseModel,
    tags=["区域管理"],
    summary="创建警戒区域",
    description="创建新的警戒区域，支持多边形和线段类型"
)
async def create_zone(zone: ZoneCreate):
    from ..services.rule_engine import AlertZone
    
    new_zone = AlertZone(
        zone_id=zone.zone_id,
        points=zone.points,
        zone_type=zone.zone_type,
        name=zone.name,
        description=zone.description,
        alert_level=zone.alert_level,
        is_normalized=True
    )
    
    rule_engine.add_zone(new_zone)
    rule_engine.save_config()
    rule_engine.reload_config_if_changed()
    
    return ResponseModel(success=True, message="区域创建成功", data=zone.dict())


@router.put(
    "/zones/{zone_id}",
    response_model=ResponseModel,
    tags=["区域管理"],
    summary="更新警戒区域",
    description="更新指定ID的警戒区域配置"
)
async def update_zone(
    zone_id: str = Path(..., description="区域ID"),
    zone: ZoneUpdate = ...
):
    update_data = zone.dict(exclude_unset=True)
    
    if not update_data:
        raise HTTPException(status_code=400, detail="没有需要更新的数据")
    
    success = rule_engine.update_zone(zone_id, **update_data)
    
    if not success:
        raise HTTPException(status_code=404, detail="区域不存在")
    
    rule_engine.save_config()
    rule_engine.reload_config_if_changed()
    
    return ResponseModel(success=True, message="区域更新成功")


@router.delete(
    "/zones/{zone_id}",
    response_model=ResponseModel,
    tags=["区域管理"],
    summary="删除警戒区域",
    description="删除指定ID的警戒区域，同时清除相关告警"
)
async def delete_zone(
    zone_id: str = Path(..., description="区域ID"),
    repo: AlertRepository = Depends(get_alert_repo)
):
    success = rule_engine.remove_zone(zone_id)
    
    if not success:
        raise HTTPException(status_code=404, detail="区域不存在")
    
    rule_engine.save_config()
    rule_engine.reload_config_if_changed()
    
    # 清除告警服务中该区域相关的告警和防抖缓存
    alert_service.clear_alerts(zone_id)
    
    # 清除数据库中该区域的告警
    try:
        repo.delete_alerts_by_zone(zone_id)
    except Exception as e:
        print(f"[删除区域] 清除数据库告警失败: {e}")
    
    return ResponseModel(success=True, message="区域删除成功")


# ==================== 视频流管理 ====================

UPLOAD_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data", "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

@router.post(
    "/stream/upload",
    response_model=ResponseModel,
    tags=["视频流"],
    summary="上传视频文件",
    description="上传视频文件用于离线检测分析"
)
async def upload_video(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(status_code=400, detail="未选择文件")
    
    allowed_exts = {'.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv', '.webm'}
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in allowed_exts:
        raise HTTPException(status_code=400, detail=f"不支持的视频格式: {ext}，支持: {', '.join(allowed_exts)}")
    
    file_path = os.path.join(UPLOAD_DIR, file.filename)
    try:
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
    except Exception as e:
        print(f"[视频上传] 保存文件失败: {e}")
        raise HTTPException(status_code=500, detail=f"保存文件失败: {str(e)}")
    
    file_size = os.path.getsize(file_path)
    abs_path = os.path.abspath(file_path)
    print(f"[视频上传] 文件已保存: {abs_path}, 大小: {file_size / 1024 / 1024:.1f}MB")
    
    return ResponseModel(
        success=True, 
        message="视频上传成功",
        data={
            "filename": file.filename,
            "path": abs_path,
            "size_mb": round(file_size / 1024 / 1024, 1)
        }
    )

@router.get(
    "/stream/videos",
    response_model=ResponseModel,
    tags=["视频流"],
    summary="获取已上传视频列表",
    description="获取已上传的视频文件列表"
)
async def list_videos():
    videos = []
    if os.path.exists(UPLOAD_DIR):
        for f in os.listdir(UPLOAD_DIR):
            fp = os.path.join(UPLOAD_DIR, f)
            if os.path.isfile(fp):
                ext = os.path.splitext(f)[1].lower()
                if ext in {'.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv', '.webm'}:
                    size = os.path.getsize(fp)
                    mtime = os.path.getmtime(fp)
                    videos.append({
                        "filename": f,
                        "path": fp,
                        "size_mb": round(size / 1024 / 1024, 1),
                        "upload_time": datetime.fromtimestamp(mtime).isoformat()
                    })
    videos.sort(key=lambda x: x['upload_time'], reverse=True)
    return ResponseModel(success=True, data=videos)

@router.delete(
    "/stream/videos/{filename}",
    response_model=ResponseModel,
    tags=["视频流"],
    summary="删除已上传视频",
    description="删除指定已上传的视频文件"
)
async def delete_video(filename: str):
    file_path = os.path.join(UPLOAD_DIR, filename)
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="文件不存在")
    os.remove(file_path)
    return ResponseModel(success=True, message="视频已删除")


@router.get(
    "/stream/status",
    response_model=ResponseModel,
    tags=["视频流"],
    summary="获取视频流状态",
    description="获取当前视频流的运行状态信息"
)
async def get_stream_status():
    status = stream_manager.get_status()
    return ResponseModel(success=True, data=status)


@router.post(
    "/stream/start",
    response_model=ResponseModel,
    tags=["视频流"],
    summary="启动视频流",
    description="启动视频流处理，支持自定义配置"
)
async def start_stream(config: Optional[StreamConfig] = None):
    if config and config.source:
        stream_manager.source = config.source
    else:
        stream_manager.source = "0"
    if config and config.conf_threshold:
        stream_manager.conf_threshold = config.conf_threshold
    if config and config.iou_threshold:
        stream_manager.iou_threshold = config.iou_threshold
    
    def on_frame(frame, tracks):
        if not rule_engine.zones:
            pass
        
        frame_width = frame.shape[1] if hasattr(frame, 'shape') else 1920
        frame_height = frame.shape[0] if hasattr(frame, 'shape') else 1080
        
        rule_engine.set_frame_size(frame_width, frame_height)
        
        for track in tracks:
            track_id = track['track_id']
            bottom_center = track.get('bottom_center', track.get('center'))
            if isinstance(bottom_center, dict):
                bottom_center = (bottom_center.get('x', 0.5), bottom_center.get('y', 0.5))
            bbox = track['bbox']
            is_normalized = track.get('is_normalized', True)
            
            violations = rule_engine.check_violation(
                track_id, 
                bottom_center, 
                bbox,
                is_normalized=is_normalized,
                frame_width=frame_width,
                frame_height=frame_height
            )
            
            for violation in violations:
                print(f"[告警] 检测到越界! 目标ID={track_id}, 区域={violation.get('zone_name')}, 类型={violation.get('violation_type')}")
                alert = alert_service.create_alert(violation, frame, track)
                _trigger_iot(alert)
        
        for fight_result in stream_manager.current_fight_results:
            alert = alert_service.create_alert(fight_result, frame)
            if alert:
                print(f"[告警] 斗殴检测告警! 级别={fight_result.get('alert_level')}")
                _trigger_iot(alert)

    def _trigger_iot(alert):
        if not alert:
            return
        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                asyncio.run_coroutine_threadsafe(
                    iot_service.trigger_alarm(alert),
                    loop
                )
        except Exception as e:
            print(f"触发IoT报警失败: {e}")
    
    stream_manager.set_frame_callback(on_frame)
    started = stream_manager.start()
    
    if not started:
        return ResponseModel(success=False, message=f"无法打开视频源: {stream_manager.source}，请检查文件是否存在且格式正确")
    
    return ResponseModel(success=True, message="视频流已启动")


@router.post(
    "/stream/stop",
    response_model=ResponseModel,
    tags=["视频流"],
    summary="停止视频流",
    description="停止当前视频流处理"
)
async def stop_stream():
    stream_manager.stop()
    return ResponseModel(success=True, message="视频流已停止")


@router.post(
    "/stream/pause",
    response_model=ResponseModel,
    tags=["视频流"],
    summary="暂停视频流",
    description="暂停当前视频流处理"
)
async def pause_stream():
    stream_manager.pause()
    return ResponseModel(success=True, message="视频流已暂停")


@router.post(
    "/stream/resume",
    response_model=ResponseModel,
    tags=["视频流"],
    summary="恢复视频流",
    description="恢复暂停的视频流处理"
)
async def resume_stream():
    stream_manager.resume()
    return ResponseModel(success=True, message="视频流已恢复")


@router.get(
    "/stream/snapshot",
    response_model=ResponseModel,
    tags=["视频流"],
    summary="获取快照",
    description="获取当前帧的快照图像"
)
async def get_snapshot():
    snapshot = stream_manager.get_snapshot()
    
    if snapshot is None:
        raise HTTPException(status_code=404, detail="快照不可用")
    
    return ResponseModel(success=True, data={"snapshot": snapshot})


# ==================== 告警管理 ====================

@router.get(
    "/alerts",
    response_model=ResponseModel,
    tags=["告警管理"],
    summary="获取告警列表",
    description="分页获取告警记录列表，支持多条件筛选"
)
async def get_alerts(
    skip: int = Query(0, ge=0, description="跳过记录数"),
    limit: int = Query(50, ge=1, le=100, description="返回记录数"),
    zone_name: Optional[str] = Query(None, description="区域名称筛选"),
    alert_type: Optional[str] = Query(None, description="告警类型筛选"),
    start_time: Optional[datetime] = Query(None, description="开始时间"),
    end_time: Optional[datetime] = Query(None, description="结束时间"),
    is_processed: Optional[bool] = Query(None, description="是否已处理"),
    repo: AlertRepository = Depends(get_alert_repo)
):
    alerts, total = repo.get_alerts(
        skip=skip,
        limit=limit,
        zone_name=zone_name,
        alert_type=alert_type,
        start_time=start_time,
        end_time=end_time,
        is_processed=is_processed
    )
    
    memory_alerts = {a['alert_id']: a for a in alert_service.alerts}
    
    return ResponseModel(
        success=True,
        data={
            "items": [
                {
                    "id": a.id,
                    "alert_id": a.alert_id,
                    "timestamp": a.timestamp.isoformat(),
                    "zone_name": a.zone_name,
                    "alert_type": a.alert_type,
                    "alert_level": a.alert_level,
                    "description": a.description,
                    "person_count": a.person_count,
                    "confidence": a.confidence,
                    "is_processed": a.is_processed,
                    "is_false_alarm": a.is_false_alarm,
                    "fight_info": json.loads(a.fight_info) if a.fight_info else memory_alerts.get(a.alert_id, {}).get('fight_info')
                }
                for a in alerts
            ],
            "total": total,
            "skip": skip,
            "limit": limit
        }
    )


@router.delete(
    "/alerts/clear",
    response_model=ResponseModel,
    tags=["告警管理"],
    summary="清除所有告警",
    description="清除内存和数据库中的所有告警记录"
)
async def clear_all_alerts(
    repo: AlertRepository = Depends(get_alert_repo)
):
    # 清除内存中的告警
    alert_service.clear_alerts()
    
    # 清除数据库中的告警
    try:
        repo.clear_all_alerts()
    except Exception as e:
        print(f"[清除告警] 数据库清除失败: {e}")
    
    return ResponseModel(success=True, message="所有告警已清除")


@router.get(
    "/alerts/{alert_id}",
    response_model=ResponseModel,
    tags=["告警管理"],
    summary="获取告警详情",
    description="获取指定ID的告警详细信息"
)
async def get_alert(
    alert_id: int = Path(..., description="告警ID"),
    repo: AlertRepository = Depends(get_alert_repo)
):
    alert = repo.get_alert(alert_id)
    
    if not alert:
        raise HTTPException(status_code=404, detail="告警不存在")
    
    return ResponseModel(
        success=True,
        data={
            "id": alert.id,
            "alert_id": alert.alert_id,
            "timestamp": alert.timestamp.isoformat(),
            "zone_name": alert.zone_name,
            "zone_id": alert.zone_id,
            "alert_type": alert.alert_type,
            "alert_level": alert.alert_level,
            "description": alert.description,
            "original_image_path": alert.original_image_path,
            "annotated_image_path": alert.annotated_image_path,
            "video_clip_path": alert.video_clip_path,
            "person_count": alert.person_count,
            "confidence": alert.confidence,
            "is_processed": alert.is_processed,
            "is_false_alarm": alert.is_false_alarm,
            "processed_by": alert.processed_by,
            "processed_at": alert.processed_at.isoformat() if alert.processed_at else None,
            "notes": alert.notes,
            "camera_id": alert.camera_id,
            "camera_name": alert.camera_name
        }
    )


@router.put(
    "/alerts/{alert_id}",
    response_model=ResponseModel,
    tags=["告警管理"],
    summary="更新告警状态",
    description="更新告警的处理状态、误报标记等信息"
)
async def update_alert(
    alert_id: int = Path(..., description="告警ID"),
    update_data: PydanticModels.AlertUpdate = ...,
    repo: AlertRepository = Depends(get_alert_repo)
):
    alert = repo.update_alert(alert_id, update_data)
    
    if not alert:
        raise HTTPException(status_code=404, detail="告警不存在")
    
    return ResponseModel(success=True, message="告警更新成功")


@router.delete(
    "/alerts/{alert_id}",
    response_model=ResponseModel,
    tags=["告警管理"],
    summary="删除告警",
    description="删除指定ID的告警记录"
)
async def delete_alert(
    alert_id: int = Path(..., description="告警ID"),
    repo: AlertRepository = Depends(get_alert_repo)
):
    success = repo.delete_alert(alert_id)
    
    if not success:
        raise HTTPException(status_code=404, detail="告警不存在")
    
    return ResponseModel(success=True, message="告警删除成功")


@router.get(
    "/alerts/statistics/overview",
    response_model=ResponseModel,
    tags=["告警管理"],
    summary="获取告警统计",
    description="获取告警统计数据，包括总数、今日、本周、按类型分布等"
)
async def get_alert_statistics(
    start_time: Optional[datetime] = Query(None, description="统计开始时间"),
    end_time: Optional[datetime] = Query(None, description="统计结束时间"),
    repo: AlertRepository = Depends(get_alert_repo)
):
    stats = repo.get_statistics(start_time, end_time)
    return ResponseModel(success=True, data=stats)


@router.get(
    "/alerts/{alert_id}/image",
    tags=["告警管理"],
    summary="获取告警图片",
    description="获取告警关联的原始图片或标注图片"
)
async def get_alert_image(
    alert_id: int = Path(..., description="告警ID"),
    image_type: str = Query("annotated", pattern="^(original|annotated)$", description="图片类型"),
    repo: AlertRepository = Depends(get_alert_repo)
):
    alert = repo.get_alert(alert_id)
    
    if not alert:
        raise HTTPException(status_code=404, detail="告警不存在")
    
    if image_type == "original":
        image_path = alert.original_image_path
    else:
        image_path = alert.annotated_image_path
    
    if not image_path:
        raise HTTPException(status_code=404, detail="图片不存在")
    
    import os
    if not os.path.exists(image_path):
        raise HTTPException(status_code=404, detail="图片文件不存在")
    
    return FileResponse(image_path, media_type="image/jpeg")


@router.get(
    "/alerts/{alert_id}/video",
    tags=["告警管理"],
    summary="获取告警视频",
    description="获取告警关联的视频片段"
)
async def get_alert_video(
    alert_id: int = Path(..., description="告警ID"),
    repo: AlertRepository = Depends(get_alert_repo)
):
    alert = repo.get_alert(alert_id)
    
    if not alert:
        raise HTTPException(status_code=404, detail="告警不存在")
    
    if not alert.video_clip_path:
        raise HTTPException(status_code=404, detail="视频不存在")
    
    import os
    if not os.path.exists(alert.video_clip_path):
        raise HTTPException(status_code=404, detail="视频文件不存在")
    
    return FileResponse(alert.video_clip_path, media_type="video/mp4")


# ==================== IoT设备管理 ====================

@router.get(
    "/iot/status",
    response_model=ResponseModel,
    tags=["IoT设备"],
    summary="获取IoT设备状态",
    description="获取所有IoT设备的当前状态"
)
async def get_iot_status():
    status = iot_service.get_device_status()
    return ResponseModel(success=True, data=status)


@router.post(
    "/iot/stop-alarm",
    response_model=ResponseModel,
    tags=["IoT设备"],
    summary="停止IoT报警",
    description="停止指定设备或所有设备的报警"
)
async def stop_iot_alarm(device_id: Optional[str] = Query(None, description="设备ID，为空则停止所有")):
    result = await iot_service.stop_alarm(device_id)
    return ResponseModel(success=result['success'], data=result)


@router.get(
    "/iot/history",
    response_model=ResponseModel,
    tags=["IoT设备"],
    summary="获取IoT指令历史",
    description="获取IoT设备指令执行历史记录"
)
async def get_iot_history(
    limit: int = Query(20, ge=1, le=100, description="返回记录数")
):
    history = iot_service.get_command_history(limit)
    return ResponseModel(success=True, data=history)


# ==================== 存储管理 ====================

@router.get(
    "/storage/info",
    response_model=ResponseModel,
    tags=["存储管理"],
    summary="获取存储信息",
    description="获取数据存储的使用情况"
)
async def get_storage_info():
    info = storage_service.cleanup_scheduler.get_storage_info()
    return ResponseModel(success=True, data=info)


@router.post(
    "/storage/cleanup",
    response_model=ResponseModel,
    tags=["存储管理"],
    summary="执行数据清理",
    description="手动触发过期数据清理"
)
async def trigger_cleanup():
    storage_service.cleanup_scheduler.cleanup()
    return ResponseModel(success=True, message="数据清理完成")


@router.get(
    "/storage/config",
    response_model=ResponseModel,
    tags=["存储管理"],
    summary="获取清理配置",
    description="获取数据清理的配置信息"
)
async def get_cleanup_config():
    return ResponseModel(
        success=True,
        data={
            "retention_days": storage_service.cleanup_scheduler.retention_days,
            "check_interval_hours": storage_service.cleanup_scheduler.check_interval / 3600
        }
    )


@router.put(
    "/storage/config",
    response_model=ResponseModel,
    tags=["存储管理"],
    summary="更新清理配置",
    description="更新数据清理的配置"
)
async def update_cleanup_config(
    retention_days: int = Query(..., ge=1, le=365, description="数据保留天数")
):
    storage_service.cleanup_scheduler.retention_days = retention_days
    return ResponseModel(success=True, message="配置更新成功")


# ==================== 斗殴检测管理 ====================

@router.get(
    "/fight/config",
    response_model=ResponseModel,
    tags=["斗殴检测"],
    summary="获取斗殴检测配置",
    description="获取当前斗殴检测的配置参数"
)
async def get_fight_config():
    config = stream_manager.fight_detector.get_config()
    return ResponseModel(success=True, data=config)


@router.put(
    "/fight/config",
    response_model=ResponseModel,
    tags=["斗殴检测"],
    summary="更新斗殴检测配置",
    description="更新斗殴检测的配置参数"
)
async def update_fight_config(config: FightDetectionConfig):
    stream_manager.fight_detector.update_config(**config.dict())
    return ResponseModel(success=True, message="斗殴检测配置已更新", data=config.dict())


@router.post(
    "/fight/toggle",
    response_model=ResponseModel,
    tags=["斗殴检测"],
    summary="开关斗殴检测",
    description="启用或禁用斗殴检测功能"
)
async def toggle_fight_detection(enabled: bool = Query(..., description="是否启用")):
    stream_manager.fight_detector.config.enabled = enabled
    status = "启用" if enabled else "禁用"
    return ResponseModel(success=True, message=f"斗殴检测已{status}")


@router.get(
    "/fight/status",
    response_model=ResponseModel,
    tags=["斗殴检测"],
    summary="获取斗殴检测状态",
    description="获取斗殴检测的当前状态和活跃斗殴信息"
)
async def get_fight_status():
    return ResponseModel(
        success=True,
        data={
            'enabled': stream_manager.fight_detector.config.enabled,
            'model_loaded': stream_manager.fight_detector.is_model_loaded,
            'active_fights': stream_manager.fight_detector.get_active_fights()
        }
    )


@router.post(
    "/fight/reset",
    response_model=ResponseModel,
    tags=["斗殴检测"],
    summary="重置斗殴检测状态",
    description="清除所有斗殴检测的缓冲记录"
)
async def reset_fight_detection():
    stream_manager.fight_detector.reset()
    return ResponseModel(success=True, message="斗殴检测状态已重置")


# ==================== WebSocket端点 ====================

from fastapi import WebSocket, WebSocketDisconnect
import asyncio
from collections import deque

MAX_QUEUE_SIZE = 10

video_frame_queues = {}

@router.websocket("/ws/video")
async def websocket_video(websocket: WebSocket):
    """视频流WebSocket连接 - 使用异步队列优化"""
    await websocket.accept()
    client_id = id(websocket)
    video_frame_queues[client_id] = asyncio.Queue(maxsize=MAX_QUEUE_SIZE)
    stream_manager.add_websocket_client(websocket)
    print(f"视频WebSocket已接受连接, client_id={client_id}")
    
    async def frame_sender():
        """异步帧发送协程"""
        queue = video_frame_queues.get(client_id)
        while True:
            try:
                frame_data = await asyncio.wait_for(queue.get(), timeout=1.0)
                await websocket.send_text(frame_data)
            except asyncio.TimeoutError:
                continue
            except Exception as e:
                print(f"帧发送错误: {e}")
                break
    
    sender_task = asyncio.create_task(frame_sender())
    
    try:
        while True:
            try:
                data = await asyncio.wait_for(websocket.receive_text(), timeout=30.0)
                message = json.loads(data)
                
                if message.get('type') == 'ping':
                    await websocket.send_text(json.dumps({'type': 'pong'}))
            except asyncio.TimeoutError:
                await websocket.send_text(json.dumps({'type': 'heartbeat'}))
                
    except WebSocketDisconnect:
        print(f"视频WebSocket断开连接, client_id={client_id}")
    except Exception as e:
        print(f"视频WebSocket错误: {e}")
    finally:
        sender_task.cancel()
        if client_id in video_frame_queues:
            del video_frame_queues[client_id]
        stream_manager.remove_websocket_client(websocket)


@router.websocket("/ws/alerts")
async def websocket_alerts(websocket: WebSocket):
    """告警WebSocket连接"""
    await websocket.accept()
    alert_service.add_websocket_client(websocket)
    print("告警WebSocket已接受连接")
    
    try:
        while True:
            try:
                data = await asyncio.wait_for(websocket.receive_text(), timeout=30.0)
                message = json.loads(data)
                
                if message.get('type') == 'ping':
                    await websocket.send_text(json.dumps({'type': 'pong'}))
            except asyncio.TimeoutError:
                await websocket.send_text(json.dumps({'type': 'heartbeat'}))
                
    except WebSocketDisconnect:
        alert_service.remove_websocket_client(websocket)
        print("告警WebSocket断开连接")
    except Exception as e:
        print(f"告警WebSocket错误: {e}")
        alert_service.remove_websocket_client(websocket)
