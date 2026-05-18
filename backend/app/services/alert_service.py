import asyncio
import json
import base64
import threading
from datetime import datetime
from typing import Optional, List, Dict
from pathlib import Path
import cv2
import numpy as np

from ..config import settings


class AlertService:
    """
    告警服务
    
    管理告警记录、快照保存和告警推送
    """
    
    def __init__(self, snapshot_dir: Optional[str] = None):
        self.snapshot_dir = Path(snapshot_dir or settings.SNAPSHOT_DIR)
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)
        
        self.alerts: List[Dict] = []
        self.max_alerts = 1000
        
        self.websocket_clients: List = []
        self._event_loop = None
        
        self._debounce_cache: Dict[int, float] = {}
        self._debounce_seconds = 30.0
        
        self._storage_service = None
        self._rule_engine = None  # 规则引擎引用
    
    def set_event_loop(self, loop):
        """设置事件循环引用"""
        self._event_loop = loop
    
    def set_rule_engine(self, rule_engine):
        """设置规则引擎引用"""
        self._rule_engine = rule_engine
    
    def set_storage_service(self, storage_service):
        """设置存储服务"""
        self._storage_service = storage_service
    
    def _should_alert(self, track_id: int) -> bool:
        """检查是否应该触发告警（防抖）"""
        now = datetime.now().timestamp()
        last_alert = self._debounce_cache.get(track_id, 0)
        
        if now - last_alert < self._debounce_seconds:
            return False
        
        self._debounce_cache[track_id] = now
        
        old_keys = [k for k, v in self._debounce_cache.items() if now - v > 60]
        for k in old_keys:
            del self._debounce_cache[k]
        
        return True
    
    def create_alert(
        self,
        violation: Dict,
        frame: np.ndarray,
        track_info: Optional[Dict] = None
    ) -> Optional[Dict]:
        """
        创建告警记录
        
        Args:
            violation: 违规信息
            frame: 当前帧图像
            track_info: 追踪信息
            
        Returns:
            告警记录
        """
        zone_id = violation.get('zone_id')
        zone_name = violation.get('zone_name', '')
        violation_type = violation.get('violation_type', 'unknown')

        if violation_type != 'fighting' and self._rule_engine is not None:
            zone_exists = False
            for zid, zone in self._rule_engine.zones.items():
                if zid == zone_id or zone.name == zone_name:
                    zone_exists = True
                    break

            if not zone_exists:
                print(f"[告警服务] 区域 {zone_id or zone_name} 已删除，跳过告警")
                return None
        
        track_id = violation.get('track_id')
        if track_id is not None and not self._should_alert(track_id):
            return None
        
        alert_id = f"alert_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
        
        snapshot_path = self._save_snapshot(alert_id, frame, violation)
        
        alert = {
            'alert_id': alert_id,
            'track_id': track_id,
            'zone_id': zone_id,
            'zone_name': zone_name,
            'violation_type': violation.get('violation_type', 'unknown'),
            'alert_level': violation.get('alert_level', 'warning'),
            'timestamp': datetime.now().isoformat(),
            'snapshot_path': str(snapshot_path),
            'snapshot_base64': self._encode_snapshot(frame),
            'bbox': violation.get('bbox'),
            'center': violation.get('center'),
            'track_info': track_info,
            'fight_info': violation.get('fight_info')
        }
        
        self.alerts.append(alert)
        
        if len(self.alerts) > self.max_alerts:
            self.alerts = self.alerts[-self.max_alerts:]
        
        self._persist_alert(alert, frame)
        
        self._broadcast_alert_sync(alert)
        
        return alert
    
    def _annotate_frame(self, frame: np.ndarray, info: Dict, is_violation: bool = False) -> np.ndarray:
        annotated = frame.copy()
        violation_type = info.get('violation_type', 'unknown')
        h, w = frame.shape[:2]

        if violation_type == 'fighting':
            fight_info = info.get('fight_info', {})
            for person_bbox, color in [(fight_info.get('bbox_a', []), (0, 0, 255)), (fight_info.get('bbox_b', []), (0, 165, 255))]:
                if person_bbox and len(person_bbox) >= 4:
                    if info.get('is_normalized', True):
                        x1, y1 = int(person_bbox[0] * w), int(person_bbox[1] * h)
                        x2, y2 = int(person_bbox[2] * w), int(person_bbox[3] * h)
                    else:
                        x1, y1, x2, y2 = int(person_bbox[0]), int(person_bbox[1]), int(person_bbox[2]), int(person_bbox[3])
                    cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 3)
            label = f"FIGHT A:{fight_info.get('person_a_id')} B:{fight_info.get('person_b_id')}"
            cv2.putText(annotated, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
        else:
            bbox = info.get('bbox')
            if bbox:
                x1, y1 = int(bbox[0] * w), int(bbox[1] * h)
                x2, y2 = int(bbox[2] * w), int(bbox[3] * h)
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 0, 255), 3)
                label = f"ID:{info.get('track_id', '?')} - {violation_type}"
                cv2.putText(annotated, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            if is_violation:
                center = info.get('center')
                if center:
                    cx, cy = int(center[0] * w), int(center[1] * h)
                    cv2.circle(annotated, (cx, cy), 5, (0, 255, 255), -1)

        return annotated

    def _persist_alert(self, alert: Dict, frame: np.ndarray):
        if self._storage_service is None or frame is None:
            return

        try:
            annotated_frame = self._annotate_frame(frame, alert)
            violation_type = alert.get('violation_type', 'unknown')

            if violation_type == 'fighting':
                fight_info = alert.get('fight_info', {})
                description = f"斗殴检测: 人员{fight_info.get('person_a_id')}与{fight_info.get('person_b_id')}发生肢体冲突"
            else:
                description = f"目标ID {alert.get('track_id')} 越界"

            fight_info_data = alert.get('fight_info')
            fight_info_json = json.dumps(fight_info_data) if fight_info_data else None

            self._storage_service.save_alert(
                zone_name=alert.get('zone_name', '未知区域'),
                alert_type=violation_type,
                description=description,
                original_image=frame,
                annotated_image=annotated_frame,
                zone_id=alert.get('zone_id'),
                alert_level={'info': 1, 'warning': 2, 'critical': 3}.get(alert.get('alert_level'), 2),
                person_count=2 if violation_type == 'fighting' else 1,
                confidence=0.9,
                alert_id=alert.get('alert_id'),
                fight_info=fight_info_json
            )
            print(f"[告警持久化] 已保存到数据库: {alert['alert_id']}")
        except Exception as e:
            print(f"[告警持久化] 保存失败: {e}")

    def _save_snapshot(self, alert_id: str, frame: np.ndarray, violation: Dict):
        if frame is None:
            return None

        snapshot_frame = self._annotate_frame(frame, violation, is_violation=True)

        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        cv2.putText(snapshot_frame, timestamp, (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        filename = f"{alert_id}.jpg"
        filepath = self.snapshot_dir / filename
        cv2.imwrite(str(filepath), snapshot_frame, [cv2.IMWRITE_JPEG_QUALITY, 90])

        return filepath
    
    def _encode_snapshot(self, frame: np.ndarray) -> str:
        if frame is None:
            return ''
        _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        return base64.b64encode(buffer).decode('utf-8')
    
    def clear_alerts(self, zone_id: str = None):
        """清除告警记录
        
        Args:
            zone_id: 可选，指定清除哪个区域的告警，None表示清除所有
        """
        if zone_id:
            # 只清除指定区域的告警
            self.alerts = [a for a in self.alerts if a.get('zone_id') != zone_id]
            print(f"[告警服务] 已清除区域 {zone_id} 的告警")
            # 只清除该区域相关的防抖缓存（通过track_id关联）
            # 注意：由于防抖缓存是按track_id存储的，无法直接按zone_id清除
            # 所以在清除指定区域告警时，保留防抖缓存以避免其他区域的误报
        else:
            # 清除所有告警
            self.alerts = []
            self._debounce_cache.clear()
            print(f"[告警服务] 已清除所有告警和防抖缓存")
    
    def _broadcast_alert_sync(self, alert: Dict):
        """同步广播告警到所有WebSocket客户端"""
        if not self.websocket_clients:
            print(f"[告警广播] 无WebSocket客户端连接")
            return
        
        message = json.dumps({
            'type': 'alert',
            'data': alert
        }, ensure_ascii=False)
        
        print(f"[告警广播] 准备广播到 {len(self.websocket_clients)} 个客户端")
        
        if self._event_loop and self._event_loop.is_running():
            asyncio.run_coroutine_threadsafe(
                self._send_to_all_clients(message),
                self._event_loop
            )
        else:
            print(f"[告警广播] 事件循环不可用")
    
    async def _send_to_all_clients(self, message: str):
        """发送消息到所有客户端"""
        disconnected = []
        for client in self.websocket_clients[:]:
            try:
                await client.send_text(message)
                print(f"[告警广播] 发送成功")
            except Exception as e:
                print(f"[告警广播] 发送失败: {e}")
                disconnected.append(client)
        
        for client in disconnected:
            if client in self.websocket_clients:
                self.websocket_clients.remove(client)
    
    async def _broadcast_alert(self, alert: Dict):
        """异步广播告警（保留兼容）"""
        self._broadcast_alert_sync(alert)
    
    def get_alerts(self, limit: int = 50, offset: int = 0) -> List[Dict]:
        """获取告警列表"""
        return self.alerts[offset:offset + limit]
    
    def get_alert_by_id(self, alert_id: str) -> Optional[Dict]:
        """根据ID获取告警"""
        for alert in self.alerts:
            if alert['alert_id'] == alert_id:
                return alert
        return None
    
    def add_websocket_client(self, client):
        """添加WebSocket客户端"""
        self.websocket_clients.append(client)
        print(f"[告警WebSocket] 客户端已连接，当前客户端数: {len(self.websocket_clients)}")
    
    def remove_websocket_client(self, client):
        """移除WebSocket客户端"""
        if client in self.websocket_clients:
            self.websocket_clients.remove(client)
        print(f"[告警WebSocket] 客户端已断开，当前客户端数: {len(self.websocket_clients)}")
    
    def get_statistics(self) -> Dict:
        """获取告警统计信息"""
        if not self.alerts:
            return {
                'total': 0,
                'by_level': {},
                'by_type': {},
                'by_zone': {}
            }
        
        by_level = {}
        by_type = {}
        by_zone = {}
        
        for alert in self.alerts:
            level = alert.get('alert_level', 'unknown')
            by_level[level] = by_level.get(level, 0) + 1
            
            vtype = alert.get('violation_type', 'unknown')
            by_type[vtype] = by_type.get(vtype, 0) + 1
            
            zone = alert.get('zone_name', alert.get('zone_id', 'unknown'))
            by_zone[zone] = by_zone.get(zone, 0) + 1
        
        return {
            'total': len(self.alerts),
            'by_level': by_level,
            'by_type': by_type,
            'by_zone': by_zone
        }
