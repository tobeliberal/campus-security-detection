"""
越界规则引擎 - 优化版
======================
优化内容：
1. 支持归一化坐标：处理0-1之间的坐标
2. 自适应缩放：根据视频帧尺寸自动映射
3. 鲁棒性判定：使用buffer防止目标抖动导致频繁报警
"""

from shapely.geometry import Polygon, Point, LineString
from shapely.ops import unary_union
from typing import List, Dict, Optional, Tuple
import numpy as np
import json
import os
from pathlib import Path


class AlertZone:
    """
    警戒区域类 - 优化版
    
    新增功能：
    1. 支持归一化坐标存储
    2. 支持自适应缩放
    3. 鲁棒性判定（buffer）
    """
    
    def __init__(
        self,
        zone_id: str,
        points: List[List[float]],
        zone_type: str = "polygon",
        name: str = "",
        description: str = "",
        alert_level: str = "warning",
        is_normalized: bool = False
    ):
        """
        初始化警戒区域
        
        Args:
            zone_id: 区域唯一ID
            points: 顶点坐标列表
            zone_type: 区域类型 (polygon/line)
            name: 区域名称
            description: 区域描述
            alert_level: 告警级别
            is_normalized: 坐标是否为归一化坐标(0-1)
        """
        self.zone_id = zone_id
        self.points = points
        self.zone_type = zone_type
        self.name = name
        self.description = description
        self.alert_level = alert_level
        self.is_normalized = is_normalized
        
        self.geometry = None
        self.buffered_geometry = None
        self._buffer_distance = 0.01
        
        self._init_geometry()
    
    def _init_geometry(self, frame_width: int = 1920, frame_height: int = 1080):
        """
        初始化Shapely几何对象
        
        Args:
            frame_width: 视频帧宽度（用于坐标反归一化）
            frame_height: 视频帧高度
        """
        if not self.points:
            self.geometry = None
            self.buffered_geometry = None
            return
        
        actual_points = self.points
        
        if self.is_normalized:
            actual_points = [
                [p[0] * frame_width, p[1] * frame_height]
                for p in self.points
            ]
        
        if self.zone_type == "polygon" and len(actual_points) >= 3:
            self.geometry = Polygon(actual_points)
            self.buffered_geometry = self.geometry.buffer(self._buffer_distance * min(frame_width, frame_height))
            
        elif self.zone_type == "line" and len(actual_points) >= 2:
            self.geometry = LineString(actual_points)
            self.buffered_geometry = self.geometry.buffer(self._buffer_distance * min(frame_width, frame_height))
        else:
            self.geometry = None
            self.buffered_geometry = None
    
    def update_scale(self, frame_width: int, frame_height: int):
        """
        更新缩放比例
        
        当视频帧尺寸变化时调用，重新计算几何对象
        
        Args:
            frame_width: 视频帧宽度
            frame_height: 视频帧高度
        """
        self._init_geometry(frame_width, frame_height)
    
    def contains(
        self, 
        point: Tuple[float, float],
        use_buffer: bool = True,
        is_point_normalized: bool = False,
        frame_width: int = 1920,
        frame_height: int = 1080
    ) -> bool:
        """
        判断点是否在警戒区域内 - 优化版
        
        Args:
            point: 待判断的点坐标
            use_buffer: 是否使用缓冲带（鲁棒性判定）
            is_point_normalized: 输入点坐标是否为归一化坐标
            frame_width: 视频帧宽度
            frame_height: 视频帧高度
            
        Returns:
            bool: 是否在区域内
        """
        if self.geometry is None:
            return False
        
        x, y = point
        if is_point_normalized:
            x = x * frame_width
            y = y * frame_height
        
        p = Point(x, y)
        
        geometry_to_use = self.buffered_geometry if use_buffer else self.geometry
        
        if self.zone_type == "polygon":
            return geometry_to_use.contains(p) or geometry_to_use.touches(p)
        elif self.zone_type == "line":
            return geometry_to_use.distance(p) < 5
        
        return False
    
    def crosses(
        self, 
        line_points: List[Tuple[float, float]],
        is_normalized: bool = False,
        frame_width: int = 1920,
        frame_height: int = 1080
    ) -> bool:
        """
        判断轨迹线是否穿越警戒边界 - 优化版
        
        Args:
            line_points: 目标轨迹点列表
            is_normalized: 轨迹点是否为归一化坐标
            frame_width: 视频帧宽度
            frame_height: 视频帧高度
            
        Returns:
            bool: 是否穿越
        """
        if self.geometry is None or len(line_points) < 2:
            return False
        
        actual_points = line_points
        if is_normalized:
            actual_points = [
                (p[0] * frame_width, p[1] * frame_height)
                for p in line_points
            ]
        
        trajectory = LineString(actual_points)
        
        if self.zone_type == "polygon":
            return self.buffered_geometry.intersects(trajectory)
        elif self.zone_type == "line":
            return self.buffered_geometry.crosses(trajectory) or self.buffered_geometry.distance(trajectory) < 3
        
        return False
    
    def to_dict(self) -> Dict:
        """转换为字典格式"""
        return {
            'zone_id': self.zone_id,
            'points': self.points,
            'zone_type': self.zone_type,
            'name': self.name,
            'description': self.description,
            'alert_level': self.alert_level,
            'is_normalized': self.is_normalized
        }
    
    @classmethod
    def from_dict(cls, data: Dict) -> 'AlertZone':
        """从字典创建实例"""
        return cls(
            zone_id=data['zone_id'],
            points=data['points'],
            zone_type=data.get('zone_type', 'polygon'),
            name=data.get('name', ''),
            description=data.get('description', ''),
            alert_level=data.get('alert_level', 'warning'),
            is_normalized=data.get('is_normalized', True)
        )


class RuleEngine:
    """
    规则引擎类 - 优化版
    
    新增功能：
    1. 支持归一化坐标判定
    2. 自适应缩放
    3. 配置热重载
    4. 鲁棒性判定
    """
    
    def __init__(self, config_path: Optional[str] = None):
        """
        初始化规则引擎
        
        Args:
            config_path: 配置文件路径
        """
        self.zones: Dict[str, AlertZone] = {}
        if config_path and not os.path.isabs(config_path):
            base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            self.config_path = os.path.join(base_dir, config_path)
        else:
            self.config_path = config_path or os.path.join(
                os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                "data", "zones_config.json"
            )
        
        self.track_history: Dict[int, List[Tuple[float, float]]] = {}
        self.max_history_length = 30
        
        self.violation_records: Dict[int, Dict] = {}
        
        self.frame_width = 1920
        self.frame_height = 1080
        
        self._config_modified_time = 0
        
        if Path(self.config_path).exists():
            self.load_config()
    
    def set_frame_size(self, width: int, height: int):
        """
        设置视频帧尺寸
        
        当视频源分辨率变化时调用，更新所有区域的缩放
        
        Args:
            width: 帧宽度
            height: 帧高度
        """
        self.frame_width = width
        self.frame_height = height
        
        for zone in self.zones.values():
            zone.update_scale(width, height)
        
        print(f"[规则引擎] 帧尺寸更新: {width}x{height}")
    
    def add_zone(self, zone: AlertZone):
        """
        添加警戒区域
        
        Args:
            zone: AlertZone实例
        """
        zone.update_scale(self.frame_width, self.frame_height)
        self.zones[zone.zone_id] = zone
    
    def remove_zone(self, zone_id: str) -> bool:
        """移除警戒区域"""
        if zone_id in self.zones:
            del self.zones[zone_id]
            # 清除该区域相关的违规记录
            keys_to_remove = [k for k in self.violation_records if k.endswith(f"_{zone_id}")]
            for key in keys_to_remove:
                del self.violation_records[key]
            print(f"[规则引擎] 已删除警戒区域: {zone_id}，清除违规记录: {len(keys_to_remove)}条")
            return True
        return False
    
    def update_zone(self, zone_id: str, points: List[List[float]], **kwargs) -> bool:
        """更新警戒区域"""
        if zone_id in self.zones:
            zone = self.zones[zone_id]
            zone.points = points
            zone.is_normalized = kwargs.get('is_normalized', zone.is_normalized)
            zone._init_geometry(self.frame_width, self.frame_height)
            
            for key, value in kwargs.items():
                if hasattr(zone, key) and key not in ['points', 'is_normalized']:
                    setattr(zone, key, value)
            return True
        return False
    
    def get_zone(self, zone_id: str) -> Optional[AlertZone]:
        """获取指定警戒区域"""
        return self.zones.get(zone_id)
    
    def get_all_zones(self) -> List[Dict]:
        """获取所有警戒区域的字典列表"""
        return [zone.to_dict() for zone in self.zones.values()]
    
    def update_track_position(
        self, 
        track_id: int, 
        center: Tuple[float, float],
        is_normalized: bool = False
    ):
        """
        更新目标轨迹位置历史
        
        Args:
            track_id: 目标ID
            center: 目标中心点坐标
            is_normalized: 坐标是否为归一化坐标
        """
        if track_id not in self.track_history:
            self.track_history[track_id] = []
        
        self.track_history[track_id].append(center)
        
        if len(self.track_history[track_id]) > self.max_history_length:
            self.track_history[track_id].pop(0)
    
    def check_violation(
        self,
        track_id: int,
        center: Tuple[float, float],
        bbox: List[float],
        is_normalized: bool = False,
        use_bottom_center: bool = True,
        frame_width: int = None,
        frame_height: int = None
    ) -> List[Dict]:
        """
        检查目标是否越界 - 优化版
        
        Args:
            track_id: 目标ID
            center: 目标中心点坐标（或底边中点）
            bbox: 目标边界框 [x1, y1, x2, y2]
            is_normalized: 坐标是否为归一化坐标(0-1)
            use_bottom_center: 是否使用底边中点判定
            frame_width: 视频帧宽度（可选，用于动态更新）
            frame_height: 视频帧高度（可选，用于动态更新）
            
        Returns:
            违规记录列表
        """
        if frame_width and frame_height:
            if frame_width != self.frame_width or frame_height != self.frame_height:
                self.set_frame_size(frame_width, frame_height)
        
        violations = []
        
        self.update_track_position(track_id, center, is_normalized)
        
        for zone_id, zone in self.zones.items():
            is_violation = False
            violation_type = ""
            
            if zone.zone_type == "polygon":
                if zone.contains(
                    center, 
                    use_buffer=True,
                    is_point_normalized=is_normalized,
                    frame_width=self.frame_width,
                    frame_height=self.frame_height
                ):
                    is_violation = True
                    violation_type = "intrusion"
            
            elif zone.zone_type == "line":
                history = self.track_history.get(track_id, [])
                if len(history) >= 2:
                    if zone.crosses(
                        history,
                        is_normalized=is_normalized,
                        frame_width=self.frame_width,
                        frame_height=self.frame_height
                    ):
                        is_violation = True
                        violation_type = "crossing"
            
            if is_violation:
                violation_key = f"{track_id}_{zone_id}"
                
                if violation_key not in self.violation_records:
                    violation_record = {
                        'track_id': track_id,
                        'zone_id': zone_id,
                        'zone_name': zone.name,
                        'violation_type': violation_type,
                        'alert_level': zone.alert_level,
                        'center': center,
                        'bbox': bbox,
                        'is_normalized': is_normalized,
                        'first_violation_time': None,
                        'last_violation_time': None,
                        'count': 0
                    }
                    self.violation_records[violation_key] = violation_record
                    violations.append(violation_record)
                
                self.violation_records[violation_key]['count'] += 1
                self.violation_records[violation_key]['last_violation_time'] = None
        
        return violations
    
    def clear_track(self, track_id: int):
        """清除指定目标的追踪历史"""
        if track_id in self.track_history:
            del self.track_history[track_id]
        
        keys_to_remove = [k for k in self.violation_records if k.startswith(f"{track_id}_")]
        for key in keys_to_remove:
            del self.violation_records[key]
    
    def clear_all_tracks(self):
        """清除所有追踪历史"""
        self.track_history.clear()
        self.violation_records.clear()
    
    def get_active_violations(self) -> List[Dict]:
        """获取当前活跃的违规记录"""
        return list(self.violation_records.values())
    
    def reload_config_if_changed(self) -> bool:
        """
        检查配置文件是否修改，如果修改则重新加载
        
        Returns:
            bool: 是否重新加载了配置
        """
        if not Path(self.config_path).exists():
            return False
        
        try:
            current_mtime = Path(self.config_path).stat().st_mtime
            
            if current_mtime > self._config_modified_time:
                self.load_config()
                self._config_modified_time = current_mtime
                print("[规则引擎] 配置已热重载")
                return True
        except Exception as e:
            print(f"[规则引擎] 检查配置失败: {e}")
        
        return False
    
    def save_config(self):
        """保存配置到文件"""
        config = {
            'zones': [zone.to_dict() for zone in self.zones.values()],
            'frame_size': {
                'width': self.frame_width,
                'height': self.frame_height
            }
        }
        
        Path(self.config_path).parent.mkdir(parents=True, exist_ok=True)
        
        with open(self.config_path, 'w', encoding='utf-8') as f:
            json.dump(config, f, ensure_ascii=False, indent=2)
        
        self._config_modified_time = Path(self.config_path).stat().st_mtime
    
    def load_config(self):
        """从文件加载配置"""
        try:
            with open(self.config_path, 'r', encoding='utf-8') as f:
                config = json.load(f)
            
            self.zones.clear()
            
            if 'frame_size' in config:
                self.frame_width = config['frame_size'].get('width', 1920)
                self.frame_height = config['frame_size'].get('height', 1080)
            
            for zone_data in config.get('zones', []):
                zone = AlertZone.from_dict(zone_data)
                zone.update_scale(self.frame_width, self.frame_height)
                self.zones[zone.zone_id] = zone
            
            self._config_modified_time = Path(self.config_path).stat().st_mtime
            print(f"[规则引擎] 加载了 {len(self.zones)} 个警戒区域")
            
        except Exception as e:
            print(f"[规则引擎] 加载配置失败: {e}")
    
    def set_config_path(self, path: str):
        """设置配置文件路径"""
        self.config_path = path
        if Path(path).exists():
            self.load_config()
