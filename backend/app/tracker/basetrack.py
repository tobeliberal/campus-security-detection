import numpy as np
from enum import Enum
from typing import Optional


class TrackState(Enum):
    """轨迹状态枚举"""
    New = 0
    Tracked = 1
    Lost = 2
    Removed = 3


class BaseTrack:
    """
    轨迹基类
    
    提供轨迹的基本属性和方法，包括ID分配、状态管理等。
    """
    
    _count = 0
    
    def __init__(self):
        self.track_id = BaseTrack._get_next_id()
        self.is_activated = False
        self.state = TrackState.New
        self.start_frame = 0
        self.frame_id = 0
        self.end_frame = 0
    
    @classmethod
    def _get_next_id(cls) -> int:
        """获取下一个可用的轨迹ID"""
        cls._count += 1
        return cls._count
    
    @classmethod
    def reset_count(cls):
        """重置ID计数器"""
        cls._count = 0
    
    def mark_lost(self):
        """标记轨迹为丢失状态"""
        self.state = TrackState.Lost
    
    def mark_removed(self):
        """标记轨迹为移除状态"""
        self.state = TrackState.Removed
    
    def mark_tracked(self):
        """标记轨迹为追踪状态"""
        self.state = TrackState.Tracked
    
    @property
    def is_new(self) -> bool:
        return self.state == TrackState.New
    
    @property
    def is_tracked(self) -> bool:
        return self.state == TrackState.Tracked
    
    @property
    def is_lost(self) -> bool:
        return self.state == TrackState.Lost
    
    @property
    def is_removed(self) -> bool:
        return self.state == TrackState.Removed
    
    def __repr__(self) -> str:
        return f"Track_{self.track_id}(state={self.state.name})"
