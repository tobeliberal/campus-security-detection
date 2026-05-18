import numpy as np
from typing import Optional, Tuple
from .basetrack import BaseTrack, TrackState
from .kalman_filter import KalmanFilter, xyxy_to_xyah, xyah_to_xyxy


class STrack(BaseTrack):
    """
    单目标追踪轨迹类
    
    使用卡尔曼滤波器进行状态估计，支持轨迹的初始化、预测、更新和状态管理。
    
    Args:
        tlbr: 初始边界框 [x1, y1, x2, y2]
        score: 检测置信度
        feature: 外观特征向量（可选）
        buffer_size: 特征缓冲区大小
    """
    
    def __init__(
        self,
        tlbr: np.ndarray,
        score: float,
        feature: Optional[np.ndarray] = None,
        buffer_size: int = 30
    ):
        super().__init__()
        
        self.kf = KalmanFilter()
        
        self._tlbr = np.asarray(tlbr, dtype=np.float32)
        self.score = score
        
        xyah = xyxy_to_xyah(self._tlbr)
        self.mean, self.covariance = self.kf.initiate(xyah)
        
        self.feature = feature
        self.features = []
        if feature is not None:
            self.features.append(feature)
        
        self.buffer_size = buffer_size
        self.tracklet_len = 0
        self.hit_streak = 0
        self.age = 0
    
    @property
    def tlbr(self) -> np.ndarray:
        """获取当前边界框 [x1, y1, x2, y2]"""
        xyah = self.mean[:4].copy()
        xyah[3] = max(xyah[3], 1)
        xyah[2] = max(xyah[2], 0.1)
        return xyah_to_xyxy(xyah)
    
    @property
    def tlwh(self) -> np.ndarray:
        """获取边界框 [x, y, w, h] 格式"""
        ret = self.tlbr.copy()
        ret[2:] -= ret[:2]
        return ret
    
    @property
    def center(self) -> np.ndarray:
        """获取边界框中心点"""
        tlbr = self.tlbr
        return np.array([
            (tlbr[0] + tlbr[2]) / 2,
            (tlbr[1] + tlbr[3]) / 2
        ])
    
    def predict(self) -> np.ndarray:
        """
        预测下一时刻状态
        
        Returns:
            预测的边界框
        """
        self.mean, self.covariance = self.kf.predict(self.mean, self.covariance)
        self.age += 1
        
        if self.age > 0:
            self.hit_streak = 0
        
        return self.tlbr
    
    def update(self, detection: np.ndarray, score: float, feature: Optional[np.ndarray] = None):
        """
        使用检测结果更新轨迹状态
        
        Args:
            detection: 检测边界框 [x1, y1, x2, y2]
            score: 检测置信度
            feature: 外观特征向量
        """
        self.hit_streak += 1
        self.tracklet_len += 1
        
        xyah = xyxy_to_xyah(detection)
        self.mean, self.covariance = self.kf.update(self.mean, self.covariance, xyah)
        
        self.score = score
        
        if feature is not None:
            self.features.append(feature)
            if len(self.features) > self.buffer_size:
                self.features.pop(0)
            
            self.feature = np.mean(self.features, axis=0)
    
    def mark_lost(self):
        """标记轨迹为丢失状态"""
        super().mark_lost()
        self.hit_streak = 0
    
    def re_activate(self, detection: np.ndarray, score: float, feature: Optional[np.ndarray] = None, new_id: bool = False):
        """
        重新激活丢失的轨迹
        
        Args:
            detection: 检测边界框
            score: 检测置信度
            feature: 外观特征向量
            new_id: 是否分配新ID
        """
        xyah = xyxy_to_xyah(detection)
        self.mean, self.covariance = self.kf.update(self.mean, self.covariance, xyah)
        
        self.score = score
        self.tracklet_len = 0
        self.hit_streak = 0
        self.age = 0
        
        if new_id:
            self.track_id = BaseTrack._get_next_id()
        
        if feature is not None:
            self.features = [feature]
            self.feature = feature
        
        self.state = TrackState.Tracked
        self.is_activated = True
    
    @staticmethod
    def tlbr_to_xyah(tlbr: np.ndarray) -> np.ndarray:
        """将 [x1, y1, x2, y2] 转换为 [cx, cy, a, h]"""
        return xyxy_to_xyah(tlbr)
    
    @staticmethod
    def xyah_to_tlbr(xyah: np.ndarray) -> np.ndarray:
        """将 [cx, cy, a, h] 转换为 [x1, y1, x2, y2]"""
        return xyah_to_xyxy(xyah)
    
    def __repr__(self) -> str:
        return f"STrack_{self.track_id}(score={self.score:.2f}, state={self.state.name}, age={self.age})"
