"""
ByteTrack: 多目标追踪算法实现
================================================================

【论文背景】
ByteTrack出自论文《ByteTrack: Multi-Object Tracking by Associating 
Every Detection Box》(ECCV 2022)
作者: Yifu Zhang, Peize Sun, Yi Jiang, Dongdong Yu, Fucheng Weng, 
      Yuan Zeng, Jian Ding, Ping Luo

【核心思想】
传统追踪算法只使用高置信度检测框进行匹配，而ByteTrack创新性地
利用所有检测框（包括低置信度的），通过两次匹配策略提高追踪性能。

【算法流程】
1. 将检测结果按置信度分为高分检测和低分检测
2. 第一次匹配：高分检测与现有轨迹匹配
3. 第二次匹配：低分检测与未匹配的轨迹匹配
4. 对于仍未匹配的轨迹，判断是否丢失或移除
5. 对于未匹配的检测，初始化新轨迹

【在校园安防中的应用价值】
1. 持续ID绑定：确保同一人员在监控区域内ID不变
2. 遮挡处理：低分检测二次匹配有效处理遮挡情况
3. 轨迹连续性：为越界判定提供连续的运动轨迹

【性能优势】
- MOT17数据集上MOTA达到80.3%
- 处理速度约30FPS，满足实时性要求
- 无需外观特征，仅依赖运动信息

作者: 毕业设计项目组
日期: 2024
"""

import numpy as np
from typing import List, Tuple, Optional, Dict
from .strack import STrack
from .matching import iou_distance, linear_assignment


class ByteTrack:
    """
    ByteTrack多目标追踪器
    
    【类功能】
    实现ByteTrack算法的核心追踪逻辑，将每帧的检测结果转换为
    带有唯一ID的轨迹序列。
    
    【核心算法】
    两阶段匹配策略：
    ┌─────────────────────────────────────────────────────────────┐
    │                      检测结果 D                             │
    │         ┌──────────────┬──────────────────────┐             │
    │         │ 高分检测 Dh  │     低分检测 Dl      │             │
    │         │ (score≥τ)   │   (τ_l≤score<τ)      │             │
    │         └──────┬───────┴──────────┬───────────┘             │
    │                │                  │                         │
    │                ▼                  │                         │
    │    ┌───────────────────────┐      │                         │
    │    │ 第一次匹配: Dh ↔ T    │      │                         │
    │    │ (IoU距离 + 匈牙利)    │      │                         │
    │    └───────────┬───────────┘      │                         │
    │                │                  │                         │
    │     ┌──────────┴──────────┐       │                         │
    │     │ 匹配成功的轨迹 Tm   │       │                         │
    │     │ 未匹配轨迹 Tun      │       │                         │
    │     │ 未匹配检测 Dun      │       │                         │
    │     └──────────┬──────────┘       │                         │
    │                │                  │                         │
    │                ▼                  ▼                         │
    │    ┌───────────────────────────────────────┐                │
    │    │ 第二次匹配: Dl ↔ Tun                  │                │
    │    │ (利用低分检测挽救被遮挡的轨迹)         │                │
    │    └───────────────────┬───────────────────┘                │
    │                        │                                    │
    │         ┌──────────────┼──────────────┐                     │
    │         ▼              ▼              ▼                     │
    │    ┌─────────┐   ┌──────────┐   ┌──────────┐                │
    │    │ 更新Tm  │   │ 丢失/移除│   │ 新轨迹   │                │
    │    │ (卡尔曼)│   │ Tun      │   │ Dun      │                │
    │    └─────────┘   └──────────┘   └──────────┘                │
    └─────────────────────────────────────────────────────────────┘
    
    【参数说明】
    track_thresh: 高分检测阈值，默认0.5
                  置信度>=此值的检测参与第一次匹配
    track_buffer: 轨迹缓冲帧数，默认30
                  轨迹丢失后保留的最大帧数
    match_thresh: IoU匹配阈值，默认0.8
                  IoU>=此值认为匹配成功
    frame_rate: 视频帧率，默认30
                  用于计算轨迹丢失时间
    
    【使用示例】
    >>> tracker = ByteTrack(track_thresh=0.5)
    >>> detections = np.array([[x1,y1,x2,y2,score,class_id], ...])
    >>> tracks = tracker.update(detections)
    >>> for track in tracks:
    ...     print(f"ID: {track['track_id']}, bbox: {track['bbox']}")
    """
    
    def __init__(
        self,
        track_thresh: float = 0.5,
        track_buffer: int = 30,
        match_thresh: float = 0.8,
        frame_rate: int = 30
    ):
        """
        初始化ByteTrack追踪器
        
        【参数】
        track_thresh: 高分检测阈值
        track_buffer: 轨迹缓冲帧数
        match_thresh: IoU匹配阈值
        frame_rate: 视频帧率
        """
        # 追踪参数
        self.track_thresh = track_thresh      # 高分检测阈值
        self.track_buffer = track_buffer      # 轨迹缓冲帧数
        self.match_thresh = match_thresh      # IoU匹配阈值
        self.frame_rate = frame_rate          # 视频帧率
        
        # 计算最大丢失帧数
        # 根据帧率调整，确保丢失时间与实际时间对应
        # 例如：30fps下buffer=30帧，对应1秒
        self.max_time_lost = int(frame_rate / 30.0 * track_buffer)
        
        # 轨迹状态列表
        self.tracked_tracks: List[STrack] = []   # 正在追踪的轨迹
        self.lost_tracks: List[STrack] = []      # 丢失的轨迹
        self.removed_tracks: List[STrack] = []   # 已移除的轨迹
        
        # 帧计数器
        self.frame_id = 0
        
        # 重置轨迹ID计数器
        STrack.reset_count()
    
    def update(self, detections: np.ndarray) -> List[Dict]:
        """
        更新追踪状态（核心方法）
        
        【功能说明】
        对每帧的检测结果进行处理，输出当前帧的追踪结果。
        这是ByteTrack算法的核心实现。
        
        【输入】
        detections: 检测结果数组，形状为 (N, 6)
                    每行格式: [x1, y1, x2, y2, score, class_id]
                    - x1, y1: 边界框左上角坐标
                    - x2, y2: 边界框右下角坐标
                    - score: 检测置信度
                    - class_id: 类别ID（人员为0）
        
        【输出】
        追踪结果列表，每个元素为字典，包含:
        - track_id: 轨迹唯一ID
        - bbox: 边界框 [x1, y1, x2, y2]
        - tlwh: 边界框 [x, y, w, h]
        - score: 置信度
        - center: 中心点坐标 [cx, cy]
        - age: 轨迹年龄（帧数）
        - hit_streak: 连续命中次数
        
        【算法流程】
        1. 预处理检测结果
        2. 预测所有轨迹的下一帧位置（卡尔曼滤波）
        3. 第一次匹配：高分检测 ↔ 现有轨迹
        4. 第二次匹配：低分检测 ↔ 未匹配轨迹
        5. 处理仍未匹配的轨迹（标记丢失或移除）
        6. 初始化新轨迹
        7. 返回当前活跃的追踪结果
        """
        # 帧计数器递增
        self.frame_id += 1
        
        # 处理空检测情况
        if detections.size == 0:
            detections = np.empty((0, 6))
        
        # 确保检测数组为float32类型
        detections = np.asarray(detections, dtype=np.float32)
        
        # 解析检测结果
        if detections.shape[0] > 0:
            bboxes = detections[:, :4]      # 边界框坐标
            scores = detections[:, 4]        # 置信度
            # 类别ID，如果没有则默认为0
            classes = detections[:, 5] if detections.shape[1] > 5 else np.zeros(len(detections))
        else:
            bboxes = np.empty((0, 4))
            scores = np.empty(0)
            classes = np.empty(0)
        
        # ==================== 步骤1: 分离高分和低分检测 ====================
        # 高分检测：置信度 >= track_thresh
        # 低分检测：置信度 < track_thresh 但 >= 最低阈值
        high_detections = []
        low_detections = []
        
        for i, (bbox, score, cls) in enumerate(zip(bboxes, scores, classes)):
            det = {
                'bbox': bbox,
                'score': score,
                'class_id': cls,
                'index': i
            }
            if score >= self.track_thresh:
                high_detections.append(det)
            else:
                low_detections.append(det)
        
        # ==================== 步骤2: 预测轨迹位置 ====================
        # 使用卡尔曼滤波预测每个轨迹在当前帧的位置
        for track in self.tracked_tracks:
            track.predict()
        
        for track in self.lost_tracks:
            track.predict()
        
        # ==================== 步骤3: 第一次匹配 ====================
        # 高分检测与正在追踪的轨迹匹配
        
        # 设置低分检测的最低阈值
        second_thresh = 0.1
        remaining_low_detections = []
        
        # 过滤极低置信度的检测
        for det in low_detections:
            if det['score'] >= second_thresh:
                remaining_low_detections.append(det)
        
        # 执行第一次匹配
        if len(self.tracked_tracks) > 0 and len(high_detections) > 0:
            # 计算IoU距离矩阵
            cost_matrix = iou_distance(self.tracked_tracks, high_detections)
            
            # 使用匈牙利算法进行匹配
            matches, unmatched_tracks, unmatched_dets = linear_assignment(
                cost_matrix, 1 - self.match_thresh
            )
            
            # 更新匹配成功的轨迹
            for track_idx, det_idx in matches:
                track = self.tracked_tracks[track_idx]
                det = high_detections[det_idx]
                track.update(det['bbox'], det['score'])
            
            # 获取未匹配的轨迹和检测
            unmatched_tracks_list = [self.tracked_tracks[i] for i in unmatched_tracks]
            unmatched_dets_list = [high_detections[i] for i in unmatched_dets]
        else:
            unmatched_tracks_list = self.tracked_tracks.copy()
            unmatched_dets_list = high_detections.copy()
        
        # ==================== 步骤4: 第二次匹配 ====================
        # 低分检测与未匹配的轨迹匹配
        # 这是ByteTrack的核心创新：利用低分检测挽救被遮挡的轨迹
        
        if len(unmatched_tracks_list) > 0 and len(remaining_low_detections) > 0:
            # 计算IoU距离矩阵
            cost_matrix = iou_distance(unmatched_tracks_list, remaining_low_detections)
            
            # 执行匹配
            matches, still_unmatched_tracks, still_unmatched_dets = linear_assignment(
                cost_matrix, 1 - self.match_thresh
            )
            
            # 更新匹配成功的轨迹
            for track_idx, det_idx in matches:
                track = unmatched_tracks_list[track_idx]
                det = remaining_low_detections[det_idx]
                track.update(det['bbox'], det['score'])
            
            # 更新未匹配轨迹列表
            unmatched_tracks_list = [unmatched_tracks_list[i] for i in still_unmatched_tracks]
        else:
            still_unmatched_dets = list(range(len(remaining_low_detections)))
        
        # ==================== 步骤5: 处理未匹配的轨迹 ====================
        # 判断轨迹是丢失还是移除
        for track in unmatched_tracks_list:
            if track.age > self.max_time_lost:
                # 超过最大丢失帧数，标记为移除
                track.mark_removed()
                self.removed_tracks.append(track)
            else:
                # 未超过，标记为丢失
                track.mark_lost()
                if track not in self.lost_tracks:
                    self.lost_tracks.append(track)
        
        # ==================== 步骤6: 初始化新轨迹 ====================
        # 为未匹配的检测创建新轨迹
        all_unmatched_dets = unmatched_dets_list + [
            remaining_low_detections[i] for i in still_unmatched_dets
        ]
        
        for det in all_unmatched_dets:
            new_track = STrack(det['bbox'], det['score'])
            new_track.mark_tracked()
            new_track.is_activated = True
            self.tracked_tracks.append(new_track)
        
        # ==================== 步骤7: 更新轨迹状态 ====================
        # 清理已移除的轨迹，保留正在追踪的轨迹
        self.tracked_tracks = [t for t in self.tracked_tracks if t.is_tracked]
        
        # 处理重新激活的轨迹
        reactivated = []
        for track in self.lost_tracks[:]:
            if track.is_tracked:
                reactivated.append(track)
                self.lost_tracks.remove(track)
        
        self.tracked_tracks.extend(reactivated)
        
        # 清理过期的丢失轨迹
        self.lost_tracks = [
            t for t in self.lost_tracks 
            if t.is_lost and t.age <= self.max_time_lost
        ]
        
        # ==================== 步骤8: 生成输出结果 ====================
        # 返回当前活跃的追踪结果
        results = []
        for track in self.tracked_tracks:
            # 只返回连续命中>=1次的轨迹（过滤噪声）
            if track.is_tracked and track.hit_streak >= 1:
                results.append({
                    'track_id': track.track_id,
                    'bbox': track.tlbr.tolist(),
                    'tlwh': track.tlwh.tolist(),
                    'score': float(track.score),
                    'center': track.center.tolist(),
                    'age': track.age,
                    'hit_streak': track.hit_streak
                })
        
        return results
    
    def get_all_tracks(self) -> List[Dict]:
        """
        获取所有活跃轨迹信息
        
        【返回】
        所有正在追踪的轨迹列表，包含状态信息
        """
        results = []
        for track in self.tracked_tracks:
            results.append({
                'track_id': track.track_id,
                'bbox': track.tlbr.tolist(),
                'score': float(track.score),
                'center': track.center.tolist(),
                'state': track.state.name
            })
        return results
    
    def reset(self):
        """
        重置追踪器状态
        
        清空所有轨迹，重置帧计数器，用于开始新的视频序列
        """
        self.tracked_tracks = []
        self.lost_tracks = []
        self.removed_tracks = []
        self.frame_id = 0
        STrack.reset_count()
    
    def get_track_history(self, track_id: int, max_len: int = 30) -> List[List[float]]:
        """
        获取指定轨迹的历史位置
        
        【参数】
        track_id: 轨迹ID
        max_len: 最大历史长度
        
        【返回】
        历史中心点列表 [[x, y], ...]
        """
        for track in self.tracked_tracks:
            if track.track_id == track_id:
                return [track.center.tolist()]
        return []
