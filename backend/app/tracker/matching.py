import numpy as np
from scipy.optimize import linear_sum_assignment
from typing import List, Tuple, Optional


def iou_distance(atracks: List, btracks: List) -> np.ndarray:
    """
    计算两组轨迹之间的IoU距离矩阵
    
    Args:
        atracks: 第一组轨迹列表（STrack对象列表）
        btracks: 第二组轨迹列表（字典列表或STrack对象列表）
        
    Returns:
        距离矩阵，shape为 (len(atracks), len(btracks))
    """
    if len(atracks) == 0 or len(btracks) == 0:
        return np.empty((len(atracks), len(btracks)))
    
    atlbrs = np.array([track.tlbr for track in atracks])
    
    if len(btracks) > 0 and isinstance(btracks[0], dict):
        btlbrs = np.array([det['bbox'] for det in btracks])
    else:
        btlbrs = np.array([track.tlbr for track in btracks])
    
    ious = compute_iou_matrix(atlbrs, btlbrs)
    
    return 1 - ious


def compute_iou_matrix(boxes1: np.ndarray, boxes2: np.ndarray) -> np.ndarray:
    """
    计算两组边界框之间的IoU矩阵
    
    Args:
        boxes1: 第一组边界框，shape为 (N, 4)
        boxes2: 第二组边界框，shape为 (M, 4)
        
    Returns:
        IoU矩阵，shape为 (N, M)
    """
    n = boxes1.shape[0]
    m = boxes2.shape[0]
    
    boxes1 = boxes1.reshape(n, 1, 4)
    boxes2 = boxes2.reshape(1, m, 4)
    
    xy1 = np.maximum(boxes1[:, :, :2], boxes2[:, :, :2])
    xy2 = np.minimum(boxes1[:, :, 2:], boxes2[:, :, 2:])
    
    wh = np.maximum(xy2 - xy1, 0)
    intersection = wh[:, :, 0] * wh[:, :, 1]
    
    area1 = (boxes1[:, :, 2] - boxes1[:, :, 0]) * (boxes1[:, :, 3] - boxes1[:, :, 1])
    area2 = (boxes2[:, :, 2] - boxes2[:, :, 0]) * (boxes2[:, :, 3] - boxes2[:, :, 1])
    
    union = area1 + area2 - intersection
    
    iou = intersection / (union + 1e-6)
    
    return iou


def cos_distance(atracks: List, btracks: List) -> np.ndarray:
    """
    计算两组轨迹之间的余弦距离矩阵（基于外观特征）
    
    Args:
        atracks: 第一组轨迹列表
        btracks: 第二组轨迹列表
        
    Returns:
        距离矩阵
    """
    if len(atracks) == 0 or len(btracks) == 0:
        return np.empty((len(atracks), len(btracks)))
    
    afeatures = np.array([track.feature for track in atracks])
    bfeatures = np.array([track.feature for track in btracks])
    
    afeatures = afeatures / (np.linalg.norm(afeatures, axis=1, keepdims=True) + 1e-6)
    bfeatures = bfeatures / (np.linalg.norm(bfeatures, axis=1, keepdims=True) + 1e-6)
    
    cos_sim = np.dot(afeatures, bfeatures.T)
    
    return 1 - cos_sim


def linear_assignment(cost_matrix: np.ndarray, thresh: float = 0.5) -> Tuple[List, List, List]:
    """
    使用匈牙利算法进行线性分配
    
    Args:
        cost_matrix: 代价矩阵
        thresh: 匹配阈值
        
    Returns:
        matches: 匹配对列表 [(row, col), ...]
        unmatched_a: 未匹配的行索引
        unmatched_b: 未匹配的列索引
    """
    if cost_matrix.size == 0:
        return [], list(range(cost_matrix.shape[0])), list(range(cost_matrix.shape[1]))
    
    cost_matrix = np.copy(cost_matrix)
    
    row_indices, col_indices = linear_sum_assignment(cost_matrix)
    
    matches = []
    unmatched_a = list(range(cost_matrix.shape[0]))
    unmatched_b = list(range(cost_matrix.shape[1]))
    
    for row, col in zip(row_indices, col_indices):
        if cost_matrix[row, col] <= thresh:
            matches.append((row, col))
            if row in unmatched_a:
                unmatched_a.remove(row)
            if col in unmatched_b:
                unmatched_b.remove(col)
    
    return matches, unmatched_a, unmatched_b


def gate_cost_matrix(
    cost_matrix: np.ndarray,
    tracks: List,
    detections: List,
    track_indices: List[int],
    detection_indices: List[int],
    gated_cost: float = 100.0,
    only_position: bool = False
) -> np.ndarray:
    """
    使用卡尔曼滤波的门限约束对代价矩阵进行门控
    
    Args:
        cost_matrix: 原始代价矩阵
        tracks: 轨迹列表
        detections: 检测列表
        track_indices: 轨迹索引
        detection_indices: 检测索引
        gated_cost: 门控代价
        only_position: 是否仅使用位置信息
        
    Returns:
        门控后的代价矩阵
    """
    gating_dim = 2 if only_position else 4
    gating_threshold = 9.4877 if only_position else 12.5916
    
    cost_matrix = np.copy(cost_matrix)
    
    for row, track_idx in enumerate(track_indices):
        track = tracks[track_idx]
        mean, covariance = track.mean, track.covariance
        
        for col, det_idx in enumerate(detection_indices):
            detection = detections[det_idx]
            projected_mean, projected_cov = track.kf.project(mean, covariance)
            
            diff = detection - projected_mean
            
            if only_position:
                diff = diff[:2]
                projected_cov = projected_cov[:2, :2]
            
            mahalanobis = np.sqrt(np.linalg.multi_dot((diff.T, np.linalg.inv(projected_cov), diff)))
            
            if mahalanobis > gating_threshold:
                cost_matrix[row, col] = gated_cost
    
    return cost_matrix
