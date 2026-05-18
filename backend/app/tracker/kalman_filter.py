import numpy as np
from scipy.linalg import inv
from typing import Tuple


class KalmanFilter:
    """
    卡尔曼滤波器
    
    用于目标追踪中的状态估计和预测。
    状态向量: [x, y, a, h, vx, vy, va, vh]
    其中 (x, y) 是边界框中心，a 是宽高比，h 是高度
    
    Args:
        dim_x: 状态向量维度
        dim_z: 观测向量维度
    """
    
    def __init__(self, dim_x: int = 8, dim_z: int = 4):
        self.dim_x = dim_x
        self.dim_z = dim_z
        
        self._init_motion_matrix()
        self._init_update_matrix()
        self._init_covariance()
    
    def _init_motion_matrix(self):
        """初始化状态转移矩阵"""
        self.F = np.eye(self.dim_x)
        for i in range(self.dim_z):
            self.F[i, i + self.dim_z] = 1
    
    def _init_update_matrix(self):
        """初始化观测矩阵"""
        self.H = np.eye(self.dim_z, self.dim_x)
    
    def _init_covariance(self):
        """初始化协方差矩阵"""
        self.Q = np.eye(self.dim_x)
        self.Q[:self.dim_z, :self.dim_z] *= 1.0
        self.Q[self.dim_z:, self.dim_z:] *= 0.01
        
        self.R = np.eye(self.dim_z)
        self.R *= 1.0
        
        self.P = np.eye(self.dim_x)
        self.P *= 10.0
        self.P[self.dim_z:, self.dim_z:] *= 1000.0
    
    def initiate(self, measurement: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        从初始检测框初始化状态
        
        Args:
            measurement: 初始检测框 [x, y, a, h]
            
        Returns:
            mean: 初始状态均值
            covariance: 初始协方差矩阵
        """
        mean = np.zeros(self.dim_x)
        mean[:self.dim_z] = measurement
        
        covariance = np.copy(self.P)
        
        return mean, covariance
    
    def predict(self, mean: np.ndarray, covariance: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        预测下一时刻状态
        
        Args:
            mean: 当前状态均值
            covariance: 当前协方差矩阵
            
        Returns:
            predicted_mean: 预测状态均值
            predicted_covariance: 预测协方差矩阵
        """
        predicted_mean = np.dot(self.F, mean)
        predicted_covariance = np.linalg.multi_dot((self.F, covariance, self.F.T)) + self.Q
        
        return predicted_mean, predicted_covariance
    
    def update(self, mean: np.ndarray, covariance: np.ndarray, measurement: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        使用观测值更新状态
        
        Args:
            mean: 预测状态均值
            covariance: 预测协方差矩阵
            measurement: 观测值
            
        Returns:
            new_mean: 更新后的状态均值
            new_covariance: 更新后的协方差矩阵
        """
        projected_mean = np.dot(self.H, mean)
        projected_cov = np.linalg.multi_dot((self.H, covariance, self.H.T)) + self.R
        
        chol_factor = np.linalg.cholesky(projected_cov)
        kalman_gain = np.linalg.multi_dot((
            covariance,
            self.H.T,
            np.linalg.solve(chol_factor.T, np.linalg.solve(chol_factor, np.eye(self.dim_z)))
        ))
        
        innovation = measurement - projected_mean
        new_mean = mean + np.dot(kalman_gain, innovation)
        new_covariance = covariance - np.linalg.multi_dot((kalman_gain, self.H, covariance))
        
        return new_mean, new_covariance
    
    def project(self, mean: np.ndarray, covariance: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        将状态投影到观测空间
        
        Args:
            mean: 状态均值
            covariance: 协方差矩阵
            
        Returns:
            projected_mean: 投影后的均值
            projected_cov: 投影后的协方差
        """
        projected_mean = np.dot(self.H, mean)
        projected_cov = np.linalg.multi_dot((self.H, covariance, self.H.T)) + self.R
        
        return projected_mean, projected_cov


def xyxy_to_xyah(bbox: np.ndarray) -> np.ndarray:
    """
    将 [x1, y1, x2, y2] 格式转换为 [cx, cy, a, h] 格式
    
    Args:
        bbox: [x1, y1, x2, y2] 格式的边界框
        
    Returns:
        [cx, cy, a, h] 格式的边界框
    """
    x1, y1, x2, y2 = bbox
    w = x2 - x1
    h = y2 - y1
    cx = x1 + w / 2
    cy = y1 + h / 2
    a = w / (h + 1e-6)
    return np.array([cx, cy, a, h])


def xyah_to_xyxy(xyah: np.ndarray) -> np.ndarray:
    """
    将 [cx, cy, a, h] 格式转换为 [x1, y1, x2, y2] 格式
    
    Args:
        xyah: [cx, cy, a, h] 格式的边界框
        
    Returns:
        [x1, y1, x2, y2] 格式的边界框
    """
    cx, cy, a, h = xyah
    w = a * h
    x1 = cx - w / 2
    y1 = cy - h / 2
    x2 = cx + w / 2
    y2 = cy + h / 2
    return np.array([x1, y1, x2, y2])
