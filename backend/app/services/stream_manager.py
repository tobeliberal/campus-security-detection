"""
视频流管理器 - 优化版
======================
优化内容：
1. 过滤无效检测：跳过宽高<5的检测框，排除(0,0)附近的鬼影
2. 坐标归一化：推送WebSocket时使用相对坐标(0.0-1.0)
3. 底边中点判定：传给rule_engine的坐标改为检测框底边中点
"""

import cv2
import numpy as np
import asyncio
import json
import base64
import random
import os
import math
from datetime import datetime
from typing import Optional, List, Dict, Callable, Tuple
from pathlib import Path
import threading
import time

from ..config import settings
from .fight_detection import FightDetector, FightDetectionConfig


class StreamManager:
    """视频流管理器"""
    
    _instance = None
    _event_loop = None
    
    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(
        self,
        source: str = "0",
        model_path: Optional[str] = None,
        conf_threshold: float = 0.5,
        iou_threshold: float = 0.45
    ):
        if hasattr(self, '_initialized') and self._initialized:
            return
            
        self.source = source
        self.model_path = model_path or settings.MODEL_PATH
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        
        self.cap: Optional[cv2.VideoCapture] = None
        self.model = None
        
        self.is_running = False
        self.is_paused = False
        self.demo_mode = True
        self.source_type = "demo"
        self.total_frames = 0
        
        self.frame_width = 1920
        self.frame_height = 1080
        self.fps = 25
        
        self.current_frame: Optional[np.ndarray] = None
        self.current_detections: List[Dict] = []
        self.current_tracks: List[Dict] = []
        
        self.websocket_clients: List = []
        self._ws_lock = threading.Lock()
        
        self.on_violation_callback: Optional[Callable] = None
        self.on_frame_callback: Optional[Callable] = None
        
        self.frame_count = 0
        self.start_time = None
        
        self._demo_objects = []
        self._demo_time = 0
        self._process_thread = None
        self._initialized = True
        
        self.MIN_BOX_SIZE = 10
        self.GHOST_THRESHOLD = 15
        self.EDGE_THRESHOLD = 0.05
        self.EDGE_CONF_BOOST = 0.1
        
        self.fight_detector = FightDetector(FightDetectionConfig(
            enabled=settings.FIGHT_DETECTION_ENABLED,
            hand_face_distance_threshold=settings.FIGHT_HAND_FACE_THRESHOLD,
            keypoint_confidence_threshold=settings.FIGHT_KEYPOINT_CONFIDENCE,
            max_person_distance_ratio=settings.FIGHT_MAX_PERSON_DISTANCE,
            min_continuous_frames=settings.FIGHT_MIN_CONTINUOUS_FRAMES,
            alert_cooldown_frames=settings.FIGHT_ALERT_COOLDOWN_FRAMES,
            low_alert_frames=settings.FIGHT_LOW_ALERT_FRAMES,
            medium_alert_frames=settings.FIGHT_MEDIUM_ALERT_FRAMES,
            high_alert_frames=settings.FIGHT_HIGH_ALERT_FRAMES
        ))
        self.current_poses: List[Dict] = []
        self.current_fight_results: List[Dict] = []
        
        self._prev_tracks: List[Dict] = []
        self._next_det_track_id = 1000
        
    @classmethod
    def set_event_loop(cls, loop):
        """设置事件循环引用"""
        cls._event_loop = loop
        
    def _init_model(self):
        try:
            from ultralytics import YOLO
            
            base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            
            search_paths = [
                os.path.join(base_dir, "weights", "yolov8n_cbam.pt"),
                os.path.join(base_dir, "weights", "yolov8n.pt"),
                os.path.join(base_dir, "yolov8n.pt"),
                os.path.abspath(self.model_path) if not os.path.isabs(self.model_path) else self.model_path,
            ]
            
            model_loaded = False
            for path in search_paths:
                if os.path.exists(path):
                    self.model = YOLO(str(path))
                    print(f"模型加载成功: {path}")
                    model_loaded = True
                    break
            
            if not model_loaded:
                print("[信息] 本地未找到模型文件，尝试自动下载 yolov8n.pt...")
                try:
                    self.model = YOLO("yolov8n.pt")
                    print("模型自动下载并加载成功: yolov8n.pt")
                    model_loaded = True
                except Exception as dl_err:
                    print(f"[警告] 自动下载模型失败: {dl_err}")
            
            if not model_loaded:
                print(f"[警告] 未找到模型文件，已搜索路径: {search_paths}")
                print("[警告] 将使用演示模式，无法进行实际检测")
        except Exception as e:
            print(f"模型加载失败: {e}")
        
        if settings.FIGHT_DETECTION_ENABLED:
            self.fight_detector.init_pose_model(settings.FIGHT_MODEL_PATH)
    
    def connect(self) -> bool:
        """连接视频源"""
        if self.source == "demo":
            print("使用演示模式")
            self.demo_mode = True
            self.source_type = "demo"
            return True
        
        try:
            if self.source.isdigit() or self.source == "0":
                self.cap = cv2.VideoCapture(int(self.source))
                self.source_type = "camera"
            else:
                abs_source = os.path.abspath(self.source) if not os.path.isabs(self.source) else self.source
                print(f"[视频源] 尝试打开: {abs_source}")
                if not os.path.exists(abs_source):
                    print(f"[视频源] 文件不存在: {abs_source}")
                    self.demo_mode = True
                    self.source_type = "demo"
                    return False
                self.cap = cv2.VideoCapture(abs_source)
                self.source_type = "video"
            
            if not self.cap.isOpened():
                print(f"无法打开视频源: {self.source}")
                self.demo_mode = True
                self.source_type = "demo"
                return False
            
            self.frame_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            self.frame_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            self.fps = int(self.cap.get(cv2.CAP_PROP_FPS)) or 25
            self.demo_mode = False
            
            total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
            self.total_frames = total_frames if total_frames > 0 else 0
            
            print(f"视频源连接成功: {self.source}")
            print(f"分辨率: {self.frame_width}x{self.frame_height}, FPS: {self.fps}, 总帧数: {self.total_frames}")
            return True
            
        except Exception as e:
            print(f"视频源连接错误: {e}")
            self.demo_mode = True
            self.source_type = "demo"
            return False
    
    def disconnect(self):
        """断开视频源连接"""
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        print("视频源已断开")
    
    def start(self):
        """开始处理视频流"""
        if self.is_running:
            print("视频流已在运行中")
            return True
        
        if not self.connect():
            if self.source != "demo":
                print(f"[启动失败] 无法打开视频源: {self.source}")
                return False
            return False
        
        self._init_model()
        
        self.is_running = True
        self.is_paused = False
        self.start_time = time.time()
        self.frame_count = 0
        self._demo_time = 0
        self._prev_tracks = []
        self._next_det_track_id = 1000
        self.fight_detector.reset()
        
        self._process_thread = threading.Thread(target=self._process_loop, daemon=True)
        self._process_thread.start()
        print("视频流处理已启动")
        return True
    
    def stop(self):
        """停止处理视频流"""
        self.is_running = False
        self.disconnect()
        if self._process_thread:
            self._process_thread.join(timeout=2)
    
    def pause(self):
        """暂停处理"""
        self.is_paused = True
    
    def resume(self):
        """恢复处理"""
        self.is_paused = False
    
    def _process_loop(self):
        """视频处理主循环"""
        print(f"进入处理循环, demo_mode={self.demo_mode}")
        
        while self.is_running:
            if self.is_paused:
                time.sleep(0.1)
                continue
            
            try:
                if self.demo_mode:
                    frame = self._generate_demo_frame()
                else:
                    ret, frame = self.cap.read()
                    if not ret:
                        if self.source_type == "video":
                            print("视频文件播放完毕，自动停止")
                            self.is_running = False
                            break
                        else:
                            print("视频流结束或读取错误")
                            self.demo_mode = True
                            continue
                
                self.current_frame = frame.copy()
                self.frame_count += 1
                
                if self.model is not None and not self.demo_mode:
                    detections = self._detect(frame)
                else:
                    detections = self._demo_detect()
                
                self.current_detections = detections
                self.current_tracks = self._track(detections)
                
                if self.fight_detector.is_model_loaded and self.fight_detector.config.enabled and not self.demo_mode:
                    self._detect_fight(frame)
                
                if self.on_frame_callback:
                    self.on_frame_callback(frame, self.current_tracks)
                
                if self.frame_count % 10 == 1:
                    print(f"[帧处理] frame={self.frame_count}, detections={len(detections)}, tracks={len(self.current_tracks)}")
                
                if self.frame_count % 2 == 0:
                    self._broadcast_frame()
                
                time.sleep(1.0 / self.fps)
                
            except Exception as e:
                print(f"处理循环错误: {e}")
                time.sleep(0.1)
        
        self.disconnect()
        print("处理循环结束")
    
    def _is_valid_detection(self, x1: float, y1: float, x2: float, y2: float) -> bool:
        """
        验证检测框是否有效
        
        过滤条件：
        1. 宽度或高度小于MIN_BOX_SIZE(10像素)
        2. 中心点距离(0,0)的欧式距离小于GHOST_THRESHOLD(15像素)
        3. 检测框超出画面边界
        
        Args:
            x1, y1, x2, y2: 检测框坐标
            
        Returns:
            bool: 是否为有效检测
        """
        width = x2 - x1
        height = y2 - y1
        
        if width < self.MIN_BOX_SIZE or height < self.MIN_BOX_SIZE:
            return False
        
        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2
        
        distance_from_origin = math.sqrt(center_x ** 2 + center_y ** 2)
        if distance_from_origin < self.GHOST_THRESHOLD:
            return False
        
        if x1 < 0 or y1 < 0 or x2 > self.frame_width or y2 > self.frame_height:
            return False
        
        return True
    
    def _is_edge_detection(self, x1: float, y1: float, x2: float, y2: float) -> bool:
        """
        判断检测框是否在画面边缘区域
        
        Args:
            x1, y1, x2, y2: 检测框坐标
            
        Returns:
            bool: 是否在边缘区域
        """
        edge_w = self.frame_width * self.EDGE_THRESHOLD
        edge_h = self.frame_height * self.EDGE_THRESHOLD
        
        if x1 < edge_w or x2 > self.frame_width - edge_w:
            return True
        if y1 < edge_h or y2 > self.frame_height - edge_h:
            return True
        
        return False
    
    def _normalize_bbox(self, bbox: List[float]) -> Dict[str, float]:
        """
        将检测框坐标归一化为相对坐标(0.0-1.0)
        
        Args:
            bbox: [x1, y1, x2, y2] 绝对像素坐标
            
        Returns:
            归一化后的坐标字典
        """
        x1, y1, x2, y2 = bbox
        
        return {
            'x1': round(x1 / self.frame_width, 6),
            'y1': round(y1 / self.frame_height, 6),
            'x2': round(x2 / self.frame_width, 6),
            'y2': round(y2 / self.frame_height, 6),
            'x1_abs': int(x1),
            'y1_abs': int(y1),
            'x2_abs': int(x2),
            'y2_abs': int(y2)
        }
    
    def _get_bottom_center(self, bbox: List[float]) -> Tuple[float, float]:
        """
        获取检测框底边中点坐标（用于越界判定）
        
        底边中点更适合判断人员是否"站"在警戒区内
        
        Args:
            bbox: [x1, y1, x2, y2] 绝对像素坐标
            
        Returns:
            (bottom_center_x, bottom_center_y) 底边中点坐标
        """
        x1, y1, x2, y2 = bbox
        bottom_center_x = (x1 + x2) / 2
        bottom_center_y = y2
        return bottom_center_x, bottom_center_y
    
    def _detect_fight(self, frame: np.ndarray):
        if not self.fight_detector.is_model_loaded:
            return
        try:
            poses = self.fight_detector.detect_poses(frame, 0.3)
            if not poses:
                self.current_poses = []
                self.current_fight_results = []
                return
            poses = self.fight_detector.normalize_poses(poses, self.frame_width, self.frame_height)
            poses = self.fight_detector._assign_track_ids(poses)
            
            pose_to_det_id = {}
            det_tracks = self.current_tracks
            for pose in poses:
                best_iou = 0.0
                best_det_id = None
                px1, py1, px2, py2 = pose.bbox
                p_area = max((px2 - px1) * (py2 - py1), 0.0001)
                pcx, pcy = (px1 + px2) / 2, (py1 + py2) / 2
                best_center_dist = float('inf')
                best_center_det_id = None
                for track in det_tracks:
                    tb = track['bbox']
                    tx1, ty1, tx2, ty2 = tb[0], tb[1], tb[2], tb[3]
                    t_area = max((tx2 - tx1) * (ty2 - ty1), 0.0001)
                    ix1 = max(px1, tx1)
                    iy1 = max(py1, ty1)
                    ix2 = min(px2, tx2)
                    iy2 = min(py2, ty2)
                    if ix1 < ix2 and iy1 < iy2:
                        inter = (ix2 - ix1) * (iy2 - iy1)
                        iou = inter / (p_area + t_area - inter)
                        if iou > best_iou:
                            best_iou = iou
                            best_det_id = track['track_id']
                    tcx, tcy = (tx1 + tx2) / 2, (ty1 + ty2) / 2
                    cdist = math.sqrt((pcx - tcx) ** 2 + (pcy - tcy) ** 2)
                    if cdist < best_center_dist:
                        best_center_dist = cdist
                        best_center_det_id = track['track_id']
                if best_iou > 0.2 and best_det_id is not None:
                    pose_to_det_id[pose.track_id] = best_det_id
                elif best_center_dist < 0.1 and best_center_det_id is not None:
                    pose_to_det_id[pose.track_id] = best_center_det_id
            
            if self.frame_count % 30 == 1 and pose_to_det_id:
                print(f"[ID映射] pose_to_det_id: {pose_to_det_id}, "
                      f"pose_ids={[p.track_id for p in poses]}, "
                      f"det_ids={[t['track_id'] for t in det_tracks]}")
            
            fight_results = self.fight_detector.detect_fight(poses, self.frame_count)
            
            for result in fight_results:
                fi = result.get('fight_info', {})
                if fi:
                    fi['person_a_id'] = pose_to_det_id.get(fi.get('person_a_id'), fi.get('person_a_id'))
                    fi['person_b_id'] = pose_to_det_id.get(fi.get('person_b_id'), fi.get('person_b_id'))
                if result.get('track_id') in pose_to_det_id:
                    result['track_id'] = pose_to_det_id[result['track_id']]
            
            display_poses = []
            for p in poses:
                display_id = pose_to_det_id.get(p.track_id, p.track_id)
                display_poses.append({
                    'track_id': display_id,
                    'bbox': p.bbox,
                    'keypoints': p.keypoints,
                    'keypoint_confs': p.keypoint_confs,
                    'is_normalized': p.is_normalized
                })
            self.current_poses = display_poses
            self.current_fight_results = fight_results
            if fight_results:
                for result in fight_results:
                    print(f"[斗殴检测] 检测到斗殴! 目标A={result.get('fight_info', {}).get('person_a_id')}, "
                          f"目标B={result.get('fight_info', {}).get('person_b_id')}, "
                          f"级别={result.get('alert_level')}")
        except Exception as e:
            print(f"[斗殴检测] 检测错误: {e}")
    
    def _broadcast_frame(self):
        """广播帧到所有WebSocket客户端"""
        if not self.websocket_clients or self.current_frame is None:
            return
        
        try:
            frame_with_overlay = self.current_frame.copy()
            
            for track in self.current_tracks:
                bbox_norm = track['bbox']
                x1 = int(bbox_norm[0] * self.frame_width)
                y1 = int(bbox_norm[1] * self.frame_height)
                x2 = int(bbox_norm[2] * self.frame_width)
                y2 = int(bbox_norm[3] * self.frame_height)
                
                color = (0, 255, 0)
                cv2.rectangle(frame_with_overlay, (x1, y1), (x2, y2), color, 2)
                label = f"ID:{track['track_id']}"
                cv2.rectangle(frame_with_overlay, (x1, y1-25), (x1+80, y1), color, -1)
                cv2.putText(frame_with_overlay, label, (x1+5, y1-8), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                
                bottom_cx = int((x1 + x2) / 2)
                bottom_cy = int(y2)
                cv2.circle(frame_with_overlay, (bottom_cx, bottom_cy), 6, (255, 0, 255), -1)
                cv2.circle(frame_with_overlay, (bottom_cx, bottom_cy), 8, (255, 255, 255), 2)
            
            _, buffer = cv2.imencode('.jpg', frame_with_overlay, [cv2.IMWRITE_JPEG_QUALITY, 70])
            frame_base64 = base64.b64encode(buffer).decode('utf-8')
            
            tracks_data = []
            for track in self.current_tracks:
                tracks_data.append({
                    'track_id': track['track_id'],
                    'bbox': track['bbox'],
                    'confidence': track['confidence'],
                    'class_id': track['class_id'],
                    'class_name': track['class_name'],
                    'center': track['center'],
                    'bottom_center': track['bottom_center'],
                    'is_normalized': True
                })
            
            fight_data = []
            for fr in self.current_fight_results:
                fight_data.append({
                    'person_a_id': fr.get('fight_info', {}).get('person_a_id', -1),
                    'person_b_id': fr.get('fight_info', {}).get('person_b_id', -1),
                    'alert_level': fr.get('alert_level', 'info'),
                    'hand_face_distance': fr.get('fight_info', {}).get('hand_face_distance', 1.0),
                    'continuous_frames': fr.get('fight_info', {}).get('continuous_frames', 0),
                    'bbox_a': fr.get('fight_info', {}).get('bbox_a', []),
                    'bbox_b': fr.get('fight_info', {}).get('bbox_b', [])
                })
            
            message = json.dumps({
                'type': 'frame',
                'data': frame_base64,
                'timestamp': datetime.now().isoformat(),
                'frame_id': self.frame_count,
                'frame_size': {
                    'width': self.frame_width,
                    'height': self.frame_height
                },
                'tracks': tracks_data,
                'detections': self.current_detections,
                'fight_detections': fight_data,
                'poses': self.current_poses
            })
            
            loop = StreamManager._event_loop
            if loop is None:
                try:
                    loop = asyncio.get_running_loop()
                except RuntimeError:
                    pass
            
            if loop is None:
                return
                
            with self._ws_lock:
                clients_to_remove = []
                for client in self.websocket_clients:
                    try:
                        future = asyncio.run_coroutine_threadsafe(
                            client.send_text(message),
                            loop
                        )
                        future.result(timeout=1.0)
                    except Exception as e:
                        print(f"发送帧失败: {e}")
                        clients_to_remove.append(client)
                
                for client in clients_to_remove:
                    if client in self.websocket_clients:
                        self.websocket_clients.remove(client)
                        
        except Exception as e:
            print(f"广播错误: {e}")
    
    def _generate_demo_frame(self) -> np.ndarray:
        """生成演示帧"""
        self._demo_time += 1
        
        frame = np.zeros((self.frame_height, self.frame_width, 3), dtype=np.uint8)
        
        cv2.rectangle(frame, (0, 0), (self.frame_width, self.frame_height), (20, 25, 35), -1)
        
        cv2.rectangle(frame, (50, 50), (600, 150), (30, 35, 45), -1)
        cv2.putText(frame, "CAMPUS SECURITY - DEMO MODE", (70, 90), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (100, 150, 200), 2)
        cv2.putText(frame, f"Frame: {self.frame_count} | Time: {self._demo_time/25:.1f}s", 
                    (70, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (150, 150, 150), 1)
        
        cv2.rectangle(frame, (100, 200), (400, 900), (40, 50, 60), 2)
        cv2.putText(frame, "ZONE A - Entrance", (120, 230), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 200, 100), 2)
        
        cv2.rectangle(frame, (500, 200), (900, 900), (40, 50, 60), 2)
        cv2.putText(frame, "ZONE B - Playground", (520, 230), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 200, 100), 2)
        
        cv2.rectangle(frame, (1000, 200), (1400, 900), (40, 50, 60), 2)
        cv2.putText(frame, "ZONE C - Building", (1020, 230), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 200, 100), 2)
        
        cv2.line(frame, (1500, 200), (1500, 900), (200, 100, 100), 3)
        cv2.putText(frame, "ALERT LINE", (1520, 450), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 100, 100), 2)
        
        self._update_demo_objects()
        
        for obj in self._demo_objects:
            x, y, w, h = obj['x'], obj['y'], obj['width'], obj['height']
            track_id = obj['track_id']
            
            color = (0, 255, 0) if not obj.get('violating', False) else (0, 0, 255)
            
            cv2.rectangle(frame, (int(x), int(y)), (int(x+w), int(y+h)), color, 2)
            
            label = f"ID:{track_id}"
            cv2.rectangle(frame, (int(x), int(y)-25), (int(x+80), int(y)), color, -1)
            cv2.putText(frame, label, (int(x)+5, int(y)-8), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            bottom_cx = int(x + w/2)
            bottom_cy = int(y + h)
            cv2.circle(frame, (bottom_cx, bottom_cy), 6, (255, 0, 255), -1)
            cv2.circle(frame, (bottom_cx, bottom_cy), 8, (255, 255, 255), 2)
        
        cv2.putText(frame, f"Tracking: {len(self._demo_objects)} targets", 
                    (50, self.frame_height - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
        
        return frame
    
    def _update_demo_objects(self):
        """更新演示目标"""
        if random.random() < 0.03 and len(self._demo_objects) < 6:
            track_id = 1000 + self.frame_count
            
            zone = random.choice(['A', 'B', 'C'])
            if zone == 'A':
                x = random.randint(120, 350)
            elif zone == 'B':
                x = random.randint(520, 850)
            else:
                x = random.randint(1020, 1350)
            
            y = random.randint(750, 850)
            
            self._demo_objects.append({
                'track_id': track_id,
                'x': float(x),
                'y': float(y),
                'width': random.randint(60, 90),
                'height': random.randint(120, 160),
                'vx': random.uniform(-2, 2),
                'vy': random.uniform(-2.5, -1),
                'violating': False
            })
        
        for obj in self._demo_objects[:]:
            obj['x'] += obj['vx']
            obj['y'] += obj['vy']
            
            if random.random() < 0.03:
                obj['vx'] += random.uniform(-0.3, 0.3)
                obj['vy'] += random.uniform(-0.2, 0.2)
            
            obj['vx'] = max(-2.5, min(2.5, obj['vx']))
            obj['vy'] = max(-3, min(1, obj['vy']))
            
            obj['violating'] = obj['x'] > 1450
            
            if obj['y'] < 200 or obj['x'] < 50 or obj['x'] > self.frame_width - 50:
                self._demo_objects.remove(obj)
    
    def _demo_detect(self) -> List[Dict]:
        """演示模式检测"""
        detections = []
        for obj in self._demo_objects:
            x, y, w, h = obj['x'], obj['y'], obj['width'], obj['height']
            detections.append({
                'bbox': [x, y, x + w, y + h],
                'confidence': random.uniform(0.80, 0.95),
                'class_id': 0,
                'class_name': 'person'
            })
        return detections
    
    def _detect(self, frame: np.ndarray) -> List[Dict]:
        """
        执行目标检测 - 优化版
        
        增加过滤逻辑：
        1. 跳过宽高<10的检测框
        2. 排除距离(0,0)欧式距离<15像素的鬼影
        3. 边缘区域置信度二次校验
        """
        if self.model is None:
            if self.frame_count % 100 == 1:
                print(f"[YOLO检测] 模型未加载，跳过检测")
            return []
        
        try:
            results = self.model(frame, conf=self.conf_threshold, iou=self.iou_threshold, verbose=False)
            detections = []
            filtered_size = 0
            filtered_ghost = 0
            filtered_edge = 0
            total_boxes = 0
            
            for result in results:
                if hasattr(result, 'boxes') and result.boxes is not None:
                    boxes = result.boxes
                    total_boxes = len(boxes)
                    
                    for box in boxes:
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        conf = float(box.conf[0].cpu().numpy())
                        cls = int(box.cls[0].cpu().numpy())
                        
                        if cls != 0:
                            continue
                        
                        width = x2 - x1
                        height = y2 - y1
                        if width < self.MIN_BOX_SIZE or height < self.MIN_BOX_SIZE:
                            filtered_size += 1
                            continue
                        
                        center_x = (x1 + x2) / 2
                        center_y = (y1 + y2) / 2
                        distance_from_origin = math.sqrt(center_x ** 2 + center_y ** 2)
                        if distance_from_origin < self.GHOST_THRESHOLD:
                            filtered_ghost += 1
                            continue
                        
                        if self._is_edge_detection(x1, y1, x2, y2):
                            edge_threshold = self.conf_threshold + self.EDGE_CONF_BOOST
                            if conf < edge_threshold:
                                filtered_edge += 1
                                continue
                        
                        if x1 < 0 or y1 < 0 or x2 > self.frame_width or y2 > self.frame_height:
                            continue
                        
                        detections.append({
                            'bbox': [float(x1), float(y1), float(x2), float(y2)],
                            'confidence': conf,
                            'class_id': cls,
                            'class_name': 'person'
                        })
            
            if self.frame_count % 100 == 1:
                print(f"[YOLO检测] 总检测框={total_boxes}, 有效={len(detections)}, 过滤: 尺寸={filtered_size}, 鬼影={filtered_ghost}, 边缘={filtered_edge}")
            
            return detections
        except Exception as e:
            print(f"检测错误: {e}")
            return []
    
    def _track(self, detections: List[Dict]) -> List[Dict]:
        tracks = []
        for i, det in enumerate(detections):
            bbox = det['bbox']
            x1, y1, x2, y2 = bbox
            
            bbox_norm = [
                round(x1 / self.frame_width, 6),
                round(y1 / self.frame_height, 6),
                round(x2 / self.frame_width, 6),
                round(y2 / self.frame_height, 6)
            ]
            
            center_norm = (
                round((x1 + x2) / 2 / self.frame_width, 6),
                round((y1 + y2) / 2 / self.frame_height, 6)
            )
            
            bottom_center_norm = (
                round((x1 + x2) / 2 / self.frame_width, 6),
                round(y2 / self.frame_height, 6)
            )
            
            tracks.append({
                'track_id': -1,
                'bbox': bbox_norm,
                'confidence': det['confidence'],
                'class_id': det['class_id'],
                'class_name': det['class_name'],
                'center': center_norm,
                'bottom_center': {'x': bottom_center_norm[0], 'y': bottom_center_norm[1]},
                'is_normalized': True
            })
        
        if not self._prev_tracks:
            for track in tracks:
                track['track_id'] = self._next_det_track_id
                self._next_det_track_id += 1
        else:
            used_prev = set()
            for track in tracks:
                cx, cy = track['center']
                best_dist = float('inf')
                best_idx = -1
                for j, prev in enumerate(self._prev_tracks):
                    if j in used_prev:
                        continue
                    pcx, pcy = prev['center']
                    dist = math.sqrt((cx - pcx) ** 2 + (cy - pcy) ** 2)
                    if dist < best_dist:
                        best_dist = dist
                        best_idx = j
                if best_idx >= 0 and best_dist < 0.15:
                    track['track_id'] = self._prev_tracks[best_idx]['track_id']
                    used_prev.add(best_idx)
                else:
                    track['track_id'] = self._next_det_track_id
                    self._next_det_track_id += 1
        
        self._prev_tracks = tracks[:]
        return tracks
    
    def add_websocket_client(self, client):
        """添加WebSocket客户端"""
        with self._ws_lock:
            self.websocket_clients.append(client)
            print(f"WebSocket客户端已连接，当前客户端数: {len(self.websocket_clients)}")
    
    def remove_websocket_client(self, client):
        """移除WebSocket客户端"""
        with self._ws_lock:
            if client in self.websocket_clients:
                self.websocket_clients.remove(client)
                print(f"WebSocket客户端已断开，当前客户端数: {len(self.websocket_clients)}")
    
    def set_violation_callback(self, callback: Callable):
        self.on_violation_callback = callback
    
    def set_frame_callback(self, callback: Callable):
        self.on_frame_callback = callback
    
    def get_status(self) -> Dict:
        elapsed = time.time() - self.start_time if self.start_time else 0
        return {
            'is_running': self.is_running,
            'is_paused': self.is_paused,
            'source': self.source,
            'source_type': self.source_type,
            'demo_mode': self.demo_mode,
            'frame_width': self.frame_width,
            'frame_height': self.frame_height,
            'fps': self.fps,
            'frame_count': self.frame_count,
            'total_frames': self.total_frames,
            'elapsed_time': elapsed,
            'active_tracks': len(self.current_tracks),
            'websocket_clients': len(self.websocket_clients),
            'fight_detection_enabled': self.fight_detector.config.enabled,
            'fight_model_loaded': self.fight_detector.is_model_loaded,
            'active_fights': len(self.fight_detector.get_active_fights())
        }
    
    def get_snapshot(self) -> Optional[str]:
        if self.current_frame is None:
            return None
        _, buffer = cv2.imencode('.jpg', self.current_frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
        return base64.b64encode(buffer).decode('utf-8')

