import math
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass

FACE_KEYPOINTS = [0, 1, 2, 3, 4]
HAND_KEYPOINTS = [9, 10]
ELBOW_KEYPOINTS = [7, 8]
ARM_KEYPOINTS = [7, 8, 9, 10]
SHOULDER_KEYPOINTS = [5, 6]
HIP_KEYPOINTS = [11, 12]


@dataclass
class PersonPose:
    track_id: int
    bbox: List[float]
    keypoints: List[List[float]]
    keypoint_confs: List[float]
    is_normalized: bool = True

    @property
    def center(self) -> Tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2, (y1 + y2) / 2)

    @property
    def shoulder_width(self) -> float:
        if len(self.keypoints) <= max(SHOULDER_KEYPOINTS):
            return 0
        ls = self.keypoints[5]
        rs = self.keypoints[6]
        if self.keypoint_confs[5] < 0.3 or self.keypoint_confs[6] < 0.3:
            return 0
        return math.sqrt((ls[0] - rs[0]) ** 2 + (ls[1] - rs[1]) ** 2)

    @property
    def bbox_width(self) -> float:
        return self.bbox[2] - self.bbox[0]

    @property
    def bbox_height(self) -> float:
        return self.bbox[3] - self.bbox[1]

    @property
    def body_height(self) -> float:
        if len(self.keypoints) <= max(HIP_KEYPOINTS):
            return 0
        nose = self.keypoints[0]
        lhip = self.keypoints[11]
        rhip = self.keypoints[12]
        if self.keypoint_confs[0] < 0.3:
            return 0
        hip_y = (lhip[1] + rhip[1]) / 2
        return abs(hip_y - nose[1])

    def get_valid_keypoints(self, indices: List[int], min_conf: float = 0.5) -> List[Tuple[float, float, float]]:
        result = []
        for idx in indices:
            if idx < len(self.keypoints) and idx < len(self.keypoint_confs):
                if self.keypoint_confs[idx] >= min_conf:
                    kp = self.keypoints[idx]
                    result.append((kp[0], kp[1], self.keypoint_confs[idx]))
        return result


@dataclass
class FightPair:
    person_a_id: int
    person_b_id: int
    hand_face_distance: float = 1.0
    direction: str = ""
    continuous_frames: int = 0
    last_detected_frame: int = 0
    is_fighting: bool = False
    alert_level: str = "low"

    @property
    def pair_key(self) -> str:
        ids = sorted([self.person_a_id, self.person_b_id])
        return f"{ids[0]}_{ids[1]}"


@dataclass
class FightDetectionConfig:
    enabled: bool = True
    hand_face_distance_threshold: float = 0.6
    keypoint_confidence_threshold: float = 0.1
    max_person_distance_ratio: float = 2.5
    min_continuous_frames: int = 5
    alert_cooldown_frames: int = 30
    low_alert_frames: int = 3
    medium_alert_frames: int = 5
    high_alert_frames: int = 10


class FightDetector:
    def __init__(self, config: Optional[FightDetectionConfig] = None):
        self.config = config or FightDetectionConfig()
        self._fight_pairs: Dict[str, FightPair] = {}
        self._frame_count = 0
        self._last_alert_frame: Dict[str, int] = {}
        self._pose_model = None
        self._prev_poses: List[PersonPose] = []
        self._next_track_id = 9000

    def init_pose_model(self, model_path: str = "yolov8n-pose.pt"):
        try:
            from ultralytics import YOLO
            import os
            base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            search_paths = [
                os.path.join(base_dir, "weights", "yolov8n-pose.pt"),
                os.path.join(base_dir, "weights", "yolov8s-pose.pt"),
                os.path.join(base_dir, "yolov8n-pose.pt"),
                model_path,
            ]
            for path in search_paths:
                if os.path.exists(path):
                    self._pose_model = YOLO(str(path))
                    print(f"[斗殴检测] Pose模型加载成功: {path}")
                    return True
            try:
                self._pose_model = YOLO("yolov8n-pose.pt")
                print("[斗殴检测] Pose模型自动下载并加载成功")
                return True
            except Exception:
                pass
            return False
        except Exception as e:
            print(f"[斗殴检测] Pose模型加载失败: {e}")
            return False

    @property
    def is_model_loaded(self) -> bool:
        return self._pose_model is not None

    def detect_poses(self, frame, conf_threshold: float = 0.5) -> List[PersonPose]:
        if self._pose_model is None:
            return []
        try:
            results = self._pose_model(frame, conf=conf_threshold, verbose=False)
            poses = []
            for result in results:
                if not hasattr(result, 'boxes') or result.boxes is None:
                    continue
                boxes = result.boxes
                if not hasattr(result, 'keypoints') or result.keypoints is None:
                    continue
                kpts = result.keypoints
                for i in range(len(boxes)):
                    cls = int(boxes.cls[i].cpu().numpy())
                    if cls != 0:
                        continue
                    bbox = boxes.xyxy[i].cpu().numpy().tolist()
                    conf = float(boxes.conf[i].cpu().numpy())
                    if conf < conf_threshold:
                        continue
                    kp_xy = kpts.xy[i].cpu().numpy().tolist()
                    kp_conf = kpts.conf[i].cpu().numpy().tolist() if kpts.conf is not None else [0.0] * len(kp_xy)
                    poses.append(PersonPose(
                        track_id=-1,
                        bbox=bbox,
                        keypoints=kp_xy,
                        keypoint_confs=kp_conf,
                        is_normalized=False
                    ))
            return poses
        except Exception as e:
            print(f"[斗殴检测] 姿态检测错误: {e}")
            return []

    def normalize_poses(self, poses: List[PersonPose], frame_width: int, frame_height: int) -> List[PersonPose]:
        if frame_width <= 0 or frame_height <= 0:
            return poses
        for pose in poses:
            if not pose.is_normalized:
                pose.bbox = [
                    pose.bbox[0] / frame_width,
                    pose.bbox[1] / frame_height,
                    pose.bbox[2] / frame_width,
                    pose.bbox[3] / frame_height
                ]
                pose.keypoints = [
                    [kp[0] / frame_width, kp[1] / frame_height]
                    for kp in pose.keypoints
                ]
                pose.is_normalized = True
        return poses

    def _assign_track_ids(self, poses: List[PersonPose]) -> List[PersonPose]:
        if not poses:
            return poses
        if not self._prev_poses:
            for pose in poses:
                pose.track_id = self._next_track_id
                self._next_track_id += 1
            self._prev_poses = poses[:]
            return poses
        used_prev = set()
        for pose in poses:
            best_dist = float('inf')
            best_idx = -1
            for j, prev in enumerate(self._prev_poses):
                if j in used_prev:
                    continue
                cx1, cy1 = pose.center
                cx2, cy2 = prev.center
                dist = math.sqrt((cx1 - cx2) ** 2 + (cy1 - cy2) ** 2)
                if dist < best_dist:
                    best_dist = dist
                    best_idx = j
            if best_idx >= 0 and best_dist < 0.15:
                pose.track_id = self._prev_poses[best_idx].track_id
                used_prev.add(best_idx)
            else:
                pose.track_id = self._next_track_id
                self._next_track_id += 1
        self._prev_poses = poses[:]
        return poses

    def _euclidean_distance(self, p1: Tuple[float, ...], p2: Tuple[float, ...]) -> float:
        return math.sqrt(sum((a - b) ** 2 for a, b in zip(p1, p2)))

    def _bbox_overlap_ratio(self, bbox_a: List[float], bbox_b: List[float]) -> float:
        ax1, ay1, ax2, ay2 = bbox_a
        bx1, by1, bx2, by2 = bbox_b
        ix1 = max(ax1, bx1)
        iy1 = max(ay1, by1)
        ix2 = min(ax2, bx2)
        iy2 = min(ay2, by2)
        if ix1 >= ix2 or iy1 >= iy2:
            return 0.0
        inter = (ix2 - ix1) * (iy2 - iy1)
        area_a = (ax2 - ax1) * (ay2 - ay1)
        area_b = (bx2 - bx1) * (by2 - by1)
        smaller = min(area_a, area_b)
        if smaller < 0.0001:
            return 0.0
        return inter / smaller

    def _calculate_hand_to_face_distance(self, person_a: PersonPose, person_b: PersonPose) -> float:
        min_conf = self.config.keypoint_confidence_threshold
        face = person_b.get_valid_keypoints(FACE_KEYPOINTS, min_conf)
        if not face:
            return float('inf')
        ref_size = person_b.shoulder_width
        if ref_size < 0.01:
            ref_size = person_b.bbox_width * 0.4
        if ref_size < 0.01:
            ref_size = person_b.body_height
        if ref_size < 0.01:
            ref_size = person_b.bbox_height * 0.25
        if ref_size < 0.005:
            return float('inf')
        hands = person_a.get_valid_keypoints(HAND_KEYPOINTS, min_conf)
        if hands:
            min_distance = min(
                self._euclidean_distance((hx, hy), (fx, fy))
                for hx, hy, _ in hands
                for fx, fy, _ in face
            )
            return min_distance / ref_size
        elbows = person_a.get_valid_keypoints(ELBOW_KEYPOINTS, min_conf)
        if elbows:
            min_distance = min(
                self._euclidean_distance((ex, ey), (fx, fy))
                for ex, ey, _ in elbows
                for fx, fy, _ in face
            )
            return (min_distance / ref_size) * 0.7
        return float('inf')

    def _determine_alert_level(self, continuous_frames: int) -> str:
        if continuous_frames >= self.config.high_alert_frames:
            return "critical"
        elif continuous_frames >= self.config.medium_alert_frames:
            return "warning"
        elif continuous_frames >= self.config.low_alert_frames:
            return "info"
        return ""

    def detect_fight(self, poses: List[PersonPose], frame_id: int = 0) -> List[Dict]:
        if not self.config.enabled:
            return []
        self._frame_count = frame_id
        if len(poses) < 2:
            if frame_id % 30 == 0 and len(poses) > 0:
                print(f"[斗殴检测] 仅检测到{len(poses)}人, 需要至少2人才能判定斗殴")
            return []
        current_fight_results = []
        for i in range(len(poses)):
            for j in range(i + 1, len(poses)):
                person_a = poses[i]
                person_b = poses[j]
                person_dist = self._euclidean_distance(person_a.center, person_b.center)
                avg_body_size = (person_a.bbox_height + person_b.bbox_height) / 2
                if avg_body_size < 0.01:
                    avg_body_size = (person_a.body_height + person_b.body_height) / 2
                if avg_body_size < 0.01:
                    avg_body_size = 0.2
                if person_dist > avg_body_size * self.config.max_person_distance_ratio:
                    continue
                dist_a_to_b = self._calculate_hand_to_face_distance(person_a, person_b)
                dist_b_to_a = self._calculate_hand_to_face_distance(person_b, person_a)
                min_dist = min(dist_a_to_b, dist_b_to_a)
                overlap = self._bbox_overlap_ratio(person_a.bbox, person_b.bbox)
                fight_detected = min_dist < self.config.hand_face_distance_threshold
                if not fight_detected and overlap > 0.05 and person_dist < avg_body_size * 1.0:
                    fight_detected = True
                    min_dist = min(min_dist, self.config.hand_face_distance_threshold * 0.9)
                if frame_id % 30 == 0:
                    hands_a = person_a.get_valid_keypoints(HAND_KEYPOINTS, self.config.keypoint_confidence_threshold)
                    elbows_a = person_a.get_valid_keypoints(ELBOW_KEYPOINTS, self.config.keypoint_confidence_threshold)
                    face_b = person_b.get_valid_keypoints(FACE_KEYPOINTS, self.config.keypoint_confidence_threshold)
                    hands_b = person_b.get_valid_keypoints(HAND_KEYPOINTS, self.config.keypoint_confidence_threshold)
                    elbows_b = person_b.get_valid_keypoints(ELBOW_KEYPOINTS, self.config.keypoint_confidence_threshold)
                    face_a = person_a.get_valid_keypoints(FACE_KEYPOINTS, self.config.keypoint_confidence_threshold)
                    print(f"[斗殴检测] 对比 A(id={person_a.track_id}) B(id={person_b.track_id}) | "
                          f"人距={person_dist:.3f} 体尺={avg_body_size:.3f} 重叠={overlap:.3f} | "
                          f"手A={len(hands_a)} 肘A={len(elbows_a)} 面B={len(face_b)} | "
                          f"手B={len(hands_b)} 肘B={len(elbows_b)} 面A={len(face_a)} | "
                          f"A→B={dist_a_to_b:.3f} B→A={dist_b_to_a:.3f} 阈值={self.config.hand_face_distance_threshold} 检测={'Y' if fight_detected else 'N'}")
                if fight_detected:
                    direction = "A->B" if dist_a_to_b < dist_b_to_a else "B->A"
                    pair_key = FightPair(
                        person_a_id=person_a.track_id,
                        person_b_id=person_b.track_id
                    ).pair_key
                    if pair_key in self._fight_pairs:
                        pair = self._fight_pairs[pair_key]
                        pair.hand_face_distance = min_dist
                        pair.direction = direction
                        if frame_id - pair.last_detected_frame <= 3:
                            pair.continuous_frames += 1
                        else:
                            pair.continuous_frames = 1
                        pair.last_detected_frame = frame_id
                    else:
                        pair = FightPair(
                            person_a_id=person_a.track_id,
                            person_b_id=person_b.track_id,
                            hand_face_distance=min_dist,
                            direction=direction,
                            continuous_frames=1,
                            last_detected_frame=frame_id
                        )
                        self._fight_pairs[pair_key] = pair
                    alert_level = self._determine_alert_level(pair.continuous_frames)
                    if alert_level:
                        pair.is_fighting = True
                        pair.alert_level = alert_level
                        last_alert = self._last_alert_frame.get(pair_key, -999)
                        if frame_id - last_alert >= self.config.alert_cooldown_frames:
                            self._last_alert_frame[pair_key] = frame_id
                            current_fight_results.append({
                                'violation_type': 'fighting',
                                'alert_level': alert_level,
                                'track_id': person_a.track_id,
                                'zone_id': 'fight_detection',
                                'zone_name': '斗殴检测',
                                'bbox': person_a.bbox,
                                'center': person_a.center,
                                'is_normalized': person_a.is_normalized,
                                'fight_info': {
                                    'person_a_id': person_a.track_id,
                                    'person_b_id': person_b.track_id,
                                    'hand_face_distance': round(min_dist, 4),
                                    'direction': direction,
                                    'continuous_frames': pair.continuous_frames,
                                    'alert_level': alert_level,
                                    'bbox_a': person_a.bbox,
                                    'bbox_b': person_b.bbox
                                }
                            })
                else:
                    pair_key = FightPair(
                        person_a_id=person_a.track_id,
                        person_b_id=person_b.track_id
                    ).pair_key
                    if pair_key in self._fight_pairs:
                        pair = self._fight_pairs[pair_key]
                        if frame_id - pair.last_detected_frame > 5:
                            pair.continuous_frames = max(0, pair.continuous_frames - 1)
                            if pair.continuous_frames == 0:
                                del self._fight_pairs[pair_key]
        self._cleanup_old_pairs(frame_id)
        return current_fight_results

    def _cleanup_old_pairs(self, current_frame: int):
        expired = [k for k, p in self._fight_pairs.items() if current_frame - p.last_detected_frame > 30]
        for k in expired:
            del self._fight_pairs[k]
        expired_alerts = [k for k, f in self._last_alert_frame.items() if current_frame - f > 100]
        for k in expired_alerts:
            del self._last_alert_frame[k]

    def get_active_fights(self) -> List[Dict]:
        return [
            {
                'pair_key': k,
                'person_a_id': p.person_a_id,
                'person_b_id': p.person_b_id,
                'continuous_frames': p.continuous_frames,
                'alert_level': p.alert_level,
                'hand_face_distance': p.hand_face_distance
            }
            for k, p in self._fight_pairs.items() if p.is_fighting
        ]

    def reset(self):
        self._fight_pairs.clear()
        self._last_alert_frame.clear()
        self._frame_count = 0
        self._prev_poses.clear()

    def update_config(self, **kwargs):
        for key, value in kwargs.items():
            if hasattr(self.config, key):
                setattr(self.config, key, value)

    def get_config(self) -> Dict:
        return {k: getattr(self.config, k) for k in [
            'enabled', 'hand_face_distance_threshold', 'keypoint_confidence_threshold',
            'max_person_distance_ratio', 'min_continuous_frames', 'alert_cooldown_frames',
            'low_alert_frames', 'medium_alert_frames', 'high_alert_frames'
        ]}
