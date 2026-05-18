"""
模型部署加速模块
================
功能：
1. ONNX导出：将YOLO模型转换为ONNX格式
2. TensorRT量化：FP16/INT8精度量化
3. 高性能推理引擎：异步推理 + 批处理
4. 显存管理：自动回收 + 延迟控制

作者：毕业设计项目
用途：校园安防系统模型部署
"""

import os
import time
import asyncio
import threading
import queue
from pathlib import Path
from typing import Optional, List, Dict, Any, Tuple, Callable
from dataclasses import dataclass, field
from enum import Enum
import logging
import gc
import json

import numpy as np
import cv2
import torch
import torch.cuda as cuda

logger = logging.getLogger(__name__)


class Precision(Enum):
    """推理精度枚举"""
    FP32 = "fp32"
    FP16 = "fp16"
    INT8 = "int8"


class EngineType(Enum):
    """推理引擎类型"""
    PYTORCH = "pytorch"
    ONNX = "onnx"
    TENSORRT = "tensorrt"


@dataclass
class InferenceConfig:
    """推理配置"""
    engine_type: EngineType = EngineType.TENSORRT
    precision: Precision = Precision.FP16
    input_size: Tuple[int, int] = (640, 640)
    batch_size: int = 1
    num_streams: int = 3
    max_queue_size: int = 30
    warmup_iterations: int = 10
    target_latency_ms: float = 15.0
    conf_threshold: float = 0.25
    iou_threshold: float = 0.45
    device_id: int = 0


@dataclass
class DetectionResult:
    """检测结果"""
    boxes: np.ndarray
    scores: np.ndarray
    class_ids: np.ndarray
    inference_time_ms: float
    preprocessed_shape: Tuple[int, int]
    original_shape: Tuple[int, int]


class ModelExporter:
    """
    模型导出器
    支持导出为ONNX格式并转换为TensorRT引擎
    """
    
    def __init__(self, model_path: str, output_dir: str = "exports"):
        """
        初始化导出器
        
        Args:
            model_path: 原始模型路径 (.pt)
            output_dir: 导出输出目录
        """
        self.model_path = Path(model_path)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
    def export_to_onnx(
        self,
        input_size: Tuple[int, int] = (640, 640),
        opset_version: int = 12,
        simplify: bool = True,
        dynamic_batch: bool = False
    ) -> str:
        """
        导出模型为ONNX格式
        
        Args:
            input_size: 输入尺寸
            opset_version: ONNX算子版本
            simplify: 是否简化模型
            dynamic_batch: 是否支持动态batch
            
        Returns:
            ONNX模型路径
        """
        logger.info(f"开始导出ONNX模型: {self.model_path}")
        
        try:
            from ultralytics import YOLO
        except ImportError:
            raise ImportError("请安装ultralytics: pip install ultralytics")
        
        model = YOLO(str(self.model_path))
        
        onnx_path = self.output_dir / f"{self.model_path.stem}.onnx"
        
        model.export(
            format='onnx',
            imgsz=input_size[0],
            opset=opset_version,
            simplify=simplify,
            dynamic=dynamic_batch,
            workspace=4.0,
        )
        
        exported_path = self.model_path.with_suffix('.onnx')
        if exported_path.exists() and exported_path != onnx_path:
            import shutil
            shutil.move(str(exported_path), str(onnx_path))
        
        logger.info(f"ONNX模型导出完成: {onnx_path}")
        return str(onnx_path)
    
    def export_to_tensorrt(
        self,
        onnx_path: str,
        precision: Precision = Precision.FP16,
        input_size: Tuple[int, int] = (640, 640),
        max_workspace_size: int = 4 << 30,
        int8_calibration_data: Optional[str] = None,
        max_batch_size: int = 1
    ) -> str:
        """
        将ONNX模型转换为TensorRT引擎
        
        Args:
            onnx_path: ONNX模型路径
            precision: 量化精度
            input_size: 输入尺寸
            max_workspace_size: 最大工作空间大小
            int8_calibration_data: INT8校准数据目录
            max_batch_size: 最大批大小
            
        Returns:
            TensorRT引擎路径
        """
        logger.info(f"开始转换TensorRT引擎: {precision.value}")
        
        try:
            import tensorrt as trt
        except ImportError:
            raise ImportError("请安装TensorRT: pip install tensorrt")
        
        TRT_LOGGER = trt.Logger(trt.Logger.INFO)
        
        builder = trt.Builder(TRT_LOGGER)
        network = builder.create_network(
            1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
        )
        parser = trt.OnnxParser(network, TRT_LOGGER)
        
        with open(onnx_path, 'rb') as f:
            if not parser.parse(f.read()):
                for error in range(parser.num_errors):
                    logger.error(parser.get_error(error))
                raise RuntimeError("ONNX解析失败")
        
        config = builder.create_builder_config()
        config.max_workspace_size = max_workspace_size
        
        if precision == Precision.FP16:
            if builder.platform_has_fast_fp16:
                config.set_flag(trt.BuilderFlag.FP16)
                config.set_flag(trt.BuilderFlag.STRICT_TYPES)
                logger.info("启用FP16精度")
            else:
                logger.warning("平台不支持FP16，使用FP32")
                
        elif precision == Precision.INT8:
            if builder.platform_has_fast_int8:
                config.set_flag(trt.BuilderFlag.INT8)
                config.set_flag(trt.BuilderFlag.STRICT_TYPES)
                
                if int8_calibration_data:
                    calibrator = self._create_calibrator(
                        int8_calibration_data, 
                        input_size
                    )
                    config.int8_calibrator = calibrator
                    logger.info("启用INT8精度（带校准）")
                else:
                    logger.warning("INT8校准数据未提供，可能影响精度")
            else:
                logger.warning("平台不支持INT8，使用FP32")
        
        profile = builder.create_optimization_profile()
        input_name = network.get_input(0).name
        
        min_shape = (1, 3, input_size[0], input_size[1])
        opt_shape = (max_batch_size, 3, input_size[0], input_size[1])
        max_shape = (max_batch_size * 2, 3, input_size[0], input_size[1])
        
        profile.set_shape(input_name, min_shape, opt_shape, max_shape)
        config.add_optimization_profile(profile)
        
        engine = builder.build_engine(network, config)
        
        if engine is None:
            raise RuntimeError("TensorRT引擎构建失败")
        
        engine_path = Path(onnx_path).with_suffix(f'.{precision.value}.engine')
        with open(engine_path, 'wb') as f:
            f.write(engine.serialize())
        
        logger.info(f"TensorRT引擎保存完成: {engine_path}")
        
        del engine
        del network
        del builder
        
        return str(engine_path)
    
    def _create_calibrator(
        self, 
        calibration_data_dir: str,
        input_size: Tuple[int, int]
    ):
        """创建INT8校准器"""
        import tensorrt as trt
        
        class ImageCalibrator(trt.IInt8EntropyCalibrator2):
            def __init__(self, data_dir, input_size):
                super().__init__()
                self.data_dir = Path(data_dir)
                self.input_size = input_size
                self.image_files = list(self.data_dir.glob("*.jpg")) + \
                                   list(self.data_dir.glob("*.png"))
                self.current_index = 0
                self.batch_size = 1
                self.cache_file = self.data_dir / "calibration.cache"
                
            def get_batch_size(self):
                return self.batch_size
            
            def get_batch(self, names):
                if self.current_index >= len(self.image_files):
                    return None
                
                batch_images = []
                for i in range(self.batch_size):
                    if self.current_index >= len(self.image_files):
                        break
                    
                    img_path = self.image_files[self.current_index]
                    img = cv2.imread(str(img_path))
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    img = cv2.resize(img, self.input_size)
                    img = img.astype(np.float32) / 255.0
                    img = np.transpose(img, (2, 0, 1))
                    batch_images.append(img)
                    self.current_index += 1
                
                if not batch_images:
                    return None
                
                batch = np.stack(batch_images, axis=0)
                return np.ascontiguousarray(batch)
            
            def read_calibration_cache(self):
                if self.cache_file.exists():
                    with open(self.cache_file, 'rb') as f:
                        return f.read()
                return None
            
            def write_calibration_cache(self, cache):
                with open(self.cache_file, 'wb') as f:
                    f.write(cache)
        
        return ImageCalibrator(calibration_data_dir, input_size)


class GPUMemoryManager:
    """
    GPU显存管理器
    实现显存自动回收和监控
    """
    
    def __init__(self, device_id: int = 0, max_memory_fraction: float = 0.8):
        """
        初始化显存管理器
        
        Args:
            device_id: GPU设备ID
            max_memory_fraction: 最大显存使用比例
        """
        self.device_id = device_id
        self.max_memory_fraction = max_memory_fraction
        self._lock = threading.Lock()
        self._allocated_tensors: Dict[int, torch.Tensor] = {}
        self._tensor_counter = 0
        
        if cuda.is_available():
            cuda.set_device(device_id)
            self._total_memory = cuda.get_device_properties(device_id).total_memory
        else:
            self._total_memory = 0
            
    def get_memory_info(self) -> Dict[str, float]:
        """获取显存信息"""
        if not cuda.is_available():
            return {"total_mb": 0, "used_mb": 0, "free_mb": 0, "utilization": 0}
        
        with self._lock:
            total = self._total_memory / (1024 ** 2)
            used = cuda.memory_allocated(self.device_id) / (1024 ** 2)
            cached = cuda.memory_reserved(self.device_id) / (1024 ** 2)
            free = total - cached
            
            return {
                "total_mb": round(total, 2),
                "used_mb": round(used, 2),
                "cached_mb": round(cached, 2),
                "free_mb": round(free, 2),
                "utilization": round(used / total * 100, 2) if total > 0 else 0
            }
    
    def allocate_tensor(
        self, 
        shape: Tuple[int, ...], 
        dtype: torch.dtype = torch.float32
    ) -> Tuple[int, torch.Tensor]:
        """
        分配显存张量
        
        Args:
            shape: 张量形状
            dtype: 数据类型
            
        Returns:
            (tensor_id, tensor)
        """
        with self._lock:
            self._tensor_counter += 1
            tensor_id = self._tensor_counter
            
            tensor = torch.empty(
                shape, 
                dtype=dtype, 
                device=f"cuda:{self.device_id}"
            )
            self._allocated_tensors[tensor_id] = tensor
            
            return tensor_id, tensor
    
    def release_tensor(self, tensor_id: int):
        """释放张量"""
        with self._lock:
            if tensor_id in self._allocated_tensors:
                del self._allocated_tensors[tensor_id]
                
    def clear_cache(self):
        """清理CUDA缓存"""
        with self._lock:
            gc.collect()
            if cuda.is_available():
                cuda.empty_cache()
                cuda.ipc_collect()
                
    def check_memory_pressure(self) -> bool:
        """检查显存压力"""
        info = self.get_memory_info()
        return info["utilization"] > self.max_memory_fraction * 100
    
    def auto_cleanup(self):
        """自动清理（当显存压力大时）"""
        if self.check_memory_pressure():
            logger.warning("显存压力大，执行自动清理")
            self.clear_cache()
            
    def get_max_batch_size(
        self, 
        input_size: Tuple[int, int],
        dtype: torch.dtype = torch.float16
    ) -> int:
        """
        计算最大可用批大小
        
        Args:
            input_size: 输入尺寸
            dtype: 数据类型
            
        Returns:
            最大批大小
        """
        info = self.get_memory_info()
        available_mb = info["free_mb"] * self.max_memory_fraction
        
        bytes_per_element = 2 if dtype == torch.float16 else 4
        single_input_mb = (
            3 * input_size[0] * input_size[1] * bytes_per_element
        ) / (1024 ** 2)
        
        overhead_factor = 3.0
        max_batch = int(available_mb / (single_input_mb * overhead_factor))
        
        return max(1, min(max_batch, 32))


class AsyncInferenceEngine:
    """
    异步推理引擎
    支持TensorRT和ONNXRuntime后端
    实现流水线并行和批处理
    """
    
    def __init__(self, config: InferenceConfig):
        """
        初始化推理引擎
        
        Args:
            config: 推理配置
        """
        self.config = config
        self.engine = None
        self.context = None
        self.memory_manager = GPUMemoryManager(config.device_id)
        
        self._input_queue = queue.Queue(maxsize=config.max_queue_size)
        self._output_queue = queue.Queue(maxsize=config.max_queue_size)
        self._running = False
        self._worker_thread = None
        
        self._input_shape = (
            config.batch_size, 
            3, 
            config.input_size[0], 
            config.input_size[1]
        )
        
        self._buffers = {}
        self._streams = []
        
    def load_engine(self, engine_path: str):
        """
        加载推理引擎
        
        Args:
            engine_path: 引擎文件路径
        """
        path = Path(engine_path)
        
        if path.suffix == '.engine' or path.suffix == '.plan':
            self._load_tensorrt_engine(engine_path)
        elif path.suffix == '.onnx':
            self._load_onnx_engine(engine_path)
        else:
            raise ValueError(f"不支持的引擎格式: {path.suffix}")
            
        self._warmup()
        
    def _load_tensorrt_engine(self, engine_path: str):
        """加载TensorRT引擎"""
        try:
            import tensorrt as trt
            import pycuda.driver as cuda
            import pycuda.autoinit
        except ImportError:
            raise ImportError("请安装TensorRT和PyCUDA")
        
        TRT_LOGGER = trt.Logger(trt.Logger.INFO)
        
        with open(engine_path, 'rb') as f:
            runtime = trt.Runtime(TRT_LOGGER)
            self.engine = runtime.deserialize_cuda_engine(f.read())
            
        self.context = self.engine.create_execution_context()
        
        for i in range(self.config.num_streams):
            stream = cuda.Stream()
            self._streams.append(stream)
            
        self._allocate_buffers()
        
        logger.info(f"TensorRT引擎加载完成: {engine_path}")
        
    def _load_onnx_engine(self, engine_path: str):
        """加载ONNX引擎"""
        try:
            import onnxruntime as ort
        except ImportError:
            raise ImportError("请安装onnxruntime-gpu: pip install onnxruntime-gpu")
        
        providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
        
        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_options.intra_op_num_threads = 4
        sess_options.inter_op_num_threads = 4
        
        self.engine = ort.InferenceSession(
            engine_path,
            sess_options=sess_options,
            providers=providers
        )
        
        self._input_name = self.engine.get_inputs()[0].name
        self._output_names = [o.name for o in self.engine.get_outputs()]
        
        logger.info(f"ONNX引擎加载完成: {engine_path}")
        
    def _allocate_buffers(self):
        """为TensorRT分配GPU缓冲区"""
        import pycuda.driver as cuda_drv
        
        for binding in self.engine:
            shape = self.engine.get_binding_shape(binding)
            dtype = trt.nptype(self.engine.get_binding_dtype(binding))
            size = trt.volume(shape)
            
            host_mem = cuda_drv.pagelocked_empty(size, dtype)
            device_mem = cuda_drv.mem_alloc(host_mem.nbytes)
            
            self._buffers[binding] = {
                'host': host_mem,
                'device': device_mem,
                'shape': shape,
                'dtype': dtype
            }
            
    def _warmup(self):
        """预热引擎"""
        logger.info("开始预热推理引擎...")
        
        dummy_input = np.random.randn(*self._input_shape).astype(np.float32)
        
        for i in range(self.config.warmup_iterations):
            self.infer_sync(dummy_input)
            
        self.memory_manager.clear_cache()
        logger.info("预热完成")
        
    def preprocess(self, image: np.ndarray) -> np.ndarray:
        """
        图像预处理
        
        Args:
            image: BGR格式图像
            
        Returns:
            预处理后的张量
        """
        input_h, input_w = self.config.input_size
        
        img = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        scale = min(input_w / img.shape[1], input_h / img.shape[0])
        new_w = int(img.shape[1] * scale)
        new_h = int(img.shape[0] * scale)
        
        img_resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        
        pad_w = input_w - new_w
        pad_h = input_h - new_h
        top = pad_h // 2
        bottom = pad_h - top
        left = pad_w // 2
        right = pad_w - left
        
        img_padded = cv2.copyMakeBorder(
            img_resized, top, bottom, left, right,
            cv2.BORDER_CONSTANT, value=(114, 114, 114)
        )
        
        img_normalized = img_padded.astype(np.float32) / 255.0
        img_chw = np.transpose(img_normalized, (2, 0, 1))
        img_batch = np.expand_dims(img_chw, axis=0)
        
        self._preprocess_info = {
            'original_shape': image.shape[:2],
            'scale': scale,
            'pad': (left, top)
        }
        
        return np.ascontiguousarray(img_batch)
    
    def postprocess(
        self, 
        outputs: np.ndarray, 
        original_shape: Tuple[int, int]
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        后处理：解析模型输出
        
        Args:
            outputs: 模型原始输出
            original_shape: 原始图像尺寸
            
        Returns:
            (boxes, scores, class_ids)
        """
        if len(outputs.shape) == 3:
            outputs = outputs[0]
            
        predictions = np.transpose(outputs, (1, 0))
        
        boxes = predictions[:, :4]
        scores = predictions[:, 4]
        class_ids = predictions[:, 5].astype(np.int32)
        
        mask = scores > self.config.conf_threshold
        boxes = boxes[mask]
        scores = scores[mask]
        class_ids = class_ids[mask]
        
        if len(boxes) > 0:
            boxes = self._xywh_to_xyxy(boxes)
            boxes = self._scale_boxes(
                boxes, 
                original_shape,
                self.config.input_size,
                self._preprocess_info['scale'],
                self._preprocess_info['pad']
            )
            
            indices = self._nms(
                boxes, scores, 
                self.config.iou_threshold
            )
            boxes = boxes[indices]
            scores = scores[indices]
            class_ids = class_ids[indices]
            
        return boxes, scores, class_ids
    
    def _xywh_to_xyxy(self, boxes: np.ndarray) -> np.ndarray:
        """xywh格式转xyxy格式"""
        xyxy = boxes.copy()
        xyxy[:, 0] = boxes[:, 0] - boxes[:, 2] / 2
        xyxy[:, 1] = boxes[:, 1] - boxes[:, 3] / 2
        xyxy[:, 2] = boxes[:, 0] + boxes[:, 2] / 2
        xyxy[:, 3] = boxes[:, 1] + boxes[:, 3] / 2
        return xyxy
    
    def _scale_boxes(
        self,
        boxes: np.ndarray,
        original_shape: Tuple[int, int],
        input_size: Tuple[int, int],
        scale: float,
        pad: Tuple[int, int]
    ) -> np.ndarray:
        """将框坐标映射回原图"""
        boxes[:, 0] = (boxes[:, 0] - pad[0]) / scale
        boxes[:, 1] = (boxes[:, 1] - pad[1]) / scale
        boxes[:, 2] = (boxes[:, 2] - pad[0]) / scale
        boxes[:, 3] = (boxes[:, 3] - pad[1]) / scale
        
        boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, original_shape[1])
        boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, original_shape[0])
        
        return boxes.astype(np.int32)
    
    def _nms(
        self, 
        boxes: np.ndarray, 
        scores: np.ndarray, 
        iou_threshold: float
    ) -> np.ndarray:
        """非极大值抑制"""
        x1 = boxes[:, 0]
        y1 = boxes[:, 1]
        x2 = boxes[:, 2]
        y2 = boxes[:, 3]
        
        areas = (x2 - x1) * (y2 - y1)
        order = scores.argsort()[::-1]
        
        keep = []
        while order.size > 0:
            i = order[0]
            keep.append(i)
            
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])
            
            w = np.maximum(0, xx2 - xx1)
            h = np.maximum(0, yy2 - yy1)
            inter = w * h
            
            iou = inter / (areas[i] + areas[order[1:]] - inter)
            inds = np.where(iou <= iou_threshold)[0]
            order = order[inds + 1]
            
        return np.array(keep)
    
    def infer_sync(self, input_tensor: np.ndarray) -> np.ndarray:
        """
        同步推理
        
        Args:
            input_tensor: 输入张量
            
        Returns:
            输出张量
        """
        start_time = time.perf_counter()
        
        if hasattr(self, '_input_name'):
            outputs = self.engine.run(
                self._output_names,
                {self._input_name: input_tensor}
            )
            output = outputs[0]
        else:
            output = self._infer_tensorrt(input_tensor)
            
        inference_time = (time.perf_counter() - start_time) * 1000
        
        if inference_time > self.config.target_latency_ms:
            logger.warning(
                f"推理延迟 {inference_time:.2f}ms 超过目标 {self.config.target_latency_ms}ms"
            )
            
        return output
    
    def _infer_tensorrt(self, input_tensor: np.ndarray) -> np.ndarray:
        """TensorRT推理"""
        import pycuda.driver as cuda_drv
        
        stream = self._streams[0]
        
        input_binding = self.engine[0]
        output_binding = self.engine[1]
        
        input_buffer = self._buffers[input_binding]
        output_buffer = self._buffers[output_binding]
        
        np.copyto(input_buffer['host'], input_tensor.ravel())
        
        cuda_drv.memcpy_htod_async(
            input_buffer['device'], 
            input_buffer['host'], 
            stream
        )
        
        self.context.execute_async_v2(
            [input_buffer['device'], output_buffer['device']],
            stream.handle
        )
        
        cuda_drv.memcpy_dtoh_async(
            output_buffer['host'], 
            output_buffer['device'], 
            stream
        )
        
        stream.synchronize()
        
        return output_buffer['host'].reshape(output_buffer['shape'])
    
    def start_async(self):
        """启动异步推理线程"""
        if self._running:
            return
            
        self._running = True
        self._worker_thread = threading.Thread(target=self._async_worker, daemon=True)
        self._worker_thread.start()
        logger.info("异步推理引擎已启动")
        
    def stop_async(self):
        """停止异步推理"""
        self._running = False
        if self._worker_thread:
            self._worker_thread.join(timeout=5.0)
        self.memory_manager.clear_cache()
        logger.info("异步推理引擎已停止")
        
    def _async_worker(self):
        """异步推理工作线程"""
        batch_inputs = []
        batch_metas = []
        
        while self._running:
            try:
                item = self._input_queue.get(timeout=0.1)
                image, callback, meta = item
                
                input_tensor = self.preprocess(image)
                batch_inputs.append(input_tensor)
                batch_metas.append((callback, meta))
                
                if len(batch_inputs) >= self.config.batch_size:
                    self._process_batch(batch_inputs, batch_metas)
                    batch_inputs = []
                    batch_metas = []
                    
            except queue.Empty:
                if batch_inputs:
                    self._process_batch(batch_inputs, batch_metas)
                    batch_inputs = []
                    batch_metas = []
                    
            except Exception as e:
                logger.error(f"异步推理错误: {e}")
                
    def _process_batch(
        self, 
    batch_inputs: List[np.ndarray], 
        batch_metas: List[Tuple]
    ):
        """处理一批推理请求"""
        if len(batch_inputs) == 1:
            batch_tensor = batch_inputs[0]
        else:
            batch_tensor = np.concatenate(batch_inputs, axis=0)
            
        outputs = self.infer_sync(batch_tensor)
        
        for i, (callback, meta) in enumerate(batch_metas):
            if len(batch_inputs) > 1:
                output = outputs[i:i+1]
            else:
                output = outputs
                
            result = DetectionResult(
                boxes=np.empty((0, 4)),
                scores=np.empty(0),
                class_ids=np.empty(0),
                inference_time_ms=0,
                preprocessed_shape=self.config.input_size,
                original_shape=meta.get('original_shape', (1080, 1920))
            )
            
            try:
                boxes, scores, class_ids = self.postprocess(
                    output, 
                    meta['original_shape']
                )
                result.boxes = boxes
                result.scores = scores
                result.class_ids = class_ids
            except Exception as e:
                logger.error(f"后处理错误: {e}")
                
            if callback:
                callback(result)
                
    def submit(
        self, 
        image: np.ndarray, 
        callback: Optional[Callable] = None,
        meta: Optional[Dict] = None
    ):
        """
        提交推理请求
        
        Args:
            image: 输入图像
            callback: 结果回调函数
            meta: 元数据
        """
        if meta is None:
            meta = {'original_shape': image.shape[:2]}
            
        try:
            self._input_queue.put_nowait((image, callback, meta))
        except queue.Full:
            logger.warning("推理队列已满，丢弃帧")
            
    def get_result(self, timeout: float = 1.0) -> Optional[DetectionResult]:
        """获取推理结果"""
        try:
            return self._output_queue.get(timeout=timeout)
        except queue.Empty:
            return None


class InferencePipeline:
    """
    完整推理流水线
    整合预处理、推理、后处理和显存管理
    """
    
    def __init__(self, config: InferenceConfig):
        self.config = config
        self.engine = AsyncInferenceEngine(config)
        self.memory_manager = GPUMemoryManager(config.device_id)
        
        self._frame_count = 0
        self._total_latency = 0
        self._start_time = None
        
    def load_model(self, model_path: str):
        """加载模型"""
        path = Path(model_path)
        
        if path.suffix in ['.engine', '.plan']:
            self.engine.load_engine(model_path)
        elif path.suffix == '.onnx':
            self.engine.load_engine(model_path)
        elif path.suffix == '.pt':
            exporter = ModelExporter(model_path)
            onnx_path = exporter.export_to_onnx(self.config.input_size)
            
            if self.config.engine_type == EngineType.TENSORRT:
                engine_path = exporter.export_to_tensorrt(
                    onnx_path, 
                    self.config.precision,
                    self.config.input_size
                )
                self.engine.load_engine(engine_path)
            else:
                self.engine.load_engine(onnx_path)
        else:
            raise ValueError(f"不支持的模型格式: {path.suffix}")
            
    def start(self):
        """启动流水线"""
        self.engine.start_async()
        self._start_time = time.time()
        
    def stop(self):
        """停止流水线"""
        self.engine.stop_async()
        
    def process_frame(
        self, 
        frame: np.ndarray,
        callback: Optional[Callable] = None
    ) -> Optional[DetectionResult]:
        """
        处理单帧
        
        Args:
            frame: 输入帧
            callback: 结果回调
            
        Returns:
            检测结果（同步模式）
        """
        self._frame_count += 1
        
        if self._frame_count % 100 == 0:
            self.memory_manager.auto_cleanup()
            
        meta = {'original_shape': frame.shape[:2]}
        
        if callback:
            self.engine.submit(frame, callback, meta)
            return None
        else:
            input_tensor = self.engine.preprocess(frame)
            start = time.perf_counter()
            output = self.engine.infer_sync(input_tensor)
            latency = (time.perf_counter() - start) * 1000
            
            self._total_latency += latency
            
            boxes, scores, class_ids = self.engine.postprocess(
                output, frame.shape[:2]
            )
            
            return DetectionResult(
                boxes=boxes,
                scores=scores,
                class_ids=class_ids,
                inference_time_ms=latency,
                preprocessed_shape=self.config.input_size,
                original_shape=frame.shape[:2]
            )
            
    def get_statistics(self) -> Dict[str, Any]:
        """获取统计信息"""
        elapsed = time.time() - self._start_time if self._start_time else 0
        fps = self._frame_count / elapsed if elapsed > 0 else 0
        avg_latency = self._total_latency / self._frame_count if self._frame_count > 0 else 0
        
        mem_info = self.memory_manager.get_memory_info()
        
        return {
            "frames_processed": self._frame_count,
            "elapsed_time_s": round(elapsed, 2),
            "fps": round(fps, 2),
            "avg_latency_ms": round(avg_latency, 2),
            "target_latency_ms": self.config.target_latency_ms,
            "latency_ok": avg_latency <= self.config.target_latency_ms,
            "memory": mem_info
        }


def export_model(
    model_path: str,
    output_dir: str = "exports",
    precision: Precision = Precision.FP16,
    input_size: Tuple[int, int] = (640, 640),
    calibration_data: Optional[str] = None
) -> Dict[str, str]:
    """
    导出模型的便捷函数
    
    Args:
        model_path: 原始模型路径
        output_dir: 输出目录
        precision: 目标精度
        input_size: 输入尺寸
        calibration_data: INT8校准数据目录
        
    Returns:
        导出的模型路径字典
    """
    exporter = ModelExporter(model_path, output_dir)
    
    results = {}
    
    onnx_path = exporter.export_to_onnx(input_size)
    results['onnx'] = onnx_path
    
    if precision in [Precision.FP16, Precision.INT8]:
        engine_path = exporter.export_to_tensorrt(
            onnx_path,
            precision,
            input_size,
            int8_calibration_data=calibration_data
        )
        results[f'tensorrt_{precision.value}'] = engine_path
        
    return results


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    print("=" * 60)
    print("模型部署加速模块测试")
    print("=" * 60)
    
    config = InferenceConfig(
        engine_type=EngineType.TENSORRT,
        precision=Precision.FP16,
        input_size=(640, 640),
        target_latency_ms=15.0
    )
    
    memory_manager = GPUMemoryManager()
    mem_info = memory_manager.get_memory_info()
    print(f"\nGPU显存信息:")
    print(f"  总显存: {mem_info['total_mb']:.2f} MB")
    print(f"  已使用: {mem_info['used_mb']:.2f} MB")
    print(f"  空闲: {mem_info['free_mb']:.2f} MB")
    print(f"  利用率: {mem_info['utilization']:.2f}%")
    
    max_batch = memory_manager.get_max_batch_size((640, 640))
    print(f"\n推荐最大批大小: {max_batch}")
    
    print("\n" + "=" * 60)
    print("使用示例:")
    print("=" * 60)
    print("""
# 导出模型
from deployment import export_model, Precision

paths = export_model(
    model_path="yolov8n.pt",
    output_dir="exports",
    precision=Precision.FP16,
    input_size=(640, 640)
)

# 创建推理流水线
from deployment import InferencePipeline, InferenceConfig, EngineType

config = InferenceConfig(
    engine_type=EngineType.TENSORRT,
    precision=Precision.FP16,
    target_latency_ms=15.0
)

pipeline = InferencePipeline(config)
pipeline.load_model(paths['tensorrt_fp16'])
pipeline.start()

# 处理视频帧
result = pipeline.process_frame(frame)
print(f"检测到 {len(result.boxes)} 个目标")
print(f"推理延迟: {result.inference_time_ms:.2f}ms")

# 获取统计信息
stats = pipeline.get_statistics()
print(f"平均FPS: {stats['fps']}")
print(f"平均延迟: {stats['avg_latency_ms']:.2f}ms")

pipeline.stop()
""")
