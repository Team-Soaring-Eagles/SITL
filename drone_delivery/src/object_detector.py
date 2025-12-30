"""
Object Detector Module
----------------------
Camera capture and ONNX model inference for object detection.
Designed for 720p camera on Raspberry Pi 5.
"""

import cv2
import numpy as np
import logging
import time
from typing import List, Tuple, Optional, Callable
from dataclasses import dataclass
from pathlib import Path

try:
    import onnxruntime as ort
    ONNX_AVAILABLE = True
except ImportError:
    ONNX_AVAILABLE = False

logger = logging.getLogger(__name__)


@dataclass
class Detection:
    """A detected object."""
    class_id: int
    class_name: str
    confidence: float
    bbox: Tuple[int, int, int, int]  # x1, y1, x2, y2 in pixels
    center_x: int  # Center x in pixels
    center_y: int  # Center y in pixels
    timestamp: float  # Detection timestamp


class ObjectDetector:
    """
    Object detector using ONNX model for inference.
    Captures from camera and runs detection.
    """
    
    def __init__(
        self,
        model_path: str,
        class_names: List[str],
        input_size: int = 640,
        confidence_threshold: float = 0.5,
        nms_threshold: float = 0.4,
        camera_device: int = 0,
        camera_width: int = 1280,
        camera_height: int = 720
    ):
        """
        Initialize object detector.
        
        Args:
            model_path: Path to ONNX model file
            class_names: List of class names the model detects
            input_size: Model input size (e.g., 640 for YOLOv8)
            confidence_threshold: Minimum confidence score
            nms_threshold: Non-max suppression threshold
            camera_device: Camera device ID
            camera_width: Camera capture width
            camera_height: Camera capture height
        """
        self.model_path = model_path
        self.class_names = class_names
        self.input_size = input_size
        self.confidence_threshold = confidence_threshold
        self.nms_threshold = nms_threshold
        self.camera_device = camera_device
        self.camera_width = camera_width
        self.camera_height = camera_height
        
        self.session: Optional[ort.InferenceSession] = None
        self.cap: Optional[cv2.VideoCapture] = None
        self._detection_callback: Optional[Callable[[Detection, np.ndarray], None]] = None
        self._running = False
        
    def load_model(self) -> bool:
        """
        Load the ONNX model for inference.
        
        Returns:
            True if model loaded successfully
        """
        if not ONNX_AVAILABLE:
            logger.error("ONNX Runtime not installed. Run: pip install onnxruntime")
            return False
            
        if not Path(self.model_path).exists():
            logger.error(f"Model file not found: {self.model_path}")
            return False
        
        try:
            # Use CPU execution provider (works well on Pi 5)
            # For GPU acceleration, add 'CUDAExecutionProvider' or 'TensorrtExecutionProvider'
            providers = ['CPUExecutionProvider']
            
            self.session = ort.InferenceSession(
                self.model_path,
                providers=providers
            )
            
            # Log model info
            input_info = self.session.get_inputs()[0]
            output_info = self.session.get_outputs()[0]
            logger.info(f"Model loaded: {self.model_path}")
            logger.info(f"Input: {input_info.name}, shape: {input_info.shape}")
            logger.info(f"Output: {output_info.name}, shape: {output_info.shape}")
            
            return True
            
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            return False
    
    def init_camera(self) -> bool:
        """
        Initialize camera capture.
        
        Returns:
            True if camera initialized successfully
        """
        try:
            self.cap = cv2.VideoCapture(self.camera_device)
            
            # Set camera properties for 720p
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.camera_width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.camera_height)
            self.cap.set(cv2.CAP_PROP_FPS, 30)
            
            # Check if camera opened
            if not self.cap.isOpened():
                logger.error("Failed to open camera")
                return False
            
            # Read a test frame
            ret, frame = self.cap.read()
            if not ret:
                logger.error("Failed to read from camera")
                return False
            
            actual_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            actual_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            logger.info(f"Camera initialized: {actual_width}x{actual_height}")
            
            return True
            
        except Exception as e:
            logger.error(f"Failed to init camera: {e}")
            return False
    
    def release_camera(self):
        """Release camera resources."""
        if self.cap:
            self.cap.release()
            self.cap = None
            logger.info("Camera released")
    
    def capture_frame(self) -> Optional[np.ndarray]:
        """
        Capture a single frame from camera.
        
        Returns:
            Frame as numpy array or None
        """
        if not self.cap:
            return None
            
        ret, frame = self.cap.read()
        if ret:
            return frame
        return None
    
    def preprocess_frame(self, frame: np.ndarray) -> np.ndarray:
        """
        Preprocess frame for YOLO-style model input.
        
        Args:
            frame: BGR frame from camera
            
        Returns:
            Preprocessed tensor ready for inference
        """
        # Resize to model input size
        input_frame = cv2.resize(frame, (self.input_size, self.input_size))
        
        # Convert BGR to RGB
        input_frame = cv2.cvtColor(input_frame, cv2.COLOR_BGR2RGB)
        
        # Normalize to 0-1
        input_frame = input_frame.astype(np.float32) / 255.0
        
        # Transpose to NCHW format (batch, channels, height, width)
        input_frame = input_frame.transpose(2, 0, 1)
        input_frame = np.expand_dims(input_frame, axis=0)
        
        return input_frame
    
    def postprocess_output(
        self,
        output: np.ndarray,
        original_width: int,
        original_height: int
    ) -> List[Detection]:
        """
        Postprocess YOLO-style model output.
        
        Args:
            output: Raw model output
            original_width: Original frame width
            original_height: Original frame height
            
        Returns:
            List of Detection objects
        """
        detections = []
        
        # YOLO output format: [batch, num_detections, 5+num_classes]
        # or transposed: [batch, 5+num_classes, num_detections]
        
        output = output[0]  # Remove batch dimension
        
        # Handle different output formats
        if output.shape[0] < output.shape[1]:
            # Format: [5+classes, detections] -> transpose to [detections, 5+classes]
            output = output.T
        
        # Scale factors for converting back to original resolution
        scale_x = original_width / self.input_size
        scale_y = original_height / self.input_size
        
        boxes = []
        confidences = []
        class_ids = []
        
        for detection in output:
            # YOLO format: [cx, cy, w, h, conf, class_scores...]
            # or: [cx, cy, w, h, class_scores...] (conf is max class score)
            
            if len(detection) == 5 + len(self.class_names):
                # With separate confidence
                cx, cy, w, h, obj_conf = detection[:5]
                class_scores = detection[5:]
            else:
                # Without separate confidence
                cx, cy, w, h = detection[:4]
                class_scores = detection[4:]
                obj_conf = 1.0
            
            # Get best class
            class_id = np.argmax(class_scores)
            class_conf = class_scores[class_id]
            confidence = float(obj_conf * class_conf)
            
            if confidence < self.confidence_threshold:
                continue
            
            # Convert center format to corner format
            x1 = int((cx - w / 2) * scale_x)
            y1 = int((cy - h / 2) * scale_y)
            x2 = int((cx + w / 2) * scale_x)
            y2 = int((cy + h / 2) * scale_y)
            
            # Clamp to image bounds
            x1 = max(0, min(x1, original_width))
            y1 = max(0, min(y1, original_height))
            x2 = max(0, min(x2, original_width))
            y2 = max(0, min(y2, original_height))
            
            boxes.append([x1, y1, x2 - x1, y2 - y1])  # NMS expects x,y,w,h
            confidences.append(confidence)
            class_ids.append(int(class_id))
        
        # Apply Non-Maximum Suppression
        if boxes:
            indices = cv2.dnn.NMSBoxes(
                boxes, confidences, 
                self.confidence_threshold, 
                self.nms_threshold
            )
            
            if len(indices) > 0:
                # Handle both old and new OpenCV versions
                if isinstance(indices, tuple):
                    indices = indices[0]
                indices = indices.flatten() if hasattr(indices, 'flatten') else indices
                
                for i in indices:
                    x, y, w, h = boxes[i]
                    detections.append(Detection(
                        class_id=class_ids[i],
                        class_name=self.class_names[class_ids[i]] if class_ids[i] < len(self.class_names) else "unknown",
                        confidence=confidences[i],
                        bbox=(x, y, x + w, y + h),
                        center_x=x + w // 2,
                        center_y=y + h // 2,
                        timestamp=time.time()
                    ))
        
        return detections
    
    def detect(self, frame: np.ndarray) -> List[Detection]:
        """
        Run detection on a frame.
        
        Args:
            frame: BGR frame from camera
            
        Returns:
            List of Detection objects
        """
        if not self.session:
            logger.error("Model not loaded")
            return []
        
        # Get original dimensions
        original_height, original_width = frame.shape[:2]
        
        # Preprocess
        input_tensor = self.preprocess_frame(frame)
        
        # Run inference
        input_name = self.session.get_inputs()[0].name
        output = self.session.run(None, {input_name: input_tensor})[0]
        
        # Postprocess
        detections = self.postprocess_output(output, original_width, original_height)
        
        return detections
    
    def set_detection_callback(
        self, 
        callback: Callable[[Detection, np.ndarray], None]
    ):
        """
        Set callback for when objects are detected.
        
        Args:
            callback: Function called with (Detection, frame) for each detection
        """
        self._detection_callback = callback
    
    def run_continuous_detection(self, save_detections: bool = False, save_dir: str = "detections"):
        """
        Run continuous detection loop.
        
        Args:
            save_detections: Whether to save detection images
            save_dir: Directory to save detection images
        """
        if save_detections:
            Path(save_dir).mkdir(parents=True, exist_ok=True)
        
        self._running = True
        logger.info("Starting continuous detection...")
        
        frame_count = 0
        fps_start = time.time()
        
        while self._running:
            frame = self.capture_frame()
            if frame is None:
                continue
            
            detections = self.detect(frame)
            frame_count += 1
            
            # Calculate FPS every 30 frames
            if frame_count % 30 == 0:
                elapsed = time.time() - fps_start
                fps = frame_count / elapsed
                logger.debug(f"Detection FPS: {fps:.1f}")
            
            # Process detections
            for det in detections:
                logger.info(
                    f"Detected: {det.class_name} ({det.confidence:.2f}) "
                    f"at ({det.center_x}, {det.center_y})"
                )
                
                if self._detection_callback:
                    self._detection_callback(det, frame)
                
                if save_detections:
                    self._save_detection(frame, det, save_dir)
    
    def stop_detection(self):
        """Stop continuous detection loop."""
        self._running = False
    
    def _save_detection(self, frame: np.ndarray, detection: Detection, save_dir: str):
        """Save detection image with bounding box."""
        # Draw bounding box
        x1, y1, x2, y2 = detection.bbox
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        
        # Draw label
        label = f"{detection.class_name}: {detection.confidence:.2f}"
        cv2.putText(frame, label, (x1, y1 - 10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        # Save
        filename = f"{save_dir}/det_{int(detection.timestamp * 1000)}.jpg"
        cv2.imwrite(filename, frame)
    
    def draw_detections(self, frame: np.ndarray, detections: List[Detection]) -> np.ndarray:
        """
        Draw bounding boxes on frame.
        
        Args:
            frame: Original frame
            detections: List of detections
            
        Returns:
            Frame with drawn bounding boxes
        """
        frame_copy = frame.copy()
        
        for det in detections:
            x1, y1, x2, y2 = det.bbox
            
            # Draw box
            cv2.rectangle(frame_copy, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Draw label
            label = f"{det.class_name}: {det.confidence:.2f}"
            label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
            cv2.rectangle(frame_copy, (x1, y1 - label_size[1] - 10), 
                         (x1 + label_size[0], y1), (0, 255, 0), -1)
            cv2.putText(frame_copy, label, (x1, y1 - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
            
            # Draw center point
            cv2.circle(frame_copy, (det.center_x, det.center_y), 5, (0, 0, 255), -1)
        
        return frame_copy


class MockObjectDetector(ObjectDetector):
    """
    Mock detector for testing without camera/model.
    Generates fake detections at random positions.
    """
    
    def __init__(self, frame_width: int = 1280, frame_height: int = 720):
        super().__init__(
            model_path="",
            class_names=["target"],
            camera_width=frame_width,
            camera_height=frame_height
        )
        self.frame_width = frame_width
        self.frame_height = frame_height
        self._detection_count = 0
    
    def load_model(self) -> bool:
        logger.info("Using mock detector - no model loaded")
        return True
    
    def init_camera(self) -> bool:
        logger.info("Using mock camera")
        return True
    
    def capture_frame(self) -> Optional[np.ndarray]:
        # Return a random color frame
        frame = np.random.randint(0, 50, (self.frame_height, self.frame_width, 3), dtype=np.uint8)
        return frame
    
    def detect(self, frame: np.ndarray) -> List[Detection]:
        self._detection_count += 1
        
        # Generate a detection every 50 frames
        if self._detection_count % 50 == 0:
            cx = np.random.randint(200, self.frame_width - 200)
            cy = np.random.randint(200, self.frame_height - 200)
            w, h = 100, 100
            
            return [Detection(
                class_id=0,
                class_name="target",
                confidence=0.85,
                bbox=(cx - w//2, cy - h//2, cx + w//2, cy + h//2),
                center_x=cx,
                center_y=cy,
                timestamp=time.time()
            )]
        
        return []
