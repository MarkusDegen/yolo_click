"""
YOLO Detection Engine

Detects UI elements in screenshots using YOLO models.
Supports YOLOv8, YOLOv10, and custom trained models.
"""

import numpy as np
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
import logging
from pathlib import Path

try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False


logger = logging.getLogger(__name__)


@dataclass
class Detection:
    """Represents a single UI element detection"""
    class_name: str
    class_id: int
    confidence: float
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2)
    center: Tuple[int, int]  # (cx, cy)

    def to_dict(self) -> Dict[str, Any]:
        """Convert detection to dictionary"""
        return {
            "class": self.class_name,
            "class_id": self.class_id,
            "confidence": self.confidence,
            "bbox": list(self.bbox),
            "center": list(self.center)
        }

    @property
    def area(self) -> int:
        """Calculate bounding box area"""
        x1, y1, x2, y2 = self.bbox
        return (x2 - x1) * (y2 - y1)

    @property
    def width(self) -> int:
        """Bounding box width"""
        return self.bbox[2] - self.bbox[0]

    @property
    def height(self) -> int:
        """Bounding box height"""
        return self.bbox[3] - self.bbox[1]


@dataclass
class YOLOConfig:
    """Configuration for YOLO detector"""
    model_path: str  # Path to YOLO model weights (.pt file)
    confidence_threshold: float = 0.5  # Minimum confidence for detections
    iou_threshold: float = 0.45  # IoU threshold for NMS
    device: str = "cpu"  # "cpu", "cuda", or "mps"
    imgsz: int = 640  # Image size for inference
    max_det: int = 100  # Maximum detections per image
    half_precision: bool = False  # Use FP16 inference (GPU only)


class YOLODetector:
    """
    YOLO-based UI element detector.

    Detects buttons, text fields, icons, dialogs, and other UI elements
    in screenshots of legacy applications.
    """

    def __init__(self, config: YOLOConfig):
        """
        Initialize YOLO detector.

        Args:
            config: YOLOConfig object with model settings
        """
        self.config = config
        self.model = None
        self.class_names = {}

        self._load_model()

    def _load_model(self):
        """Load YOLO model from file"""
        if not YOLO_AVAILABLE:
            raise RuntimeError(
                "Ultralytics YOLO not available. Install with: pip install ultralytics"
            )

        model_path = Path(self.config.model_path)
        if not model_path.exists():
            raise FileNotFoundError(f"Model not found at: {model_path}")

        logger.info(f"Loading YOLO model from {model_path}")
        self.model = YOLO(str(model_path))

        # Extract class names
        if hasattr(self.model, 'names'):
            self.class_names = self.model.names
            logger.info(f"Loaded {len(self.class_names)} classes: {list(self.class_names.values())}")
        else:
            logger.warning("Could not extract class names from model")

        # Move to device
        if self.config.device != "cpu":
            self.model.to(self.config.device)

        logger.info(f"YOLO model loaded successfully on {self.config.device}")

    def detect(self, frame: np.ndarray) -> List[Detection]:
        """
        Detect UI elements in a frame.

        Args:
            frame: Input image as numpy array (H, W, 3) in RGB format

        Returns:
            List of Detection objects
        """
        if self.model is None:
            raise RuntimeError("Model not loaded")

        try:
            # Run inference
            results = self.model.predict(
                frame,
                conf=self.config.confidence_threshold,
                iou=self.config.iou_threshold,
                device=self.config.device,
                imgsz=self.config.imgsz,
                max_det=self.config.max_det,
                half=self.config.half_precision,
                verbose=False
            )

            # Parse results
            detections = []
            if len(results) > 0:
                result = results[0]  # First image in batch

                if result.boxes is not None and len(result.boxes) > 0:
                    boxes = result.boxes.xyxy.cpu().numpy()  # (x1, y1, x2, y2)
                    confidences = result.boxes.conf.cpu().numpy()
                    class_ids = result.boxes.cls.cpu().numpy().astype(int)

                    for box, conf, class_id in zip(boxes, confidences, class_ids):
                        x1, y1, x2, y2 = box.astype(int)
                        cx = int((x1 + x2) / 2)
                        cy = int((y1 + y2) / 2)

                        class_name = self.class_names.get(class_id, f"class_{class_id}")

                        detection = Detection(
                            class_name=class_name,
                            class_id=class_id,
                            confidence=float(conf),
                            bbox=(x1, y1, x2, y2),
                            center=(cx, cy)
                        )
                        detections.append(detection)

            logger.debug(f"Detected {len(detections)} elements")
            return detections

        except Exception as e:
            logger.error(f"Detection failed: {e}")
            return []

    def detect_by_class(self, frame: np.ndarray, class_name: str) -> List[Detection]:
        """
        Detect only specific class of UI elements.

        Args:
            frame: Input image
            class_name: Name of class to detect (e.g., "OK_BUTTON")

        Returns:
            List of detections for the specified class
        """
        all_detections = self.detect(frame)
        return [d for d in all_detections if d.class_name == class_name]

    def find_best_match(
        self,
        frame: np.ndarray,
        class_name: str,
        min_confidence: float = 0.7
    ) -> Optional[Detection]:
        """
        Find the best (highest confidence) detection for a class.

        Args:
            frame: Input image
            class_name: Class to search for
            min_confidence: Minimum confidence threshold

        Returns:
            Best detection or None if not found
        """
        detections = self.detect_by_class(frame, class_name)

        # Filter by minimum confidence
        detections = [d for d in detections if d.confidence >= min_confidence]

        if not detections:
            return None

        # Return highest confidence detection
        return max(detections, key=lambda d: d.confidence)

    def find_element_near(
        self,
        frame: np.ndarray,
        class_name: str,
        reference_point: Tuple[int, int],
        max_distance: int = 100
    ) -> Optional[Detection]:
        """
        Find element of a specific class near a reference point.

        Args:
            frame: Input image
            class_name: Class to search for
            reference_point: (x, y) reference point
            max_distance: Maximum distance from reference point

        Returns:
            Nearest detection within max_distance, or None
        """
        detections = self.detect_by_class(frame, class_name)

        if not detections:
            return None

        # Calculate distances
        ref_x, ref_y = reference_point
        nearest = None
        min_dist = float('inf')

        for detection in detections:
            cx, cy = detection.center
            dist = ((cx - ref_x) ** 2 + (cy - ref_y) ** 2) ** 0.5

            if dist <= max_distance and dist < min_dist:
                min_dist = dist
                nearest = detection

        return nearest

    def get_all_classes(self) -> Dict[int, str]:
        """Get all available class names"""
        return self.class_names.copy()

    def visualize_detections(
        self,
        frame: np.ndarray,
        detections: List[Detection],
        show_labels: bool = True,
        show_confidence: bool = True
    ) -> np.ndarray:
        """
        Draw detections on frame for visualization.

        Args:
            frame: Input image
            detections: List of detections to draw
            show_labels: Whether to show class labels
            show_confidence: Whether to show confidence scores

        Returns:
            Annotated image
        """
        import cv2

        annotated = frame.copy()

        for det in detections:
            x1, y1, x2, y2 = det.bbox

            # Draw bounding box
            color = self._get_class_color(det.class_id)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

            # Draw label
            if show_labels or show_confidence:
                label_parts = []
                if show_labels:
                    label_parts.append(det.class_name)
                if show_confidence:
                    label_parts.append(f"{det.confidence:.2f}")

                label = " ".join(label_parts)

                # Draw background for text
                (label_w, label_h), _ = cv2.getTextSize(
                    label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
                )
                cv2.rectangle(
                    annotated,
                    (x1, y1 - label_h - 10),
                    (x1 + label_w, y1),
                    color,
                    -1
                )
                cv2.putText(
                    annotated,
                    label,
                    (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    1
                )

        return annotated

    def _get_class_color(self, class_id: int) -> Tuple[int, int, int]:
        """Generate consistent color for each class"""
        # Simple hash-based color generation
        np.random.seed(class_id)
        color = tuple(np.random.randint(0, 255, 3).tolist())
        return color

    def get_stats(self, detections: List[Detection]) -> Dict[str, Any]:
        """
        Get statistics about detections.

        Args:
            detections: List of detections

        Returns:
            Dictionary with statistics
        """
        if not detections:
            return {
                "total_detections": 0,
                "classes": {},
                "avg_confidence": 0.0
            }

        class_counts = {}
        total_conf = 0.0

        for det in detections:
            class_counts[det.class_name] = class_counts.get(det.class_name, 0) + 1
            total_conf += det.confidence

        return {
            "total_detections": len(detections),
            "classes": class_counts,
            "avg_confidence": total_conf / len(detections) if detections else 0.0
        }
