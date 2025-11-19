"""
OCR Engine

Handles text recognition from UI screenshots.
Supports PaddleOCR (preferred) and Tesseract as fallback.
"""

import numpy as np
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
import logging
from enum import Enum

try:
    from paddleocr import PaddleOCR
    PADDLE_AVAILABLE = True
except ImportError:
    PADDLE_AVAILABLE = False

try:
    import pytesseract
    TESSERACT_AVAILABLE = True
except ImportError:
    TESSERACT_AVAILABLE = False


logger = logging.getLogger(__name__)


class OCREngine(Enum):
    """Available OCR engines"""
    PADDLE = "paddle"
    TESSERACT = "tesseract"


@dataclass
class TextDetection:
    """Represents detected text in the image"""
    text: str
    confidence: float
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2)
    center: Tuple[int, int]  # (cx, cy)
    polygon: Optional[List[Tuple[int, int]]] = None  # Original polygon points

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            "text": self.text,
            "confidence": self.confidence,
            "bbox": list(self.bbox),
            "center": list(self.center),
            "polygon": self.polygon
        }

    @property
    def area(self) -> int:
        """Calculate bounding box area"""
        x1, y1, x2, y2 = self.bbox
        return (x2 - x1) * (y2 - y1)


@dataclass
class OCRConfig:
    """Configuration for OCR engine"""
    engine: OCREngine = OCREngine.PADDLE
    language: str = "en"  # Language code
    use_gpu: bool = False
    confidence_threshold: float = 0.5
    show_log: bool = False


class OCRReader:
    """
    OCR reader that supports multiple engines for text recognition.
    """

    def __init__(self, config: OCRConfig):
        """
        Initialize OCR reader.

        Args:
            config: OCRConfig object with OCR settings
        """
        self.config = config
        self.engine = None

        if config.engine == OCREngine.PADDLE:
            self._initialize_paddle()
        elif config.engine == OCREngine.TESSERACT:
            self._initialize_tesseract()
        else:
            raise ValueError(f"Unknown OCR engine: {config.engine}")

    def _initialize_paddle(self):
        """Initialize PaddleOCR"""
        if not PADDLE_AVAILABLE:
            raise RuntimeError(
                "PaddleOCR not available. Install with: pip install paddleocr paddlepaddle"
            )

        logger.info("Initializing PaddleOCR...")
        self.engine = PaddleOCR(
            use_angle_cls=True,
            lang=self.config.language,
            use_gpu=self.config.use_gpu,
            show_log=self.config.show_log
        )
        logger.info("PaddleOCR initialized successfully")

    def _initialize_tesseract(self):
        """Initialize Tesseract"""
        if not TESSERACT_AVAILABLE:
            raise RuntimeError(
                "pytesseract not available. Install with: pip install pytesseract"
            )

        logger.info("Using Tesseract OCR")
        self.engine = "tesseract"  # Marker

    def read_text(self, frame: np.ndarray) -> List[TextDetection]:
        """
        Read text from image.

        Args:
            frame: Input image as numpy array (H, W, 3) in RGB format

        Returns:
            List of TextDetection objects
        """
        if self.config.engine == OCREngine.PADDLE:
            return self._read_paddle(frame)
        elif self.config.engine == OCREngine.TESSERACT:
            return self._read_tesseract(frame)
        else:
            return []

    def _read_paddle(self, frame: np.ndarray) -> List[TextDetection]:
        """Read text using PaddleOCR"""
        try:
            # Run OCR
            results = self.engine.ocr(frame, cls=True)

            detections = []
            if results and results[0]:
                for line in results[0]:
                    # PaddleOCR returns: [[[x1,y1], [x2,y2], [x3,y3], [x4,y4]], (text, confidence)]
                    if len(line) >= 2:
                        polygon = line[0]
                        text_info = line[1]

                        if isinstance(text_info, (list, tuple)) and len(text_info) >= 2:
                            text = text_info[0]
                            confidence = text_info[1]

                            # Convert polygon to bbox
                            polygon_array = np.array(polygon)
                            x1 = int(polygon_array[:, 0].min())
                            y1 = int(polygon_array[:, 1].min())
                            x2 = int(polygon_array[:, 0].max())
                            y2 = int(polygon_array[:, 1].max())

                            cx = int((x1 + x2) / 2)
                            cy = int((y1 + y2) / 2)

                            # Filter by confidence
                            if confidence >= self.config.confidence_threshold:
                                detection = TextDetection(
                                    text=text,
                                    confidence=confidence,
                                    bbox=(x1, y1, x2, y2),
                                    center=(cx, cy),
                                    polygon=[(int(p[0]), int(p[1])) for p in polygon]
                                )
                                detections.append(detection)

            logger.debug(f"OCR detected {len(detections)} text regions")
            return detections

        except Exception as e:
            logger.error(f"PaddleOCR failed: {e}")
            return []

    def _read_tesseract(self, frame: np.ndarray) -> List[TextDetection]:
        """Read text using Tesseract"""
        try:
            # Convert RGB to BGR for pytesseract
            import cv2
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

            # Get detailed data
            data = pytesseract.image_to_data(
                frame_bgr,
                output_type=pytesseract.Output.DICT,
                lang=self.config.language
            )

            detections = []
            n_boxes = len(data['text'])

            for i in range(n_boxes):
                text = data['text'][i].strip()
                conf = float(data['conf'][i]) / 100.0  # Normalize to 0-1

                if text and conf >= self.config.confidence_threshold:
                    x = data['left'][i]
                    y = data['top'][i]
                    w = data['width'][i]
                    h = data['height'][i]

                    x1, y1 = x, y
                    x2, y2 = x + w, y + h
                    cx = int((x1 + x2) / 2)
                    cy = int((y1 + y2) / 2)

                    detection = TextDetection(
                        text=text,
                        confidence=conf,
                        bbox=(x1, y1, x2, y2),
                        center=(cx, cy)
                    )
                    detections.append(detection)

            logger.debug(f"Tesseract detected {len(detections)} text regions")
            return detections

        except Exception as e:
            logger.error(f"Tesseract failed: {e}")
            return []

    def find_text(
        self,
        frame: np.ndarray,
        search_text: str,
        case_sensitive: bool = False
    ) -> List[TextDetection]:
        """
        Find specific text in the image.

        Args:
            frame: Input image
            search_text: Text to search for
            case_sensitive: Whether to match case

        Returns:
            List of matching text detections
        """
        all_text = self.read_text(frame)

        if case_sensitive:
            matches = [d for d in all_text if search_text in d.text]
        else:
            search_lower = search_text.lower()
            matches = [d for d in all_text if search_lower in d.text.lower()]

        return matches

    def extract_text_near(
        self,
        frame: np.ndarray,
        reference_point: Tuple[int, int],
        max_distance: int = 100
    ) -> List[TextDetection]:
        """
        Extract text near a reference point.

        Args:
            frame: Input image
            reference_point: (x, y) reference point
            max_distance: Maximum distance from reference point

        Returns:
            List of text detections within max_distance
        """
        all_text = self.read_text(frame)

        ref_x, ref_y = reference_point
        nearby = []

        for detection in all_text:
            cx, cy = detection.center
            dist = ((cx - ref_x) ** 2 + (cy - ref_y) ** 2) ** 0.5

            if dist <= max_distance:
                nearby.append(detection)

        return nearby

    def extract_all_text(self, frame: np.ndarray) -> str:
        """
        Extract all text as a single string.

        Args:
            frame: Input image

        Returns:
            Concatenated text
        """
        detections = self.read_text(frame)
        texts = [d.text for d in detections]
        return " ".join(texts)

    def visualize_text(
        self,
        frame: np.ndarray,
        detections: List[TextDetection],
        show_text: bool = True,
        show_confidence: bool = False
    ) -> np.ndarray:
        """
        Draw text detections on frame for visualization.

        Args:
            frame: Input image
            detections: List of text detections
            show_text: Whether to show detected text
            show_confidence: Whether to show confidence scores

        Returns:
            Annotated image
        """
        import cv2

        annotated = frame.copy()

        for det in detections:
            # Draw bounding box
            x1, y1, x2, y2 = det.bbox
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)

            # Draw polygon if available
            if det.polygon:
                pts = np.array(det.polygon, dtype=np.int32)
                cv2.polylines(annotated, [pts], True, (255, 0, 0), 2)

            # Draw label
            if show_text or show_confidence:
                label_parts = []
                if show_text:
                    label_parts.append(det.text[:30])  # Truncate long text
                if show_confidence:
                    label_parts.append(f"{det.confidence:.2f}")

                label = " ".join(label_parts)

                cv2.putText(
                    annotated,
                    label,
                    (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 0),
                    1
                )

        return annotated

    def get_region_text(
        self,
        frame: np.ndarray,
        region: Tuple[int, int, int, int]
    ) -> str:
        """
        Extract text from a specific region.

        Args:
            frame: Input image
            region: (x1, y1, x2, y2) region to extract text from

        Returns:
            Extracted text as string
        """
        x1, y1, x2, y2 = region
        cropped = frame[y1:y2, x1:x2]

        detections = self.read_text(cropped)
        texts = [d.text for d in detections]
        return " ".join(texts)
