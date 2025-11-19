"""
UI Element Map

Merges YOLO detections and OCR results into a unified world-state representation.
Provides structured access to UI elements and text for the agent.
"""

import numpy as np
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, field
import logging
from datetime import datetime

from agents.yolo_detector import Detection as YOLODetection
from agents.ocr_engine import TextDetection


logger = logging.getLogger(__name__)


@dataclass
class UIElement:
    """Unified representation of a UI element (from YOLO or OCR)"""
    element_id: str  # Unique identifier
    element_type: str  # "button", "field", "text", etc.
    class_name: str  # Original class from YOLO or "text"
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2)
    center: Tuple[int, int]  # (cx, cy)
    confidence: float
    text: Optional[str] = None  # Text content if available
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            "id": self.element_id,
            "type": self.element_type,
            "class": self.class_name,
            "bbox": list(self.bbox),
            "center": list(self.center),
            "confidence": self.confidence,
            "text": self.text,
            "metadata": self.metadata
        }

    @property
    def area(self) -> int:
        """Calculate bounding box area"""
        x1, y1, x2, y2 = self.bbox
        return (x2 - x1) * (y2 - y1)

    def contains_point(self, x: int, y: int) -> bool:
        """Check if point is inside element"""
        x1, y1, x2, y2 = self.bbox
        return x1 <= x <= x2 and y1 <= y <= y2

    def overlaps_with(self, other: 'UIElement', iou_threshold: float = 0.3) -> bool:
        """Check if this element overlaps with another"""
        x1_a, y1_a, x2_a, y2_a = self.bbox
        x1_b, y1_b, x2_b, y2_b = other.bbox

        # Calculate intersection
        x1_i = max(x1_a, x1_b)
        y1_i = max(y1_a, y1_b)
        x2_i = min(x2_a, x2_b)
        y2_i = min(y2_a, y2_b)

        if x2_i < x1_i or y2_i < y1_i:
            return False  # No overlap

        intersection = (x2_i - x1_i) * (y2_i - y1_i)
        union = self.area + other.area - intersection

        iou = intersection / union if union > 0 else 0
        return iou >= iou_threshold


@dataclass
class UIElementMap:
    """
    Complete map of all UI elements detected in a frame.
    Combines YOLO detections and OCR results.
    """
    timestamp: datetime
    frame_shape: Tuple[int, int, int]  # (H, W, C)
    elements: Dict[str, UIElement] = field(default_factory=dict)
    text_regions: Dict[str, TextDetection] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def add_yolo_detection(self, detection: YOLODetection, element_id: Optional[str] = None):
        """Add a YOLO detection to the map"""
        if element_id is None:
            element_id = f"yolo_{detection.class_name}_{len(self.elements)}"

        element = UIElement(
            element_id=element_id,
            element_type=self._infer_element_type(detection.class_name),
            class_name=detection.class_name,
            bbox=detection.bbox,
            center=detection.center,
            confidence=detection.confidence,
            metadata={"source": "yolo"}
        )

        self.elements[element_id] = element

    def add_ocr_detection(self, detection: TextDetection, element_id: Optional[str] = None):
        """Add an OCR detection to the map"""
        if element_id is None:
            element_id = f"text_{len(self.text_regions)}"

        # Store in text_regions
        self.text_regions[element_id] = detection

        # Also create a UI element
        element = UIElement(
            element_id=element_id,
            element_type="text",
            class_name="TEXT",
            bbox=detection.bbox,
            center=detection.center,
            confidence=detection.confidence,
            text=detection.text,
            metadata={"source": "ocr"}
        )

        self.elements[element_id] = element

    def _infer_element_type(self, class_name: str) -> str:
        """Infer UI element type from class name"""
        class_lower = class_name.lower()

        if "button" in class_lower or "btn" in class_lower:
            return "button"
        elif "field" in class_lower or "input" in class_lower or "textbox" in class_lower:
            return "input_field"
        elif "menu" in class_lower:
            return "menu"
        elif "icon" in class_lower:
            return "icon"
        elif "dialog" in class_lower or "popup" in class_lower or "modal" in class_lower:
            return "dialog"
        elif "table" in class_lower or "grid" in class_lower:
            return "table"
        elif "status" in class_lower:
            return "status_bar"
        else:
            return "unknown"

    def get_element(self, element_id: str) -> Optional[UIElement]:
        """Get element by ID"""
        return self.elements.get(element_id)

    def find_elements_by_type(self, element_type: str) -> List[UIElement]:
        """Find all elements of a specific type"""
        return [e for e in self.elements.values() if e.element_type == element_type]

    def find_elements_by_class(self, class_name: str) -> List[UIElement]:
        """Find all elements of a specific class"""
        return [e for e in self.elements.values() if e.class_name == class_name]

    def find_element_by_text(self, search_text: str, case_sensitive: bool = False) -> Optional[UIElement]:
        """Find first element containing specific text"""
        for element in self.elements.values():
            if element.text:
                if case_sensitive:
                    if search_text in element.text:
                        return element
                else:
                    if search_text.lower() in element.text.lower():
                        return element
        return None

    def find_all_elements_by_text(self, search_text: str, case_sensitive: bool = False) -> List[UIElement]:
        """Find all elements containing specific text"""
        results = []
        for element in self.elements.values():
            if element.text:
                if case_sensitive:
                    if search_text in element.text:
                        results.append(element)
                else:
                    if search_text.lower() in element.text.lower():
                        results.append(element)
        return results

    def find_element_near(
        self,
        reference_point: Tuple[int, int],
        element_type: Optional[str] = None,
        max_distance: int = 100
    ) -> Optional[UIElement]:
        """Find nearest element to a reference point"""
        ref_x, ref_y = reference_point
        nearest = None
        min_dist = float('inf')

        for element in self.elements.values():
            # Filter by type if specified
            if element_type and element.element_type != element_type:
                continue

            cx, cy = element.center
            dist = ((cx - ref_x) ** 2 + (cy - ref_y) ** 2) ** 0.5

            if dist <= max_distance and dist < min_dist:
                min_dist = dist
                nearest = element

        return nearest

    def find_element_at_point(self, x: int, y: int) -> Optional[UIElement]:
        """Find element containing a specific point"""
        for element in self.elements.values():
            if element.contains_point(x, y):
                return element
        return None

    def get_elements_in_region(
        self,
        region: Tuple[int, int, int, int]
    ) -> List[UIElement]:
        """Get all elements within a region"""
        x1, y1, x2, y2 = region
        results = []

        for element in self.elements.values():
            ex1, ey1, ex2, ey2 = element.bbox

            # Check if element is within region
            if ex1 >= x1 and ey1 >= y1 and ex2 <= x2 and ey2 <= y2:
                results.append(element)

        return results

    def get_text_content(self) -> List[str]:
        """Get all text content from the map"""
        texts = []
        for element in self.elements.values():
            if element.text:
                texts.append(element.text)
        return texts

    def to_dict(self) -> Dict[str, Any]:
        """Convert entire map to dictionary"""
        return {
            "timestamp": self.timestamp.isoformat(),
            "frame_shape": self.frame_shape,
            "elements": {eid: e.to_dict() for eid, e in self.elements.items()},
            "text_regions": {tid: t.to_dict() for tid, t in self.text_regions.items()},
            "metadata": self.metadata,
            "stats": {
                "total_elements": len(self.elements),
                "total_text_regions": len(self.text_regions),
                "element_types": self._get_type_counts()
            }
        }

    def _get_type_counts(self) -> Dict[str, int]:
        """Get count of each element type"""
        counts = {}
        for element in self.elements.values():
            counts[element.element_type] = counts.get(element.element_type, 0) + 1
        return counts

    def get_summary(self) -> str:
        """Get human-readable summary of the UI map"""
        type_counts = self._get_type_counts()
        summary_parts = [f"UI Map ({self.timestamp.strftime('%H:%M:%S')})"]
        summary_parts.append(f"Total elements: {len(self.elements)}")

        if type_counts:
            summary_parts.append("Element types:")
            for etype, count in sorted(type_counts.items()):
                summary_parts.append(f"  - {etype}: {count}")

        texts = self.get_text_content()
        if texts:
            summary_parts.append(f"Text regions: {len(texts)}")
            summary_parts.append(f"Sample text: {', '.join(texts[:5])}")

        return "\n".join(summary_parts)

    def merge_nearby_text(self, max_distance: int = 20):
        """
        Merge nearby text detections that likely belong together.
        Useful for handling multi-line labels or fragmented text.
        """
        text_elements = [e for e in self.elements.values() if e.element_type == "text"]

        # Group nearby text elements
        merged = []
        used = set()

        for i, elem1 in enumerate(text_elements):
            if elem1.element_id in used:
                continue

            # Find nearby text elements
            group = [elem1]
            for j, elem2 in enumerate(text_elements):
                if i != j and elem2.element_id not in used:
                    dist = ((elem1.center[0] - elem2.center[0]) ** 2 +
                            (elem1.center[1] - elem2.center[1]) ** 2) ** 0.5

                    if dist <= max_distance:
                        group.append(elem2)
                        used.add(elem2.element_id)

            if len(group) > 1:
                # Merge the group
                merged_text = " ".join([e.text for e in group if e.text])
                all_bboxes = [e.bbox for e in group]

                # Calculate combined bbox
                x1 = min(b[0] for b in all_bboxes)
                y1 = min(b[1] for b in all_bboxes)
                x2 = max(b[2] for b in all_bboxes)
                y2 = max(b[3] for b in all_bboxes)

                merged_element = UIElement(
                    element_id=f"merged_text_{len(merged)}",
                    element_type="text",
                    class_name="TEXT_MERGED",
                    bbox=(x1, y1, x2, y2),
                    center=((x1 + x2) // 2, (y1 + y2) // 2),
                    confidence=sum(e.confidence for e in group) / len(group),
                    text=merged_text,
                    metadata={"source": "merged", "count": len(group)}
                )

                merged.append(merged_element)

        # Add merged elements back to map
        for merged_elem in merged:
            self.elements[merged_elem.element_id] = merged_elem


class UIElementMapBuilder:
    """
    Builder class for constructing UI element maps from detections.
    """

    def __init__(self):
        """Initialize builder"""
        self.ui_map: Optional[UIElementMap] = None

    def create_map(self, frame: np.ndarray) -> UIElementMap:
        """Create a new empty UI map"""
        self.ui_map = UIElementMap(
            timestamp=datetime.now(),
            frame_shape=frame.shape
        )
        return self.ui_map

    def add_yolo_detections(self, detections: List[YOLODetection]):
        """Add multiple YOLO detections"""
        if self.ui_map is None:
            raise RuntimeError("UI map not created. Call create_map() first.")

        for detection in detections:
            self.ui_map.add_yolo_detection(detection)

    def add_ocr_detections(self, detections: List[TextDetection]):
        """Add multiple OCR detections"""
        if self.ui_map is None:
            raise RuntimeError("UI map not created. Call create_map() first.")

        for detection in detections:
            self.ui_map.add_ocr_detection(detection)

    def build(
        self,
        frame: np.ndarray,
        yolo_detections: List[YOLODetection],
        ocr_detections: List[TextDetection],
        merge_text: bool = True
    ) -> UIElementMap:
        """
        Build complete UI map from detections.

        Args:
            frame: Input frame
            yolo_detections: YOLO detections
            ocr_detections: OCR detections
            merge_text: Whether to merge nearby text

        Returns:
            Complete UIElementMap
        """
        ui_map = self.create_map(frame)
        self.add_yolo_detections(yolo_detections)
        self.add_ocr_detections(ocr_detections)

        if merge_text:
            ui_map.merge_nearby_text()

        logger.info(f"Built UI map with {len(ui_map.elements)} elements")
        return ui_map
