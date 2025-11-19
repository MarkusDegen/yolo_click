"""
Screen Capture Module

Handles screen capture from various sources:
- Local desktop (using mss)
- Remote desktop (RDP/VNC)
- Virtual machines

Provides consistent frame output for YOLO processing.
"""

import time
import numpy as np
from typing import Optional, Tuple, Dict, Any
from dataclasses import dataclass
from enum import Enum
import logging

try:
    import mss
    MSS_AVAILABLE = True
except ImportError:
    MSS_AVAILABLE = False

try:
    from PIL import Image
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False


logger = logging.getLogger(__name__)


class CaptureMode(Enum):
    """Screen capture modes"""
    LOCAL = "local"
    RDP = "rdp"
    VNC = "vnc"
    CITRIX = "citrix"


@dataclass
class CaptureConfig:
    """Configuration for screen capture"""
    mode: CaptureMode = CaptureMode.LOCAL
    monitor: int = 1  # Which monitor to capture (1-indexed)
    fps: int = 10  # Target frames per second
    resize_width: Optional[int] = None  # Resize to this width (maintains aspect ratio)
    resize_height: Optional[int] = None  # Resize to this height
    region: Optional[Tuple[int, int, int, int]] = None  # (x, y, width, height) - capture specific region


class ScreenCapture:
    """
    Main screen capture class supporting multiple capture modes.
    """

    def __init__(self, config: CaptureConfig):
        """
        Initialize screen capture with given configuration.

        Args:
            config: CaptureConfig object with capture settings
        """
        self.config = config
        self.sct = None
        self.monitor_info = None
        self._last_capture_time = 0
        self._min_frame_time = 1.0 / config.fps if config.fps > 0 else 0

        if config.mode == CaptureMode.LOCAL:
            self._initialize_local_capture()
        else:
            raise NotImplementedError(f"Capture mode {config.mode} not yet implemented")

    def _initialize_local_capture(self):
        """Initialize local desktop capture using mss"""
        if not MSS_AVAILABLE:
            raise RuntimeError("mss library not available. Install with: pip install mss")

        self.sct = mss.mss()

        # Get monitor information
        monitors = self.sct.monitors
        if self.config.monitor >= len(monitors):
            logger.warning(f"Monitor {self.config.monitor} not found, using primary monitor")
            self.config.monitor = 1

        self.monitor_info = monitors[self.config.monitor]
        logger.info(f"Initialized capture for monitor {self.config.monitor}: {self.monitor_info}")

    def capture_frame(self) -> Optional[np.ndarray]:
        """
        Capture a single frame from the screen.

        Returns:
            numpy array (H, W, 3) in RGB format, or None if capture failed
        """
        # Rate limiting
        current_time = time.time()
        elapsed = current_time - self._last_capture_time
        if elapsed < self._min_frame_time:
            time.sleep(self._min_frame_time - elapsed)

        try:
            if self.config.mode == CaptureMode.LOCAL:
                return self._capture_local_frame()
            else:
                raise NotImplementedError(f"Capture mode {self.config.mode} not implemented")
        except Exception as e:
            logger.error(f"Frame capture failed: {e}")
            return None
        finally:
            self._last_capture_time = time.time()

    def _capture_local_frame(self) -> Optional[np.ndarray]:
        """Capture frame from local desktop"""
        # Define capture region
        if self.config.region:
            x, y, width, height = self.config.region
            capture_region = {
                "top": y,
                "left": x,
                "width": width,
                "height": height
            }
        else:
            capture_region = self.monitor_info

        # Capture screenshot
        screenshot = self.sct.grab(capture_region)

        # Convert to numpy array (BGRA -> RGB)
        frame = np.array(screenshot)
        frame = frame[:, :, :3]  # Drop alpha channel
        frame = frame[:, :, ::-1]  # BGR to RGB

        # Resize if requested
        if self.config.resize_width or self.config.resize_height:
            frame = self._resize_frame(frame)

        return frame

    def _resize_frame(self, frame: np.ndarray) -> np.ndarray:
        """Resize frame maintaining aspect ratio if needed"""
        if not PIL_AVAILABLE:
            logger.warning("PIL not available, skipping resize")
            return frame

        h, w = frame.shape[:2]

        # Calculate new dimensions
        if self.config.resize_width and self.config.resize_height:
            new_w, new_h = self.config.resize_width, self.config.resize_height
        elif self.config.resize_width:
            new_w = self.config.resize_width
            new_h = int(h * (new_w / w))
        elif self.config.resize_height:
            new_h = self.config.resize_height
            new_w = int(w * (new_h / h))
        else:
            return frame

        # Resize using PIL
        img = Image.fromarray(frame)
        img = img.resize((new_w, new_h), Image.LANCZOS)
        return np.array(img)

    def get_screen_size(self) -> Tuple[int, int]:
        """
        Get the size of the capture area.

        Returns:
            (width, height) tuple
        """
        if self.config.region:
            return (self.config.region[2], self.config.region[3])
        elif self.monitor_info:
            return (self.monitor_info["width"], self.monitor_info["height"])
        else:
            return (0, 0)

    def get_capture_info(self) -> Dict[str, Any]:
        """
        Get information about current capture configuration.

        Returns:
            Dictionary with capture information
        """
        width, height = self.get_screen_size()
        return {
            "mode": self.config.mode.value,
            "monitor": self.config.monitor,
            "fps": self.config.fps,
            "width": width,
            "height": height,
            "region": self.config.region,
            "resize_width": self.config.resize_width,
            "resize_height": self.config.resize_height
        }

    def close(self):
        """Clean up resources"""
        if self.sct:
            self.sct.close()
            self.sct = None
        logger.info("Screen capture closed")

    def __enter__(self):
        """Context manager entry"""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit"""
        self.close()


class FrameBuffer:
    """
    Circular buffer for storing recent frames.
    Useful for temporal analysis and debugging.
    """

    def __init__(self, max_size: int = 30):
        """
        Initialize frame buffer.

        Args:
            max_size: Maximum number of frames to store
        """
        self.max_size = max_size
        self.frames = []
        self.timestamps = []

    def add(self, frame: np.ndarray):
        """Add a frame to the buffer"""
        self.frames.append(frame.copy())
        self.timestamps.append(time.time())

        # Remove oldest frame if buffer is full
        if len(self.frames) > self.max_size:
            self.frames.pop(0)
            self.timestamps.pop(0)

    def get_latest(self) -> Optional[np.ndarray]:
        """Get the most recent frame"""
        return self.frames[-1] if self.frames else None

    def get_frame(self, index: int) -> Optional[np.ndarray]:
        """Get frame at specific index (negative indices supported)"""
        if not self.frames or abs(index) >= len(self.frames):
            return None
        return self.frames[index]

    def get_all(self) -> list:
        """Get all frames in buffer"""
        return self.frames.copy()

    def clear(self):
        """Clear the buffer"""
        self.frames.clear()
        self.timestamps.clear()

    def __len__(self):
        """Get number of frames in buffer"""
        return len(self.frames)
