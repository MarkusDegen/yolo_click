"""
Automation Driver

Executes low-level mouse and keyboard actions.
Provides a safe, controllable interface for interacting with applications.
"""

import time
import logging
from typing import Tuple, List, Optional, Dict, Any
from dataclasses import dataclass
from enum import Enum

try:
    import pyautogui
    PYAUTOGUI_AVAILABLE = True
    # Safety settings
    pyautogui.FAILSAFE = True  # Move mouse to corner to abort
    pyautogui.PAUSE = 0.1  # Small delay between actions
except ImportError:
    PYAUTOGUI_AVAILABLE = False


logger = logging.getLogger(__name__)


class MouseButton(Enum):
    """Mouse button types"""
    LEFT = "left"
    RIGHT = "right"
    MIDDLE = "middle"


class KeyModifier(Enum):
    """Keyboard modifiers"""
    CTRL = "ctrl"
    ALT = "alt"
    SHIFT = "shift"
    WIN = "win"
    CMD = "command"


@dataclass
class ActionResult:
    """Result of an automation action"""
    success: bool
    action_type: str
    message: str
    duration: float  # seconds
    metadata: Dict[str, Any] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            "success": self.success,
            "action_type": self.action_type,
            "message": self.message,
            "duration": self.duration,
            "metadata": self.metadata or {}
        }


class AutomationDriver:
    """
    Low-level automation driver for mouse and keyboard control.

    Provides safe, controllable interface for legacy application automation.
    """

    def __init__(self, safety_enabled: bool = True, action_delay: float = 0.1):
        """
        Initialize automation driver.

        Args:
            safety_enabled: Enable safety features (failsafe, etc.)
            action_delay: Delay between actions in seconds
        """
        if not PYAUTOGUI_AVAILABLE:
            raise RuntimeError("pyautogui not available. Install with: pip install pyautogui")

        self.safety_enabled = safety_enabled
        self.action_delay = action_delay
        self.action_history: List[ActionResult] = []
        self.max_history = 1000

        # Configure pyautogui
        pyautogui.FAILSAFE = safety_enabled
        pyautogui.PAUSE = action_delay

        logger.info(f"Automation driver initialized (safety: {safety_enabled})")

    def click(
        self,
        x: int,
        y: int,
        button: MouseButton = MouseButton.LEFT,
        clicks: int = 1,
        interval: float = 0.0
    ) -> ActionResult:
        """
        Click at specific coordinates.

        Args:
            x: X coordinate
            y: Y coordinate
            button: Mouse button to click
            clicks: Number of clicks
            interval: Interval between multiple clicks

        Returns:
            ActionResult
        """
        start_time = time.time()

        try:
            logger.info(f"Clicking at ({x}, {y}) with {button.value} button")

            pyautogui.click(
                x=x,
                y=y,
                clicks=clicks,
                interval=interval,
                button=button.value
            )

            duration = time.time() - start_time
            result = ActionResult(
                success=True,
                action_type="click",
                message=f"Clicked at ({x}, {y})",
                duration=duration,
                metadata={"x": x, "y": y, "button": button.value, "clicks": clicks}
            )

        except Exception as e:
            duration = time.time() - start_time
            logger.error(f"Click failed: {e}")
            result = ActionResult(
                success=False,
                action_type="click",
                message=f"Click failed: {str(e)}",
                duration=duration,
                metadata={"x": x, "y": y, "error": str(e)}
            )

        self._add_to_history(result)
        return result

    def double_click(self, x: int, y: int) -> ActionResult:
        """Double-click at coordinates"""
        return self.click(x, y, clicks=2, interval=0.1)

    def right_click(self, x: int, y: int) -> ActionResult:
        """Right-click at coordinates"""
        return self.click(x, y, button=MouseButton.RIGHT)

    def move_to(self, x: int, y: int, duration: float = 0.5) -> ActionResult:
        """
        Move mouse to coordinates.

        Args:
            x: X coordinate
            y: Y coordinate
            duration: Movement duration in seconds

        Returns:
            ActionResult
        """
        start_time = time.time()

        try:
            logger.debug(f"Moving mouse to ({x}, {y})")
            pyautogui.moveTo(x, y, duration=duration)

            elapsed = time.time() - start_time
            result = ActionResult(
                success=True,
                action_type="move",
                message=f"Moved to ({x}, {y})",
                duration=elapsed,
                metadata={"x": x, "y": y}
            )

        except Exception as e:
            elapsed = time.time() - start_time
            logger.error(f"Move failed: {e}")
            result = ActionResult(
                success=False,
                action_type="move",
                message=f"Move failed: {str(e)}",
                duration=elapsed,
                metadata={"x": x, "y": y, "error": str(e)}
            )

        self._add_to_history(result)
        return result

    def drag_to(
        self,
        start_x: int,
        start_y: int,
        end_x: int,
        end_y: int,
        duration: float = 1.0,
        button: MouseButton = MouseButton.LEFT
    ) -> ActionResult:
        """
        Drag from start to end coordinates.

        Args:
            start_x: Starting X coordinate
            start_y: Starting Y coordinate
            end_x: Ending X coordinate
            end_y: Ending Y coordinate
            duration: Drag duration
            button: Mouse button to use

        Returns:
            ActionResult
        """
        start_time = time.time()

        try:
            logger.info(f"Dragging from ({start_x}, {start_y}) to ({end_x}, {end_y})")

            # Move to start position
            pyautogui.moveTo(start_x, start_y, duration=0.2)
            # Drag to end position
            pyautogui.drag(
                end_x - start_x,
                end_y - start_y,
                duration=duration,
                button=button.value
            )

            elapsed = time.time() - start_time
            result = ActionResult(
                success=True,
                action_type="drag",
                message=f"Dragged to ({end_x}, {end_y})",
                duration=elapsed,
                metadata={
                    "start": (start_x, start_y),
                    "end": (end_x, end_y),
                    "button": button.value
                }
            )

        except Exception as e:
            elapsed = time.time() - start_time
            logger.error(f"Drag failed: {e}")
            result = ActionResult(
                success=False,
                action_type="drag",
                message=f"Drag failed: {str(e)}",
                duration=elapsed,
                metadata={"error": str(e)}
            )

        self._add_to_history(result)
        return result

    def type_text(self, text: str, interval: float = 0.05) -> ActionResult:
        """
        Type text using keyboard.

        Args:
            text: Text to type
            interval: Interval between key presses

        Returns:
            ActionResult
        """
        start_time = time.time()

        try:
            logger.info(f"Typing text: {text[:50]}...")
            pyautogui.write(text, interval=interval)

            duration = time.time() - start_time
            result = ActionResult(
                success=True,
                action_type="type",
                message=f"Typed {len(text)} characters",
                duration=duration,
                metadata={"text_length": len(text)}
            )

        except Exception as e:
            duration = time.time() - start_time
            logger.error(f"Type failed: {e}")
            result = ActionResult(
                success=False,
                action_type="type",
                message=f"Type failed: {str(e)}",
                duration=duration,
                metadata={"error": str(e)}
            )

        self._add_to_history(result)
        return result

    def press_key(self, key: str, presses: int = 1) -> ActionResult:
        """
        Press a keyboard key.

        Args:
            key: Key name (e.g., 'enter', 'tab', 'esc')
            presses: Number of times to press

        Returns:
            ActionResult
        """
        start_time = time.time()

        try:
            logger.info(f"Pressing key: {key} ({presses} times)")
            pyautogui.press(key, presses=presses)

            duration = time.time() - start_time
            result = ActionResult(
                success=True,
                action_type="press_key",
                message=f"Pressed {key}",
                duration=duration,
                metadata={"key": key, "presses": presses}
            )

        except Exception as e:
            duration = time.time() - start_time
            logger.error(f"Press key failed: {e}")
            result = ActionResult(
                success=False,
                action_type="press_key",
                message=f"Press key failed: {str(e)}",
                duration=duration,
                metadata={"key": key, "error": str(e)}
            )

        self._add_to_history(result)
        return result

    def hotkey(self, *keys: str) -> ActionResult:
        """
        Press a keyboard hotkey combination.

        Args:
            *keys: Key names (e.g., 'ctrl', 'c' for Ctrl+C)

        Returns:
            ActionResult
        """
        start_time = time.time()

        try:
            logger.info(f"Pressing hotkey: {'+'.join(keys)}")
            pyautogui.hotkey(*keys)

            duration = time.time() - start_time
            result = ActionResult(
                success=True,
                action_type="hotkey",
                message=f"Pressed {'+'.join(keys)}",
                duration=duration,
                metadata={"keys": list(keys)}
            )

        except Exception as e:
            duration = time.time() - start_time
            logger.error(f"Hotkey failed: {e}")
            result = ActionResult(
                success=False,
                action_type="hotkey",
                message=f"Hotkey failed: {str(e)}",
                duration=duration,
                metadata={"keys": list(keys), "error": str(e)}
            )

        self._add_to_history(result)
        return result

    def scroll(self, clicks: int, x: Optional[int] = None, y: Optional[int] = None) -> ActionResult:
        """
        Scroll using mouse wheel.

        Args:
            clicks: Number of scroll clicks (positive = up, negative = down)
            x: X coordinate to scroll at (optional)
            y: Y coordinate to scroll at (optional)

        Returns:
            ActionResult
        """
        start_time = time.time()

        try:
            logger.info(f"Scrolling {clicks} clicks")

            if x is not None and y is not None:
                pyautogui.moveTo(x, y, duration=0.2)

            pyautogui.scroll(clicks)

            duration = time.time() - start_time
            result = ActionResult(
                success=True,
                action_type="scroll",
                message=f"Scrolled {clicks} clicks",
                duration=duration,
                metadata={"clicks": clicks, "x": x, "y": y}
            )

        except Exception as e:
            duration = time.time() - start_time
            logger.error(f"Scroll failed: {e}")
            result = ActionResult(
                success=False,
                action_type="scroll",
                message=f"Scroll failed: {str(e)}",
                duration=duration,
                metadata={"clicks": clicks, "error": str(e)}
            )

        self._add_to_history(result)
        return result

    def wait(self, seconds: float) -> ActionResult:
        """
        Wait for a specified duration.

        Args:
            seconds: Number of seconds to wait

        Returns:
            ActionResult
        """
        start_time = time.time()
        logger.debug(f"Waiting {seconds} seconds")

        time.sleep(seconds)

        duration = time.time() - start_time
        return ActionResult(
            success=True,
            action_type="wait",
            message=f"Waited {seconds:.2f} seconds",
            duration=duration,
            metadata={"wait_time": seconds}
        )

    def get_mouse_position(self) -> Tuple[int, int]:
        """Get current mouse position"""
        return pyautogui.position()

    def get_screen_size(self) -> Tuple[int, int]:
        """Get screen size"""
        return pyautogui.size()

    def _add_to_history(self, result: ActionResult):
        """Add action result to history"""
        self.action_history.append(result)
        if len(self.action_history) > self.max_history:
            self.action_history.pop(0)

    def get_action_history(self, n: int = 10) -> List[ActionResult]:
        """Get recent action history"""
        return self.action_history[-n:]

    def clear_history(self):
        """Clear action history"""
        self.action_history.clear()

    def get_stats(self) -> Dict[str, Any]:
        """Get automation statistics"""
        if not self.action_history:
            return {
                "total_actions": 0,
                "success_rate": 0.0,
                "action_types": {}
            }

        total = len(self.action_history)
        successful = sum(1 for a in self.action_history if a.success)

        action_types = {}
        for action in self.action_history:
            action_types[action.action_type] = action_types.get(action.action_type, 0) + 1

        return {
            "total_actions": total,
            "successful_actions": successful,
            "failed_actions": total - successful,
            "success_rate": successful / total if total > 0 else 0.0,
            "action_types": action_types
        }
