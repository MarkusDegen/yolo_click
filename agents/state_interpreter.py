"""
State Interpreter

Interprets YOLO/OCR signals to determine the current application state.
Provides high-level state descriptions for the agent to make decisions.
"""

from enum import Enum
from typing import Dict, Any, List, Optional
from dataclasses import dataclass, field
import logging
from datetime import datetime

from agents.ui_element_map import UIElementMap, UIElement


logger = logging.getLogger(__name__)


class ApplicationState(Enum):
    """Predefined application states"""
    # General states
    UNKNOWN = "unknown"
    IDLE = "idle"
    LOADING = "loading"
    BUSY = "busy"

    # Login states
    LOGIN_SCREEN = "login_screen"
    LOGIN_IN_PROGRESS = "login_in_progress"
    LOGIN_SUCCESS = "login_success"
    LOGIN_FAILED = "login_failed"

    # Dialog states
    DIALOG_OPEN = "dialog_open"
    CONFIRMATION_REQUIRED = "confirmation_required"
    ERROR_DIALOG = "error_dialog"
    WARNING_DIALOG = "warning_dialog"
    INFO_DIALOG = "info_dialog"

    # Data entry states
    FORM_EMPTY = "form_empty"
    FORM_PARTIAL = "form_partial"
    FORM_COMPLETE = "form_complete"
    DATA_ENTRY_IN_PROGRESS = "data_entry_in_progress"

    # Processing states
    PROCESSING = "processing"
    WAITING_FOR_RESPONSE = "waiting_for_response"
    OPERATION_COMPLETE = "operation_complete"
    OPERATION_FAILED = "operation_failed"

    # Error states
    ERROR_MODAL = "error_modal"
    CRASHED = "crashed"
    FROZEN = "frozen"
    NETWORK_ERROR = "network_error"

    # Ready states
    READY_FOR_INPUT = "ready_for_input"
    MAIN_SCREEN = "main_screen"


@dataclass
class StateContext:
    """Context information about the current state"""
    state: ApplicationState
    confidence: float  # 0.0 to 1.0
    timestamp: datetime
    description: str
    available_actions: List[str] = field(default_factory=list)
    detected_elements: Dict[str, UIElement] = field(default_factory=dict)
    text_content: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            "state": self.state.value,
            "confidence": self.confidence,
            "timestamp": self.timestamp.isoformat(),
            "description": self.description,
            "available_actions": self.available_actions,
            "detected_elements": {k: v.to_dict() for k, v in self.detected_elements.items()},
            "text_content": self.text_content,
            "metadata": self.metadata
        }


class StateInterpreter:
    """
    Interprets UI element maps to determine application state.
    Uses rules-based logic and pattern matching.
    """

    def __init__(self, custom_rules: Optional[Dict[str, Any]] = None):
        """
        Initialize state interpreter.

        Args:
            custom_rules: Optional custom rules for state detection
        """
        self.custom_rules = custom_rules or {}
        self.state_history: List[StateContext] = []
        self.max_history = 100

    def interpret(self, ui_map: UIElementMap) -> StateContext:
        """
        Interpret UI map to determine current state.

        Args:
            ui_map: Current UI element map

        Returns:
            StateContext with interpretation results
        """
        # Extract information from UI map
        elements = ui_map.elements
        texts = ui_map.get_text_content()
        element_types = {e.element_type for e in elements.values()}
        class_names = {e.class_name for e in elements.values()}

        # Apply detection rules
        state_context = self._apply_rules(ui_map, elements, texts, element_types, class_names)

        # Add to history
        self.state_history.append(state_context)
        if len(self.state_history) > self.max_history:
            self.state_history.pop(0)

        logger.info(f"State: {state_context.state.value} (confidence: {state_context.confidence:.2f})")
        return state_context

    def _apply_rules(
        self,
        ui_map: UIElementMap,
        elements: Dict[str, UIElement],
        texts: List[str],
        element_types: set,
        class_names: set
    ) -> StateContext:
        """Apply state detection rules"""

        # Check for error states first (highest priority)
        error_state = self._check_error_states(elements, texts, class_names)
        if error_state:
            return error_state

        # Check for dialog states
        dialog_state = self._check_dialog_states(elements, texts, class_names)
        if dialog_state:
            return dialog_state

        # Check for login states
        login_state = self._check_login_states(elements, texts, class_names)
        if login_state:
            return login_state

        # Check for data entry states
        form_state = self._check_form_states(elements, texts, element_types)
        if form_state:
            return form_state

        # Check for processing states
        processing_state = self._check_processing_states(elements, texts)
        if processing_state:
            return processing_state

        # Default: try to determine if idle or unknown
        return self._determine_default_state(ui_map, elements, texts)

    def _check_error_states(
        self,
        elements: Dict[str, UIElement],
        texts: List[str],
        class_names: set
    ) -> Optional[StateContext]:
        """Check for error-related states"""

        # Look for error indicators in text
        error_keywords = ["error", "failed", "failure", "exception", "crash", "fatal"]
        text_lower = " ".join(texts).lower()

        has_error_text = any(keyword in text_lower for keyword in error_keywords)
        has_error_dialog = any("error" in cn.lower() for cn in class_names)

        if has_error_text or has_error_dialog:
            return StateContext(
                state=ApplicationState.ERROR_MODAL,
                confidence=0.9 if has_error_dialog else 0.7,
                timestamp=datetime.now(),
                description="Error dialog or message detected",
                available_actions=["close_error", "retry", "cancel"],
                text_content=texts
            )

        # Check for frozen state (no detections)
        if len(elements) == 0:
            return StateContext(
                state=ApplicationState.FROZEN,
                confidence=0.6,
                timestamp=datetime.now(),
                description="No UI elements detected - application may be frozen",
                available_actions=["restart", "wait"]
            )

        return None

    def _check_dialog_states(
        self,
        elements: Dict[str, UIElement],
        texts: List[str],
        class_names: set
    ) -> Optional[StateContext]:
        """Check for dialog/modal states"""

        # Look for dialog indicators
        dialog_classes = ["dialog", "popup", "modal", "alert"]
        has_dialog = any(
            any(dc in cn.lower() for dc in dialog_classes)
            for cn in class_names
        )

        if not has_dialog:
            return None

        # Determine dialog type
        text_lower = " ".join(texts).lower()

        if any(word in text_lower for word in ["confirm", "are you sure", "continue?"]):
            return StateContext(
                state=ApplicationState.CONFIRMATION_REQUIRED,
                confidence=0.85,
                timestamp=datetime.now(),
                description="Confirmation dialog detected",
                available_actions=["confirm", "cancel"],
                text_content=texts
            )
        elif any(word in text_lower for word in ["error", "failed"]):
            return StateContext(
                state=ApplicationState.ERROR_DIALOG,
                confidence=0.9,
                timestamp=datetime.now(),
                description="Error dialog detected",
                available_actions=["ok", "close"],
                text_content=texts
            )
        elif any(word in text_lower for word in ["warning", "caution"]):
            return StateContext(
                state=ApplicationState.WARNING_DIALOG,
                confidence=0.85,
                timestamp=datetime.now(),
                description="Warning dialog detected",
                available_actions=["ok", "cancel", "close"],
                text_content=texts
            )
        else:
            return StateContext(
                state=ApplicationState.DIALOG_OPEN,
                confidence=0.75,
                timestamp=datetime.now(),
                description="Dialog or modal window detected",
                available_actions=["interact", "close"],
                text_content=texts
            )

    def _check_login_states(
        self,
        elements: Dict[str, UIElement],
        texts: List[str],
        class_names: set
    ) -> Optional[StateContext]:
        """Check for login-related states"""

        text_lower = " ".join(texts).lower()

        # Look for login screen indicators
        login_keywords = ["login", "sign in", "username", "password"]
        has_login_text = any(keyword in text_lower for keyword in login_keywords)

        # Look for username/password fields
        has_username_field = any("username" in cn.lower() for cn in class_names)
        has_password_field = any("password" in cn.lower() for cn in class_names)

        if has_login_text or has_username_field or has_password_field:
            # Check if login failed
            if any(word in text_lower for word in ["incorrect", "invalid", "failed", "denied"]):
                return StateContext(
                    state=ApplicationState.LOGIN_FAILED,
                    confidence=0.9,
                    timestamp=datetime.now(),
                    description="Login failed - credentials may be incorrect",
                    available_actions=["retry_login", "reset_password"],
                    text_content=texts
                )
            # Check if login succeeded
            elif any(word in text_lower for word in ["success", "welcome"]):
                return StateContext(
                    state=ApplicationState.LOGIN_SUCCESS,
                    confidence=0.9,
                    timestamp=datetime.now(),
                    description="Login successful",
                    available_actions=["continue"],
                    text_content=texts
                )
            else:
                return StateContext(
                    state=ApplicationState.LOGIN_SCREEN,
                    confidence=0.8,
                    timestamp=datetime.now(),
                    description="Login screen detected",
                    available_actions=["enter_credentials", "login"],
                    text_content=texts
                )

        return None

    def _check_form_states(
        self,
        elements: Dict[str, UIElement],
        texts: List[str],
        element_types: set
    ) -> Optional[StateContext]:
        """Check for form/data entry states"""

        # Count input fields
        input_fields = [e for e in elements.values() if e.element_type == "input_field"]

        if len(input_fields) >= 2:  # Likely a form
            # Try to determine if fields are filled
            # This is simplified - in practice you'd need more sophisticated detection
            return StateContext(
                state=ApplicationState.FORM_EMPTY,
                confidence=0.6,
                timestamp=datetime.now(),
                description=f"Form detected with {len(input_fields)} input fields",
                available_actions=["fill_form", "submit"],
                detected_elements={e.element_id: e for e in input_fields},
                text_content=texts
            )

        return None

    def _check_processing_states(
        self,
        elements: Dict[str, UIElement],
        texts: List[str]
    ) -> Optional[StateContext]:
        """Check for processing/loading states"""

        text_lower = " ".join(texts).lower()

        # Look for processing indicators
        processing_keywords = ["loading", "processing", "please wait", "working"]
        has_processing_text = any(keyword in text_lower for keyword in processing_keywords)

        if has_processing_text:
            return StateContext(
                state=ApplicationState.PROCESSING,
                confidence=0.8,
                timestamp=datetime.now(),
                description="Application is processing - please wait",
                available_actions=["wait"],
                text_content=texts
            )

        return None

    def _determine_default_state(
        self,
        ui_map: UIElementMap,
        elements: Dict[str, UIElement],
        texts: List[str]
    ) -> StateContext:
        """Determine default state when no specific state is detected"""

        if len(elements) > 0:
            # Has elements, likely idle and ready
            buttons = [e for e in elements.values() if e.element_type == "button"]

            return StateContext(
                state=ApplicationState.IDLE,
                confidence=0.5,
                timestamp=datetime.now(),
                description=f"Application appears idle with {len(elements)} UI elements",
                available_actions=["interact"] if buttons else [],
                detected_elements={e.element_id: e for e in buttons[:5]},  # Sample
                text_content=texts
            )
        else:
            return StateContext(
                state=ApplicationState.UNKNOWN,
                confidence=0.3,
                timestamp=datetime.now(),
                description="Unable to determine application state",
                available_actions=[],
                text_content=texts
            )

    def get_state_history(self, n: int = 10) -> List[StateContext]:
        """Get recent state history"""
        return self.state_history[-n:]

    def detect_state_change(self) -> bool:
        """Detect if state has changed from previous interpretation"""
        if len(self.state_history) < 2:
            return False

        return self.state_history[-1].state != self.state_history[-2].state

    def is_stable_state(self, window: int = 3) -> bool:
        """Check if state has been stable for the last N interpretations"""
        if len(self.state_history) < window:
            return False

        recent_states = [s.state for s in self.state_history[-window:]]
        return len(set(recent_states)) == 1

    def get_state_summary(self) -> str:
        """Get human-readable state summary"""
        if not self.state_history:
            return "No state history"

        current = self.state_history[-1]
        summary = [
            f"Current State: {current.state.value}",
            f"Confidence: {current.confidence:.2f}",
            f"Description: {current.description}",
            f"Available Actions: {', '.join(current.available_actions)}"
        ]

        if current.text_content:
            summary.append(f"Text Content: {', '.join(current.text_content[:3])}")

        return "\n".join(summary)
