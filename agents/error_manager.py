"""
Error and Exception Manager

Handles errors, retries, and recovery strategies for robust automation.
Implements exponential backoff, stuck state detection, and error escalation.
"""

import time
import logging
from typing import Optional, Callable, Any, Dict, List
from dataclasses import dataclass, field
from enum import Enum
from datetime import datetime, timedelta


logger = logging.getLogger(__name__)


class ErrorSeverity(Enum):
    """Error severity levels"""
    LOW = "low"  # Recoverable, retry immediately
    MEDIUM = "medium"  # Recoverable, retry with backoff
    HIGH = "high"  # May require intervention
    CRITICAL = "critical"  # Requires immediate stop


class ErrorType(Enum):
    """Types of errors that can occur"""
    ELEMENT_NOT_FOUND = "element_not_found"
    UNEXPECTED_POPUP = "unexpected_popup"
    TIMEOUT = "timeout"
    STUCK_STATE = "stuck_state"
    ACTION_FAILED = "action_failed"
    DETECTION_FAILED = "detection_failed"
    SCREEN_CAPTURE_FAILED = "screen_capture_failed"
    APPLICATION_CRASHED = "application_crashed"
    UNKNOWN = "unknown"


@dataclass
class ErrorContext:
    """Context information about an error"""
    error_type: ErrorType
    severity: ErrorSeverity
    message: str
    timestamp: datetime
    screenshot_path: Optional[str] = None
    stack_trace: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    retry_count: int = 0

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            "error_type": self.error_type.value,
            "severity": self.severity.value,
            "message": self.message,
            "timestamp": self.timestamp.isoformat(),
            "screenshot_path": self.screenshot_path,
            "stack_trace": self.stack_trace,
            "metadata": self.metadata,
            "retry_count": self.retry_count
        }


@dataclass
class RetryConfig:
    """Configuration for retry logic"""
    max_retries: int = 3
    initial_delay: float = 1.0  # seconds
    max_delay: float = 30.0  # seconds
    backoff_multiplier: float = 2.0
    jitter: bool = True


class ErrorManager:
    """
    Manages errors, retries, and recovery strategies.

    Features:
    - Exponential backoff retry logic
    - Stuck state detection
    - Error history and patterns
    - Screenshot capture on errors
    - LLM context generation for errors
    """

    def __init__(self, retry_config: Optional[RetryConfig] = None):
        """
        Initialize error manager.

        Args:
            retry_config: Retry configuration
        """
        self.retry_config = retry_config or RetryConfig()
        self.error_history: List[ErrorContext] = []
        self.max_history = 1000
        self.stuck_state_threshold = 5  # Number of same errors before declaring stuck
        self.stuck_time_window = timedelta(minutes=5)

    def handle_error(
        self,
        error_type: ErrorType,
        message: str,
        severity: ErrorSeverity = ErrorSeverity.MEDIUM,
        screenshot_path: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> ErrorContext:
        """
        Handle an error and create error context.

        Args:
            error_type: Type of error
            message: Error message
            severity: Error severity
            screenshot_path: Path to error screenshot
            metadata: Additional error metadata

        Returns:
            ErrorContext
        """
        error_ctx = ErrorContext(
            error_type=error_type,
            severity=severity,
            message=message,
            timestamp=datetime.now(),
            screenshot_path=screenshot_path,
            metadata=metadata or {}
        )

        self.error_history.append(error_ctx)
        if len(self.error_history) > self.max_history:
            self.error_history.pop(0)

        logger.error(
            f"Error [{error_type.value}] - {message} "
            f"(severity: {severity.value})"
        )

        return error_ctx

    def retry_with_backoff(
        self,
        func: Callable,
        *args,
        error_types: Optional[List[ErrorType]] = None,
        **kwargs
    ) -> Any:
        """
        Retry a function with exponential backoff.

        Args:
            func: Function to retry
            *args: Positional arguments for func
            error_types: List of error types that should trigger retry
            **kwargs: Keyword arguments for func

        Returns:
            Function result if successful

        Raises:
            Exception if all retries fail
        """
        import random

        last_exception = None
        retry_count = 0

        while retry_count <= self.retry_config.max_retries:
            try:
                result = func(*args, **kwargs)
                if retry_count > 0:
                    logger.info(f"Retry succeeded after {retry_count} attempts")
                return result

            except Exception as e:
                last_exception = e
                retry_count += 1

                if retry_count > self.retry_config.max_retries:
                    logger.error(
                        f"All {self.retry_config.max_retries} retries failed"
                    )
                    raise

                # Calculate delay with exponential backoff
                delay = min(
                    self.retry_config.initial_delay * (
                        self.retry_config.backoff_multiplier ** (retry_count - 1)
                    ),
                    self.retry_config.max_delay
                )

                # Add jitter to prevent thundering herd
                if self.retry_config.jitter:
                    delay = delay * (0.5 + random.random())

                logger.warning(
                    f"Retry {retry_count}/{self.retry_config.max_retries} "
                    f"after {delay:.2f}s: {str(e)}"
                )

                time.sleep(delay)

        # Should not reach here, but just in case
        raise last_exception

    def is_stuck(self) -> bool:
        """
        Detect if automation is in a stuck state.

        Returns:
            True if stuck, False otherwise
        """
        if len(self.error_history) < self.stuck_state_threshold:
            return False

        # Get recent errors within time window
        cutoff_time = datetime.now() - self.stuck_time_window
        recent_errors = [
            e for e in self.error_history
            if e.timestamp >= cutoff_time
        ]

        if len(recent_errors) < self.stuck_state_threshold:
            return False

        # Check if same error type keeps repeating
        error_types = [e.error_type for e in recent_errors[-self.stuck_state_threshold:]]
        unique_types = set(error_types)

        if len(unique_types) == 1:
            logger.warning(
                f"Stuck state detected: {self.stuck_state_threshold} "
                f"{error_types[0].value} errors in {self.stuck_time_window}"
            )
            return True

        return False

    def get_recovery_suggestion(self, error_type: ErrorType) -> str:
        """
        Get recovery suggestion for an error type.

        Args:
            error_type: Type of error

        Returns:
            Human-readable recovery suggestion
        """
        suggestions = {
            ErrorType.ELEMENT_NOT_FOUND: (
                "Element not found. Suggestions: "
                "1) Wait for UI to load, "
                "2) Check if element class/name changed, "
                "3) Retrain YOLO model with current UI"
            ),
            ErrorType.UNEXPECTED_POPUP: (
                "Unexpected popup detected. Suggestions: "
                "1) Close popup using 'OK' or 'Cancel' button, "
                "2) Add popup handling to workflow, "
                "3) Check for system notifications"
            ),
            ErrorType.TIMEOUT: (
                "Operation timed out. Suggestions: "
                "1) Increase timeout duration, "
                "2) Check application responsiveness, "
                "3) Verify network connectivity"
            ),
            ErrorType.STUCK_STATE: (
                "Automation appears stuck. Suggestions: "
                "1) Restart application, "
                "2) Check for blocking dialogs, "
                "3) Review state detection logic"
            ),
            ErrorType.ACTION_FAILED: (
                "Action execution failed. Suggestions: "
                "1) Verify element is clickable/visible, "
                "2) Check for overlapping elements, "
                "3) Try alternative action method"
            ),
            ErrorType.APPLICATION_CRASHED: (
                "Application crashed. Suggestions: "
                "1) Restart application, "
                "2) Check system resources, "
                "3) Review application logs"
            ),
        }

        return suggestions.get(
            error_type,
            "Unknown error. Review logs and screenshots for details."
        )

    def create_llm_context(self, error_ctx: ErrorContext) -> str:
        """
        Create context string for LLM to help with error recovery.

        Args:
            error_ctx: Error context

        Returns:
            Formatted context string for LLM
        """
        context_parts = [
            f"Error Type: {error_ctx.error_type.value}",
            f"Severity: {error_ctx.severity.value}",
            f"Message: {error_ctx.message}",
            f"Timestamp: {error_ctx.timestamp.isoformat()}",
            ""
        ]

        if error_ctx.retry_count > 0:
            context_parts.append(f"Previous retry attempts: {error_ctx.retry_count}")

        # Add recovery suggestion
        context_parts.append("Recovery Suggestion:")
        context_parts.append(self.get_recovery_suggestion(error_ctx.error_type))
        context_parts.append("")

        # Add recent error pattern if available
        recent_errors = self.get_error_history(n=5)
        if len(recent_errors) > 1:
            context_parts.append("Recent Error Pattern:")
            for err in recent_errors[-5:]:
                context_parts.append(
                    f"  - {err.timestamp.strftime('%H:%M:%S')}: "
                    f"{err.error_type.value}"
                )
            context_parts.append("")

        # Add metadata
        if error_ctx.metadata:
            context_parts.append("Error Details:")
            for key, value in error_ctx.metadata.items():
                context_parts.append(f"  - {key}: {value}")
            context_parts.append("")

        if error_ctx.screenshot_path:
            context_parts.append(f"Screenshot: {error_ctx.screenshot_path}")

        return "\n".join(context_parts)

    def get_error_history(self, n: int = 10) -> List[ErrorContext]:
        """Get recent error history"""
        return self.error_history[-n:]

    def get_error_stats(self) -> Dict[str, Any]:
        """
        Get error statistics.

        Returns:
            Dictionary with error statistics
        """
        if not self.error_history:
            return {
                "total_errors": 0,
                "error_types": {},
                "severities": {},
                "is_stuck": False
            }

        error_type_counts = {}
        severity_counts = {}

        for error in self.error_history:
            error_type_counts[error.error_type.value] = (
                error_type_counts.get(error.error_type.value, 0) + 1
            )
            severity_counts[error.severity.value] = (
                severity_counts.get(error.severity.value, 0) + 1
            )

        return {
            "total_errors": len(self.error_history),
            "error_types": error_type_counts,
            "severities": severity_counts,
            "is_stuck": self.is_stuck(),
            "recent_errors": [e.to_dict() for e in self.error_history[-5:]]
        }

    def clear_history(self):
        """Clear error history"""
        self.error_history.clear()
        logger.info("Error history cleared")

    def should_continue(self, error_ctx: ErrorContext) -> bool:
        """
        Determine if automation should continue after an error.

        Args:
            error_ctx: Error context

        Returns:
            True if should continue, False if should stop
        """
        # Always stop on critical errors
        if error_ctx.severity == ErrorSeverity.CRITICAL:
            return False

        # Stop if stuck
        if self.is_stuck():
            return False

        # Stop if too many recent errors
        recent_errors = self.get_error_history(n=10)
        if len(recent_errors) >= 10:
            logger.warning("Too many recent errors, stopping")
            return False

        return True


class ErrorDecorator:
    """
    Decorator for automatic error handling and retry.
    """

    def __init__(self, error_manager: ErrorManager, error_type: ErrorType):
        """
        Initialize decorator.

        Args:
            error_manager: ErrorManager instance
            error_type: Type of error to catch
        """
        self.error_manager = error_manager
        self.error_type = error_type

    def __call__(self, func: Callable) -> Callable:
        """Decorate function with error handling"""
        def wrapper(*args, **kwargs):
            try:
                return self.error_manager.retry_with_backoff(
                    func,
                    *args,
                    error_types=[self.error_type],
                    **kwargs
                )
            except Exception as e:
                error_ctx = self.error_manager.handle_error(
                    error_type=self.error_type,
                    message=str(e),
                    severity=ErrorSeverity.MEDIUM,
                    metadata={"function": func.__name__}
                )

                if not self.error_manager.should_continue(error_ctx):
                    raise

                return None

        return wrapper
