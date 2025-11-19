"""
Logging and Replay Buffer

Stores session traces including screenshots, detections, actions, and LLM reasoning.
Enables debugging, replay, retraining, and audit trails.
"""

import json
import logging
from pathlib import Path
from typing import Dict, Any, List, Optional
from dataclasses import dataclass, asdict
from datetime import datetime
import numpy as np

try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False


logger = logging.getLogger(__name__)


@dataclass
class SessionStep:
    """Represents a single step in an automation session"""
    step_id: int
    timestamp: datetime
    frame_path: Optional[str]  # Path to saved screenshot
    state: str  # Application state
    detections: List[Dict[str, Any]]  # YOLO detections
    text_content: List[str]  # OCR text
    action: Optional[Dict[str, Any]]  # Action taken
    action_result: Optional[Dict[str, Any]]  # Action result
    llm_reasoning: Optional[str]  # LLM's reasoning (if available)
    error: Optional[Dict[str, Any]]  # Error if occurred
    metadata: Dict[str, Any] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        data = asdict(self)
        # Convert datetime to ISO format
        data['timestamp'] = self.timestamp.isoformat()
        return data


class ReplayBuffer:
    """
    Stores and manages session traces for debugging and replay.

    Features:
    - Screenshot storage with compression
    - Structured logging (JSONL)
    - Session replay capability
    - Data export for YOLO retraining
    - Audit trail generation
    """

    def __init__(self, session_dir: Path, save_screenshots: bool = True):
        """
        Initialize replay buffer.

        Args:
            session_dir: Directory to store session data
            save_screenshots: Whether to save screenshots
        """
        self.session_dir = Path(session_dir)
        self.save_screenshots = save_screenshots
        self.session_id = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Create session directory structure
        self.session_path = self.session_dir / self.session_id
        self.screenshots_path = self.session_path / "screenshots"
        self.logs_path = self.session_path / "logs"

        self.session_path.mkdir(parents=True, exist_ok=True)
        self.screenshots_path.mkdir(exist_ok=True)
        self.logs_path.mkdir(exist_ok=True)

        # Session log files
        self.actions_log = self.logs_path / "actions.jsonl"
        self.states_log = self.logs_path / "states.jsonl"
        self.errors_log = self.logs_path / "errors.jsonl"
        self.session_log = self.logs_path / "session.jsonl"

        # Session state
        self.steps: List[SessionStep] = []
        self.step_counter = 0
        self.session_start = datetime.now()

        logger.info(f"Replay buffer initialized: {self.session_path}")

    def record_step(
        self,
        frame: Optional[np.ndarray],
        state: str,
        detections: List[Dict[str, Any]],
        text_content: List[str],
        action: Optional[Dict[str, Any]] = None,
        action_result: Optional[Dict[str, Any]] = None,
        llm_reasoning: Optional[str] = None,
        error: Optional[Dict[str, Any]] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> SessionStep:
        """
        Record a single step in the session.

        Args:
            frame: Screenshot frame
            state: Current application state
            detections: YOLO detections
            text_content: OCR text
            action: Action taken
            action_result: Result of action
            llm_reasoning: LLM reasoning text
            error: Error information if occurred
            metadata: Additional metadata

        Returns:
            SessionStep object
        """
        self.step_counter += 1
        timestamp = datetime.now()

        # Save screenshot if enabled
        frame_path = None
        if self.save_screenshots and frame is not None:
            frame_path = self._save_screenshot(frame, self.step_counter)

        # Create session step
        step = SessionStep(
            step_id=self.step_counter,
            timestamp=timestamp,
            frame_path=str(frame_path) if frame_path else None,
            state=state,
            detections=detections,
            text_content=text_content,
            action=action,
            action_result=action_result,
            llm_reasoning=llm_reasoning,
            error=error,
            metadata=metadata or {}
        )

        self.steps.append(step)

        # Write to logs
        self._write_step_to_logs(step)

        return step

    def _save_screenshot(self, frame: np.ndarray, step_id: int) -> Path:
        """Save screenshot to disk"""
        if not CV2_AVAILABLE:
            logger.warning("OpenCV not available, cannot save screenshot")
            return None

        filename = f"step_{step_id:05d}.png"
        filepath = self.screenshots_path / filename

        # Convert RGB to BGR for OpenCV
        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

        # Save with compression
        cv2.imwrite(
            str(filepath),
            frame_bgr,
            [cv2.IMWRITE_PNG_COMPRESSION, 5]
        )

        return filepath

    def _write_step_to_logs(self, step: SessionStep):
        """Write step information to log files"""
        step_dict = step.to_dict()

        # Write complete step to session log
        self._append_jsonl(self.session_log, step_dict)

        # Write action to actions log
        if step.action:
            action_entry = {
                "step_id": step.step_id,
                "timestamp": step.timestamp.isoformat(),
                "action": step.action,
                "result": step.action_result
            }
            self._append_jsonl(self.actions_log, action_entry)

        # Write state to states log
        state_entry = {
            "step_id": step.step_id,
            "timestamp": step.timestamp.isoformat(),
            "state": step.state,
            "detections_count": len(step.detections),
            "text_count": len(step.text_content)
        }
        self._append_jsonl(self.states_log, state_entry)

        # Write error to errors log
        if step.error:
            error_entry = {
                "step_id": step.step_id,
                "timestamp": step.timestamp.isoformat(),
                "error": step.error,
                "state": step.state,
                "frame_path": step.frame_path
            }
            self._append_jsonl(self.errors_log, error_entry)

    def _append_jsonl(self, filepath: Path, data: Dict[str, Any]):
        """Append data to JSONL file"""
        with open(filepath, 'a') as f:
            f.write(json.dumps(data) + '\n')

    def get_session_summary(self) -> Dict[str, Any]:
        """
        Get summary of current session.

        Returns:
            Dictionary with session statistics
        """
        if not self.steps:
            return {
                "session_id": self.session_id,
                "total_steps": 0,
                "duration": 0,
                "actions": 0,
                "errors": 0
            }

        duration = (datetime.now() - self.session_start).total_seconds()
        actions = sum(1 for s in self.steps if s.action is not None)
        errors = sum(1 for s in self.steps if s.error is not None)

        # Action type breakdown
        action_types = {}
        for step in self.steps:
            if step.action:
                action_type = step.action.get("action_type", "unknown")
                action_types[action_type] = action_types.get(action_type, 0) + 1

        return {
            "session_id": self.session_id,
            "session_path": str(self.session_path),
            "total_steps": len(self.steps),
            "duration_seconds": duration,
            "total_actions": actions,
            "total_errors": errors,
            "action_types": action_types,
            "start_time": self.session_start.isoformat(),
            "screenshots_saved": self.save_screenshots
        }

    def export_for_training(self, output_dir: Path) -> Dict[str, Any]:
        """
        Export session data in format suitable for YOLO retraining.

        Args:
            output_dir: Directory to export data to

        Returns:
            Export statistics
        """
        output_dir = Path(output_dir)
        images_dir = output_dir / "images"
        labels_dir = output_dir / "labels"

        images_dir.mkdir(parents=True, exist_ok=True)
        labels_dir.mkdir(parents=True, exist_ok=True)

        exported = 0

        for step in self.steps:
            if not step.frame_path or not step.detections:
                continue

            # Copy/symlink image
            src_image = Path(step.frame_path)
            if src_image.exists():
                dst_image = images_dir / f"step_{step.step_id:05d}.png"

                # Read and save image
                if CV2_AVAILABLE:
                    img = cv2.imread(str(src_image))
                    cv2.imwrite(str(dst_image), img)

                    # Create YOLO format label file
                    # This is a simplified version - actual implementation
                    # would need proper normalization
                    label_file = labels_dir / f"step_{step.step_id:05d}.txt"
                    with open(label_file, 'w') as f:
                        for det in step.detections:
                            # YOLO format: class_id cx cy w h (normalized)
                            # This would need actual image dimensions
                            pass

                    exported += 1

        return {
            "exported_steps": exported,
            "output_dir": str(output_dir),
            "images_dir": str(images_dir),
            "labels_dir": str(labels_dir)
        }

    def replay_session(self, speed: float = 1.0) -> List[SessionStep]:
        """
        Replay recorded session.

        Args:
            speed: Playback speed multiplier

        Returns:
            List of session steps
        """
        logger.info(f"Replaying session {self.session_id} at {speed}x speed")

        for step in self.steps:
            logger.info(f"Step {step.step_id}: {step.state}")

            if step.action:
                logger.info(f"  Action: {step.action}")

            if step.error:
                logger.warning(f"  Error: {step.error}")

            # Simulate timing
            if len(self.steps) > step.step_id:
                next_step = self.steps[step.step_id]
                delay = (next_step.timestamp - step.timestamp).total_seconds()
                delay = delay / speed

                import time
                time.sleep(max(0.1, delay))

        return self.steps

    def load_session(self, session_id: str) -> bool:
        """
        Load a previous session from disk.

        Args:
            session_id: Session ID to load

        Returns:
            True if successful, False otherwise
        """
        session_path = self.session_dir / session_id
        session_log = session_path / "logs" / "session.jsonl"

        if not session_log.exists():
            logger.error(f"Session {session_id} not found")
            return False

        self.steps.clear()
        self.step_counter = 0

        with open(session_log, 'r') as f:
            for line in f:
                step_data = json.loads(line)
                # Reconstruct SessionStep
                # (simplified - would need proper deserialization)
                self.step_counter += 1

        logger.info(f"Loaded session {session_id} with {self.step_counter} steps")
        return True

    def get_error_screenshots(self) -> List[Path]:
        """Get list of screenshots where errors occurred"""
        error_screenshots = []
        for step in self.steps:
            if step.error and step.frame_path:
                error_screenshots.append(Path(step.frame_path))
        return error_screenshots

    def generate_audit_report(self, output_path: Optional[Path] = None) -> str:
        """
        Generate human-readable audit report.

        Args:
            output_path: Path to save report (optional)

        Returns:
            Report as string
        """
        summary = self.get_session_summary()

        report_lines = [
            "=" * 60,
            f"Automation Session Audit Report",
            "=" * 60,
            f"Session ID: {summary['session_id']}",
            f"Start Time: {summary['start_time']}",
            f"Duration: {summary['duration_seconds']:.2f} seconds",
            f"Total Steps: {summary['total_steps']}",
            f"Total Actions: {summary['total_actions']}",
            f"Total Errors: {summary['total_errors']}",
            "",
            "Action Breakdown:",
        ]

        for action_type, count in summary.get('action_types', {}).items():
            report_lines.append(f"  - {action_type}: {count}")

        report_lines.extend([
            "",
            "Recent Steps:",
            ""
        ])

        for step in self.steps[-10:]:
            report_lines.append(
                f"Step {step.step_id} [{step.timestamp.strftime('%H:%M:%S')}]: "
                f"{step.state}"
            )
            if step.action:
                report_lines.append(f"  Action: {step.action.get('action_type')}")
            if step.error:
                report_lines.append(f"  ERROR: {step.error.get('message')}")

        report_lines.append("=" * 60)

        report = "\n".join(report_lines)

        if output_path:
            with open(output_path, 'w') as f:
                f.write(report)

        return report

    def close(self):
        """Close the replay buffer and finalize session"""
        # Generate final report
        report_path = self.logs_path / "audit_report.txt"
        self.generate_audit_report(report_path)

        logger.info(f"Session {self.session_id} closed with {len(self.steps)} steps")
