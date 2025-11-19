"""
Main Control Loop

Orchestrates the complete automation system:
- Screen capture → YOLO/OCR → State interpretation → Agent decision → Action execution
- Error handling and recovery
- Logging and replay
"""

import logging
import time
from pathlib import Path
from typing import Optional, Dict, Any
from datetime import datetime

import numpy as np

from capture.screen_capture import ScreenCapture, CaptureConfig, CaptureMode
from agents.yolo_detector import YOLODetector, YOLOConfig
from agents.ocr_engine import OCRReader, OCRConfig, OCREngine
from agents.ui_element_map import UIElementMapBuilder
from agents.state_interpreter import StateInterpreter
from agents.orchestrator import BaseOrchestrator, AgentObservation, ActionType
from agents.error_manager import ErrorManager, ErrorType, ErrorSeverity
from automation.driver import AutomationDriver
from agents.replay_buffer import ReplayBuffer


logger = logging.getLogger(__name__)


class AutomationSystem:
    """
    Main automation system that integrates all components.

    This is the primary entry point for running automated workflows.
    """

    def __init__(
        self,
        yolo_model_path: str,
        orchestrator: BaseOrchestrator,
        session_dir: str = "./logs",
        capture_config: Optional[CaptureConfig] = None,
        yolo_config: Optional[YOLOConfig] = None,
        ocr_config: Optional[OCRConfig] = None,
        save_screenshots: bool = True,
        max_iterations: int = 1000
    ):
        """
        Initialize automation system.

        Args:
            yolo_model_path: Path to YOLO model weights
            orchestrator: Agent orchestrator for decision-making
            session_dir: Directory to save session logs
            capture_config: Screen capture configuration
            yolo_config: YOLO detector configuration
            ocr_config: OCR configuration
            save_screenshots: Whether to save screenshots
            max_iterations: Maximum control loop iterations
        """
        self.orchestrator = orchestrator
        self.max_iterations = max_iterations
        self.current_iteration = 0

        # Initialize components
        logger.info("Initializing automation system...")

        # Screen capture
        self.capture_config = capture_config or CaptureConfig(
            mode=CaptureMode.LOCAL,
            fps=10
        )
        self.screen_capture = ScreenCapture(self.capture_config)

        # YOLO detector
        self.yolo_config = yolo_config or YOLOConfig(
            model_path=yolo_model_path,
            confidence_threshold=0.5,
            device="cpu"
        )
        self.yolo_detector = YOLODetector(self.yolo_config)

        # OCR reader
        self.ocr_config = ocr_config or OCRConfig(
            engine=OCREngine.PADDLE,
            confidence_threshold=0.5
        )
        self.ocr_reader = OCRReader(self.ocr_config)

        # UI element map builder
        self.map_builder = UIElementMapBuilder()

        # State interpreter
        self.state_interpreter = StateInterpreter()

        # Automation driver
        self.driver = AutomationDriver(safety_enabled=True)

        # Error manager
        self.error_manager = ErrorManager()

        # Replay buffer
        self.replay_buffer = ReplayBuffer(
            session_dir=Path(session_dir),
            save_screenshots=save_screenshots
        )

        logger.info("Automation system initialized successfully")

    def run(self) -> Dict[str, Any]:
        """
        Run the main control loop.

        Returns:
            Session summary
        """
        logger.info("Starting automation control loop...")

        try:
            while self.current_iteration < self.max_iterations:
                self.current_iteration += 1
                logger.info(f"--- Iteration {self.current_iteration} ---")

                # Execute one iteration of the control loop
                should_continue = self._execute_iteration()

                if not should_continue:
                    logger.info("Control loop terminating")
                    break

                # Small delay between iterations
                time.sleep(0.1)

        except KeyboardInterrupt:
            logger.info("Control loop interrupted by user")

        except Exception as e:
            logger.error(f"Control loop error: {e}", exc_info=True)
            self.error_manager.handle_error(
                error_type=ErrorType.UNKNOWN,
                message=str(e),
                severity=ErrorSeverity.CRITICAL
            )

        finally:
            self._cleanup()

        return self.replay_buffer.get_session_summary()

    def _execute_iteration(self) -> bool:
        """
        Execute one iteration of the control loop.

        Returns:
            True to continue, False to stop
        """
        try:
            # Step 1: Capture screen
            frame = self._capture_screen()
            if frame is None:
                return self._handle_capture_failure()

            # Step 2: Detect UI elements (YOLO)
            yolo_detections = self._detect_elements(frame)

            # Step 3: Read text (OCR)
            ocr_detections = self._read_text(frame)

            # Step 4: Build UI element map
            ui_map = self._build_ui_map(frame, yolo_detections, ocr_detections)

            # Step 5: Interpret state
            state_context = self._interpret_state(ui_map)

            # Step 6: Create observation for agent
            observation = self._create_observation(ui_map, state_context)

            # Step 7: Agent decides action
            action = self._decide_action(observation)

            # Step 8: Execute action
            action_result = self._execute_action(action, ui_map)

            # Step 9: Record to replay buffer
            self._record_step(
                frame=frame,
                state_context=state_context,
                yolo_detections=yolo_detections,
                ocr_detections=ocr_detections,
                action=action,
                action_result=action_result
            )

            # Step 10: Update orchestrator
            self.orchestrator.update_workflow(action_result.to_dict())

            # Check if we should continue
            return self._should_continue(state_context)

        except Exception as e:
            logger.error(f"Iteration error: {e}", exc_info=True)
            error_ctx = self.error_manager.handle_error(
                error_type=ErrorType.UNKNOWN,
                message=str(e),
                severity=ErrorSeverity.MEDIUM
            )
            return self.error_manager.should_continue(error_ctx)

    def _capture_screen(self) -> Optional[np.ndarray]:
        """Capture screen frame"""
        try:
            frame = self.screen_capture.capture_frame()
            return frame
        except Exception as e:
            logger.error(f"Screen capture failed: {e}")
            self.error_manager.handle_error(
                error_type=ErrorType.SCREEN_CAPTURE_FAILED,
                message=str(e),
                severity=ErrorSeverity.MEDIUM
            )
            return None

    def _handle_capture_failure(self) -> bool:
        """Handle screen capture failure"""
        logger.warning("Screen capture failed, retrying...")
        time.sleep(1.0)
        return True  # Continue trying

    def _detect_elements(self, frame: np.ndarray) -> list:
        """Detect UI elements using YOLO"""
        try:
            detections = self.yolo_detector.detect(frame)
            logger.debug(f"YOLO detected {len(detections)} elements")
            return detections
        except Exception as e:
            logger.error(f"YOLO detection failed: {e}")
            self.error_manager.handle_error(
                error_type=ErrorType.DETECTION_FAILED,
                message=f"YOLO: {str(e)}",
                severity=ErrorSeverity.MEDIUM
            )
            return []

    def _read_text(self, frame: np.ndarray) -> list:
        """Read text using OCR"""
        try:
            detections = self.ocr_reader.read_text(frame)
            logger.debug(f"OCR detected {len(detections)} text regions")
            return detections
        except Exception as e:
            logger.error(f"OCR failed: {e}")
            self.error_manager.handle_error(
                error_type=ErrorType.DETECTION_FAILED,
                message=f"OCR: {str(e)}",
                severity=ErrorSeverity.LOW
            )
            return []

    def _build_ui_map(self, frame: np.ndarray, yolo_detections: list, ocr_detections: list):
        """Build unified UI element map"""
        ui_map = self.map_builder.build(
            frame=frame,
            yolo_detections=yolo_detections,
            ocr_detections=ocr_detections,
            merge_text=True
        )
        return ui_map

    def _interpret_state(self, ui_map):
        """Interpret application state"""
        state_context = self.state_interpreter.interpret(ui_map)
        logger.info(f"State: {state_context.state.value} ({state_context.confidence:.2f})")
        return state_context

    def _create_observation(self, ui_map, state_context):
        """Create observation for agent"""
        available_elements = [
            e.to_dict() for e in list(ui_map.elements.values())[:20]  # Limit for performance
        ]

        error_context = None
        if self.error_manager.error_history:
            last_error = self.error_manager.error_history[-1]
            error_context = last_error.to_dict()

        observation = AgentObservation(
            state_context=state_context,
            ui_map=ui_map,
            available_elements=available_elements,
            text_content=ui_map.get_text_content(),
            error_context=error_context
        )

        return observation

    def _decide_action(self, observation):
        """Let agent decide action"""
        try:
            action = self.orchestrator.decide_action(observation)
            logger.info(f"Action: {action.action_type.value} on {action.target}")
            if action.reason:
                logger.debug(f"Reason: {action.reason}")
            return action
        except Exception as e:
            logger.error(f"Action decision failed: {e}")
            # Default to wait action
            from agents.orchestrator import AgentAction
            return AgentAction(
                action_type=ActionType.WAIT,
                parameters={"seconds": 1.0},
                reason="Decision failed"
            )

    def _execute_action(self, action, ui_map):
        """Execute the decided action"""
        try:
            # Resolve target element if needed
            target_coords = self._resolve_target(action, ui_map)

            # Execute based on action type
            if action.action_type == ActionType.CLICK:
                if target_coords:
                    return self.driver.click(*target_coords)
                else:
                    raise ValueError(f"Could not resolve target: {action.target}")

            elif action.action_type == ActionType.DOUBLE_CLICK:
                if target_coords:
                    return self.driver.double_click(*target_coords)
                else:
                    raise ValueError(f"Could not resolve target: {action.target}")

            elif action.action_type == ActionType.TYPE_TEXT:
                text = action.parameters.get("text", "")
                return self.driver.type_text(text)

            elif action.action_type == ActionType.PRESS_KEY:
                key = action.parameters.get("key", "enter")
                return self.driver.press_key(key)

            elif action.action_type == ActionType.HOTKEY:
                keys = action.parameters.get("keys", [])
                return self.driver.hotkey(*keys)

            elif action.action_type == ActionType.WAIT:
                seconds = action.parameters.get("seconds", 1.0)
                return self.driver.wait(seconds)

            elif action.action_type == ActionType.SCROLL:
                clicks = action.parameters.get("clicks", 3)
                return self.driver.scroll(clicks)

            else:
                logger.warning(f"Unknown action type: {action.action_type}")
                return self.driver.wait(0.5)

        except Exception as e:
            logger.error(f"Action execution failed: {e}")
            self.error_manager.handle_error(
                error_type=ErrorType.ACTION_FAILED,
                message=str(e),
                severity=ErrorSeverity.MEDIUM
            )

            from automation.driver import ActionResult
            return ActionResult(
                success=False,
                action_type=action.action_type.value,
                message=str(e),
                duration=0.0
            )

    def _resolve_target(self, action, ui_map) -> Optional[tuple]:
        """Resolve action target to screen coordinates"""
        if not action.target:
            return None

        # Try to find element by ID
        element = ui_map.get_element(action.target)

        if not element:
            # Try to find by class
            elements = ui_map.find_elements_by_class(action.target)
            if elements:
                element = elements[0]  # Take first match

        if not element:
            # Try to find by text
            element = ui_map.find_element_by_text(action.target)

        if element:
            return element.center

        logger.warning(f"Could not resolve target: {action.target}")
        return None

    def _record_step(self, frame, state_context, yolo_detections, ocr_detections, action, action_result):
        """Record step to replay buffer"""
        try:
            self.replay_buffer.record_step(
                frame=frame,
                state=state_context.state.value,
                detections=[d.to_dict() for d in yolo_detections],
                text_content=[d.text for d in ocr_detections],
                action=action.to_dict() if action else None,
                action_result=action_result.to_dict() if action_result else None,
                error=None  # Would include error if occurred
            )
        except Exception as e:
            logger.error(f"Failed to record step: {e}")

    def _should_continue(self, state_context) -> bool:
        """Determine if control loop should continue"""
        # Check if stuck
        if self.error_manager.is_stuck():
            logger.warning("System is stuck, stopping")
            return False

        # Check for terminal states
        # (This would be customized based on your workflow)

        return True

    def _cleanup(self):
        """Clean up resources"""
        logger.info("Cleaning up...")

        self.screen_capture.close()
        self.replay_buffer.close()

        # Print session summary
        summary = self.replay_buffer.get_session_summary()
        logger.info(f"Session completed: {summary['total_steps']} steps in {summary['duration_seconds']:.2f}s")
        logger.info(f"Session logs: {summary['session_path']}")


def main():
    """
    Example main function showing how to use the automation system.
    """
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )

    # Create a simple rule-based orchestrator for demo
    from agents.orchestrator import RuleBasedOrchestrator
    orchestrator = RuleBasedOrchestrator()

    # Initialize automation system
    system = AutomationSystem(
        yolo_model_path="models/yolo/best.pt",
        orchestrator=orchestrator,
        session_dir="./logs",
        save_screenshots=True,
        max_iterations=100
    )

    # Run the automation
    summary = system.run()

    print("\n" + "=" * 60)
    print("Automation Session Complete")
    print("=" * 60)
    print(f"Total Steps: {summary['total_steps']}")
    print(f"Duration: {summary['duration_seconds']:.2f} seconds")
    print(f"Actions: {summary['total_actions']}")
    print(f"Errors: {summary['total_errors']}")
    print(f"Logs: {summary['session_path']}")
    print("=" * 60)


if __name__ == "__main__":
    main()
