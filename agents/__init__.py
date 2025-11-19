"""
Agents Module

Contains all agent-related components:
- YOLO detector
- OCR engine
- State interpreter
- Orchestrator
- Error manager
- Replay buffer
"""

from agents.yolo_detector import YOLODetector, YOLOConfig, Detection
from agents.ocr_engine import OCRReader, OCRConfig, TextDetection, OCREngine
from agents.ui_element_map import UIElementMap, UIElement, UIElementMapBuilder
from agents.state_interpreter import StateInterpreter, StateContext, ApplicationState
from agents.orchestrator import (
    BaseOrchestrator,
    RuleBasedOrchestrator,
    LLMOrchestrator,
    AgentAction,
    AgentObservation,
    ActionType
)
from agents.error_manager import ErrorManager, ErrorContext, ErrorType, ErrorSeverity
from agents.replay_buffer import ReplayBuffer, SessionStep

__all__ = [
    # YOLO
    'YOLODetector',
    'YOLOConfig',
    'Detection',

    # OCR
    'OCRReader',
    'OCRConfig',
    'TextDetection',
    'OCREngine',

    # UI Map
    'UIElementMap',
    'UIElement',
    'UIElementMapBuilder',

    # State
    'StateInterpreter',
    'StateContext',
    'ApplicationState',

    # Orchestrator
    'BaseOrchestrator',
    'RuleBasedOrchestrator',
    'LLMOrchestrator',
    'AgentAction',
    'AgentObservation',
    'ActionType',

    # Error Management
    'ErrorManager',
    'ErrorContext',
    'ErrorType',
    'ErrorSeverity',

    # Replay
    'ReplayBuffer',
    'SessionStep',
]
