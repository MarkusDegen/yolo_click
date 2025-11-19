"""
YOLO Click - Agentic Legacy App Automation System

A vision-based, agent-controlled automation system for legacy desktop applications.

Main Components:
- Screen capture from local/remote sources
- YOLO-based UI element detection
- OCR text reading
- State interpretation
- LLM/Rule-based orchestration
- Automated action execution
- Session logging and replay

Quick Start:
    from main_loop import AutomationSystem
    from agents import RuleBasedOrchestrator

    orchestrator = RuleBasedOrchestrator()
    system = AutomationSystem(
        yolo_model_path="models/yolo/best.pt",
        orchestrator=orchestrator
    )
    system.run()

For more information, see README.md
"""

__version__ = "0.1.0"
__author__ = "Your Name"

from main_loop import AutomationSystem
from config import load_config, SystemConfig

__all__ = [
    'AutomationSystem',
    'load_config',
    'SystemConfig',
]
