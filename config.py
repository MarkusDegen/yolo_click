"""
Configuration Management

Centralized configuration for the automation system.
Supports YAML and JSON config files.
"""

import yaml
import json
import logging
from pathlib import Path
from typing import Dict, Any, Optional
from dataclasses import dataclass, field, asdict


logger = logging.getLogger(__name__)


@dataclass
class SystemConfig:
    """Complete system configuration"""

    # YOLO Configuration
    yolo_model_path: str = "models/yolo/best.pt"
    yolo_confidence: float = 0.5
    yolo_iou: float = 0.45
    yolo_device: str = "cpu"
    yolo_imgsz: int = 640

    # OCR Configuration
    ocr_engine: str = "paddle"  # "paddle" or "tesseract"
    ocr_language: str = "en"
    ocr_confidence: float = 0.5
    ocr_use_gpu: bool = False

    # Screen Capture Configuration
    capture_mode: str = "local"  # "local", "rdp", "vnc"
    capture_monitor: int = 1
    capture_fps: int = 10
    capture_resize_width: Optional[int] = None
    capture_resize_height: Optional[int] = None

    # Automation Configuration
    automation_safety_enabled: bool = True
    automation_action_delay: float = 0.1

    # Orchestrator Configuration
    orchestrator_type: str = "rule_based"  # "rule_based", "llm"
    orchestrator_max_retries: int = 3

    # Error Handling Configuration
    error_max_retries: int = 3
    error_initial_delay: float = 1.0
    error_max_delay: float = 30.0
    error_backoff_multiplier: float = 2.0

    # Logging Configuration
    log_level: str = "INFO"
    log_dir: str = "./logs"
    save_screenshots: bool = True

    # Control Loop Configuration
    max_iterations: int = 1000
    iteration_delay: float = 0.1

    # Custom Rules (for rule-based orchestrator)
    custom_rules: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'SystemConfig':
        """Create from dictionary"""
        # Filter out unknown keys
        valid_keys = {f.name for f in cls.__dataclass_fields__.values()}
        filtered_data = {k: v for k, v in data.items() if k in valid_keys}
        return cls(**filtered_data)

    @classmethod
    def from_yaml(cls, filepath: Path) -> 'SystemConfig':
        """Load configuration from YAML file"""
        filepath = Path(filepath)
        if not filepath.exists():
            raise FileNotFoundError(f"Config file not found: {filepath}")

        with open(filepath, 'r') as f:
            data = yaml.safe_load(f)

        logger.info(f"Loaded configuration from {filepath}")
        return cls.from_dict(data)

    @classmethod
    def from_json(cls, filepath: Path) -> 'SystemConfig':
        """Load configuration from JSON file"""
        filepath = Path(filepath)
        if not filepath.exists():
            raise FileNotFoundError(f"Config file not found: {filepath}")

        with open(filepath, 'r') as f:
            data = json.load(f)

        logger.info(f"Loaded configuration from {filepath}")
        return cls.from_dict(data)

    def to_yaml(self, filepath: Path):
        """Save configuration to YAML file"""
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)

        with open(filepath, 'w') as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False, sort_keys=False)

        logger.info(f"Saved configuration to {filepath}")

    def to_json(self, filepath: Path):
        """Save configuration to JSON file"""
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)

        with open(filepath, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)

        logger.info(f"Saved configuration to {filepath}")


def load_config(filepath: str) -> SystemConfig:
    """
    Load configuration from file (auto-detect format).

    Args:
        filepath: Path to config file (.yaml, .yml, or .json)

    Returns:
        SystemConfig object
    """
    filepath = Path(filepath)

    if filepath.suffix in ['.yaml', '.yml']:
        return SystemConfig.from_yaml(filepath)
    elif filepath.suffix == '.json':
        return SystemConfig.from_json(filepath)
    else:
        raise ValueError(f"Unsupported config format: {filepath.suffix}")


def create_default_config(filepath: str = "config.yaml"):
    """
    Create a default configuration file.

    Args:
        filepath: Path where to save the config file
    """
    config = SystemConfig()
    filepath = Path(filepath)

    if filepath.suffix in ['.yaml', '.yml']:
        config.to_yaml(filepath)
    elif filepath.suffix == '.json':
        config.to_json(filepath)
    else:
        # Default to YAML
        config.to_yaml(filepath)

    logger.info(f"Created default configuration at {filepath}")
