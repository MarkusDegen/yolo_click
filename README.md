# YOLO Click - Agentic Legacy App Automation System

A vision-based, agent-controlled automation system for legacy desktop applications. This system replaces brittle macro recorders with robust YOLO-powered UI detection, OCR text reading, and LLM-based decision making.

## Features

- **Vision-Based UI Detection**: Uses YOLOv8/v10 to detect buttons, fields, dialogs, and other UI elements
- **OCR Text Reading**: PaddleOCR and Tesseract support for reading on-screen text
- **Agent-Controlled**: Compatible with LangChain, AutoGen, CrewAI, and custom agent frameworks
- **State Management**: Intelligent application state interpretation
- **Error Handling**: Robust retry logic with exponential backoff and stuck state detection
- **Session Replay**: Complete logging of actions, screenshots, and decisions
- **Multi-Platform**: Supports local desktop, RDP, VNC, and Citrix environments

## Architecture

```
Screen Capture → YOLO Detection → OCR → UI Element Map → State Interpreter
                                                               ↓
                                                          Agent Orchestrator
                                                               ↓
                                                        Automation Driver
                                                               ↓
                                                        Execute Actions
```

## Installation

### Requirements

- Python 3.8+
- Windows, macOS, or Linux
- (Optional) CUDA for GPU acceleration

### Install from source

```bash
git clone https://github.com/yourusername/yolo_click.git
cd yolo_click
pip install -r requirements.txt
```

Or install as a package:

```bash
pip install -e .
```

### Optional Dependencies

For LLM-based orchestrators:

```bash
pip install langchain openai anthropic
```

## Quick Start

### 1. Train Your YOLO Model

First, you need to train a YOLO model on your application's UI:

1. Capture 50-200 screenshots of your application
2. Annotate UI elements using [LabelImg](https://github.com/HumanSignal/labelImg) or [Roboflow](https://roboflow.com/)
3. Define classes for your UI elements (buttons, fields, dialogs, etc.)
4. Train using Ultralytics YOLO:

```python
from ultralytics import YOLO

# Load a pretrained model
model = YOLO('yolov8n.pt')

# Train on your dataset
model.train(
    data='dataset.yaml',
    epochs=100,
    imgsz=640,
    batch=16
)
```

5. Save the trained model to `models/yolo/best.pt`

### 2. Configure the System

Copy the example configuration:

```bash
cp config.example.yaml config.yaml
```

Edit `config.yaml` to match your setup:

```yaml
yolo_model_path: "models/yolo/best.pt"
yolo_confidence: 0.5
ocr_engine: "paddle"
capture_mode: "local"
orchestrator_type: "rule_based"
```

### 3. Create Your Automation Script

```python
from main_loop import AutomationSystem
from agents import RuleBasedOrchestrator
from config import load_config

# Load configuration
config = load_config("config.yaml")

# Create orchestrator with custom rules
orchestrator = RuleBasedOrchestrator(
    rules={
        "login_screen": {
            "sequence": [
                {"action": "click", "target": "USERNAME_FIELD"},
                {"action": "type_text", "parameters": {"text": "admin"}},
                {"action": "click", "target": "PASSWORD_FIELD"},
                {"action": "type_text", "parameters": {"text": "password"}},
                {"action": "click", "target": "LOGIN_BUTTON"}
            ]
        }
    }
)

# Initialize and run automation
system = AutomationSystem(
    yolo_model_path=config.yolo_model_path,
    orchestrator=orchestrator,
    session_dir="./logs"
)

summary = system.run()
print(f"Automation complete: {summary['total_steps']} steps")
```

### 4. Run the Automation

```bash
python main_loop.py
```

## Usage Guide

### Rule-Based Automation

For simple, deterministic workflows:

```python
from agents import RuleBasedOrchestrator, ActionType

rules = {
    "error_dialog": {
        "action": "click",
        "target": "OK_BUTTON"
    },
    "confirmation_required": {
        "action": "click",
        "target": "YES_BUTTON"
    }
}

orchestrator = RuleBasedOrchestrator(rules=rules)
```

### LLM-Based Automation

For complex, adaptive workflows:

```python
from agents import LLMOrchestrator
from openai import OpenAI

client = OpenAI(api_key="your-api-key")

def llm_function(prompt: str) -> str:
    response = client.chat.completions.create(
        model="gpt-4",
        messages=[{"role": "user", "content": prompt}]
    )
    return response.choices[0].message.content

orchestrator = LLMOrchestrator(llm_function=llm_function)
```

### LangChain Integration

```python
from langchain.llms import OpenAI
from agents.orchestrator import create_langchain_orchestrator

llm = OpenAI(temperature=0)
orchestrator = create_langchain_orchestrator(llm)
```

### Custom Agent Integration

Implement your own orchestrator:

```python
from agents import BaseOrchestrator, AgentAction, ActionType

class MyCustomOrchestrator(BaseOrchestrator):
    def decide_action(self, observation):
        # Your decision logic here
        return AgentAction(
            action_type=ActionType.CLICK,
            target="SUBMIT_BUTTON",
            reason="Custom logic"
        )

    def update_workflow(self, result):
        # Update internal state
        pass
```

## Advanced Features

### Error Recovery

The system includes automatic error recovery:

```python
from agents import ErrorManager, ErrorType, ErrorSeverity

error_manager = ErrorManager()

# Errors are automatically handled with retry logic
# Configure retry behavior:
error_manager.retry_config.max_retries = 5
error_manager.retry_config.initial_delay = 2.0
```

### Session Replay

Review past automation sessions:

```python
from agents import ReplayBuffer
from pathlib import Path

# Load a previous session
buffer = ReplayBuffer(session_dir=Path("./logs"))
buffer.load_session("20240115_143022")

# Replay the session
steps = buffer.replay_session(speed=2.0)

# Generate audit report
report = buffer.generate_audit_report()
print(report)
```

### Export for YOLO Retraining

Export session data to improve your model:

```python
buffer.export_for_training(output_dir=Path("./training_data"))
```

### Custom State Detection

Extend state detection for your application:

```python
from agents import StateInterpreter, ApplicationState

interpreter = StateInterpreter()

# Add custom detection rules
# (Implementation depends on your specific application)
```

## Project Structure

```
yolo_click/
├── agents/                 # Core agent components
│   ├── yolo_detector.py   # YOLO-based UI detection
│   ├── ocr_engine.py      # OCR text reading
│   ├── ui_element_map.py  # Unified UI representation
│   ├── state_interpreter.py # State detection
│   ├── orchestrator.py    # Agent decision-making
│   ├── error_manager.py   # Error handling
│   └── replay_buffer.py   # Session logging
├── automation/            # Automation drivers
│   └── driver.py          # Mouse/keyboard control
├── capture/               # Screen capture
│   └── screen_capture.py  # Multi-source capture
├── models/                # YOLO models
│   └── yolo/
│       └── best.pt        # Trained YOLO model
├── logs/                  # Session logs
├── config.py              # Configuration management
├── main_loop.py           # Main control loop
└── README.md
```

## Training Your YOLO Model

### Dataset Preparation

1. **Capture Screenshots**: 50-200 images of your application
2. **Annotate**: Use LabelImg or Roboflow
3. **Define Classes**: Common UI element types

Example classes:

```yaml
names:
  0: OK_BUTTON
  1: CANCEL_BUTTON
  2: USERNAME_FIELD
  3: PASSWORD_FIELD
  4: LOGIN_BUTTON
  5: MENU_FILE
  6: MENU_EDIT
  7: ERROR_DIALOG
  8: STATUS_BAR
  9: TABLE_CELL
```

### Training Script

```python
from ultralytics import YOLO

model = YOLO('yolov8n.pt')

results = model.train(
    data='models/yolo/dataset.yaml',
    epochs=100,
    imgsz=640,
    batch=16,
    name='legacy_app_ui'
)
```

### Best Practices

- Include variations: different window states, themes, sizes
- Label consistently: same element types get same class
- Balance dataset: similar numbers of each class
- Augmentation: YOLO applies automatically
- Validation: 20% of data for validation

## Configuration Reference

### config.yaml

```yaml
# YOLO Configuration
yolo_model_path: "models/yolo/best.pt"
yolo_confidence: 0.5      # Detection confidence threshold
yolo_iou: 0.45            # IoU threshold for NMS
yolo_device: "cpu"        # "cpu", "cuda", or "mps"
yolo_imgsz: 640           # Input image size

# OCR Configuration
ocr_engine: "paddle"      # "paddle" or "tesseract"
ocr_language: "en"        # Language code
ocr_confidence: 0.5       # Text confidence threshold
ocr_use_gpu: false        # Use GPU for OCR

# Screen Capture
capture_mode: "local"     # "local", "rdp", "vnc"
capture_monitor: 1        # Monitor to capture
capture_fps: 10           # Capture framerate

# Automation
automation_safety_enabled: true
automation_action_delay: 0.1

# Orchestrator
orchestrator_type: "rule_based"  # or "llm"

# Logging
log_level: "INFO"
log_dir: "./logs"
save_screenshots: true

# Control Loop
max_iterations: 1000
```

## Troubleshooting

### YOLO Not Detecting Elements

- Lower `yolo_confidence` threshold
- Retrain model with more diverse screenshots
- Check if element is visible and not occluded
- Verify model is loaded correctly

### OCR Not Reading Text

- Increase image resolution
- Try different OCR engine (Paddle vs Tesseract)
- Check text contrast and size
- Lower `ocr_confidence` threshold

### Actions Not Executing

- Verify element coordinates are correct
- Check if `automation_safety_enabled` is blocking
- Ensure application window has focus
- Review action logs in `logs/` directory

### System Getting Stuck

- Review stuck state detection threshold
- Add explicit wait actions between steps
- Check for unexpected popups/dialogs
- Enable debug logging: `log_level: "DEBUG"`

## Performance Optimization

### GPU Acceleration

Enable GPU for YOLO and OCR:

```yaml
yolo_device: "cuda"
ocr_use_gpu: true
```

### Reduce Capture Frequency

Lower FPS for less demanding applications:

```yaml
capture_fps: 5  # Default is 10
```

### Model Optimization

Use smaller YOLO model for speed:

```python
# YOLOv8n (fastest)
model = YOLO('yolov8n.pt')

# YOLOv8s (balanced)
model = YOLO('yolov8s.pt')
```

## Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch
3. Add tests for new features
4. Submit a pull request

## License

MIT License - see LICENSE file for details

## Citation

If you use this project in research, please cite:

```bibtex
@software{yolo_click,
  title = {YOLO Click: Agentic Legacy App Automation},
  author = {Your Name},
  year = {2024},
  url = {https://github.com/yourusername/yolo_click}
}
```

## Support

- Documentation: [docs/](docs/)
- Issues: [GitHub Issues](https://github.com/yourusername/yolo_click/issues)
- Discussions: [GitHub Discussions](https://github.com/yourusername/yolo_click/discussions)

## Acknowledgments

- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)
- [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR)
- [PyAutoGUI](https://github.com/asweigart/pyautogui)
