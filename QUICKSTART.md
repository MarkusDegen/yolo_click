# Quick Start Guide

Get started with YOLO Click in 5 minutes!

## Prerequisites

- Python 3.8 or higher
- Screenshots of your application (50+ recommended)
- Annotation tool (LabelImg or Roboflow)

## Step 1: Installation

```bash
# Clone or download the repository
git clone https://github.com/yourusername/yolo_click.git
cd yolo_click

# Install dependencies
pip install -r requirements.txt
```

## Step 2: Prepare Your Dataset

### 2.1 Capture Screenshots

Take 50-200 screenshots of your application showing different UI states:
- Login screen
- Main interface
- Dialogs and popups
- Error messages
- Different data states

Save them to a folder: `datasets/my_app/images/`

### 2.2 Annotate UI Elements

Use [LabelImg](https://github.com/HumanSignal/labelImg):

```bash
pip install labelImg
labelImg datasets/my_app/images/
```

Annotate these common elements:
- Buttons (OK, Cancel, Submit, etc.)
- Input fields (Username, Password, etc.)
- Dialogs (Error, Warning, Confirmation)
- Menus
- Status indicators

Save annotations in YOLO format.

### 2.3 Split Dataset

Organize your dataset:

```
datasets/my_app/
├── images/
│   ├── train/  (80% of images)
│   └── val/    (20% of images)
└── labels/
    ├── train/  (corresponding annotations)
    └── val/
```

## Step 3: Configure Dataset

Edit `models/yolo/dataset.yaml`:

```yaml
path: ../datasets/my_app
train: images/train
val: images/val

names:
  0: OK_BUTTON
  1: CANCEL_BUTTON
  2: USERNAME_FIELD
  3: PASSWORD_FIELD
  4: LOGIN_BUTTON
  # Add your classes here

nc: 5  # Number of classes
```

## Step 4: Train YOLO Model

```bash
python examples/train_yolo.py --mode train --epochs 100 --device cpu
```

For GPU training (much faster):
```bash
python examples/train_yolo.py --mode train --epochs 100 --device cuda
```

Training typically takes:
- **CPU**: 30-60 minutes
- **GPU**: 5-15 minutes

The trained model will be saved to: `models/yolo/runs/legacy_app_ui/weights/best.pt`

## Step 5: Configure the System

Copy and edit the configuration file:

```bash
cp config.example.yaml config.yaml
```

Update the model path in `config.yaml`:

```yaml
yolo_model_path: "models/yolo/runs/legacy_app_ui/weights/best.pt"
```

## Step 6: Run Your First Automation

### Option A: Rule-Based (Recommended for Start)

Edit `examples/simple_automation.py` to add your automation rules:

```python
custom_rules = {
    "login_screen": {
        "sequence": [
            {"action": "click", "target": "USERNAME_FIELD"},
            {"action": "type_text", "parameters": {"text": "your_username"}},
            {"action": "click", "target": "PASSWORD_FIELD"},
            {"action": "type_text", "parameters": {"text": "your_password"}},
            {"action": "click", "target": "LOGIN_BUTTON"}
        ]
    }
}
```

Run it:

```bash
python examples/simple_automation.py
```

### Option B: LLM-Based (Advanced)

Set up your API key:

```bash
export OPENAI_API_KEY="your-api-key-here"
```

Edit the goal in `examples/llm_automation.py`, then run:

```bash
python examples/llm_automation.py
```

## Step 7: Review Results

After running, check the logs:

```
logs/
└── YYYYMMDD_HHMMSS/           # Your session
    ├── screenshots/            # Screenshots from each step
    └── logs/
        ├── session.jsonl       # Complete session log
        ├── actions.jsonl       # Actions taken
        ├── states.jsonl        # Application states
        ├── errors.jsonl        # Errors encountered
        └── audit_report.txt    # Human-readable summary
```

## Troubleshooting

### Model not detecting elements?

1. **Lower confidence threshold** in `config.yaml`:
   ```yaml
   yolo_confidence: 0.3  # Try lower value
   ```

2. **Check your training**:
   ```bash
   python examples/train_yolo.py --mode test --model models/yolo/runs/legacy_app_ui/weights/best.pt --image path/to/test/image.png
   ```

3. **Add more training data** for poorly detected classes

### Actions not executing?

1. **Check element detection** - review screenshots in logs
2. **Verify target names** match your trained classes
3. **Ensure application window has focus**
4. **Enable debug logging**:
   ```yaml
   log_level: "DEBUG"
   ```

### System getting stuck?

1. **Add explicit wait actions**:
   ```python
   {"action": "wait", "parameters": {"seconds": 2.0}}
   ```

2. **Check for unexpected popups** in screenshots
3. **Review state detection** in logs

## Next Steps

1. **Improve Your Model**:
   - Add more screenshots showing edge cases
   - Balance your dataset (equal examples per class)
   - Retrain with more epochs

2. **Create Complex Workflows**:
   - Chain multiple actions
   - Add conditional logic
   - Handle different application states

3. **Integrate with Your Agent Framework**:
   - LangChain
   - AutoGen
   - CrewAI
   - Custom agents

4. **Deploy in Production**:
   - Set up continuous logging
   - Monitor error rates
   - Implement alerting

## Common Workflows

### Login and Navigate

```python
rules = {
    "login_screen": {
        "sequence": [
            {"action": "click", "target": "USERNAME_FIELD"},
            {"action": "type_text", "parameters": {"text": "admin"}},
            {"action": "press_key", "parameters": {"key": "tab"}},
            {"action": "type_text", "parameters": {"text": "pass123"}},
            {"action": "press_key", "parameters": {"key": "enter"}},
            {"action": "wait", "parameters": {"seconds": 2.0}}
        ]
    },
    "main_screen": {
        "sequence": [
            {"action": "click", "target": "MENU_TOOLS"},
            {"action": "click", "target": "MENU_REPORTS"}
        ]
    }
}
```

### Form Filling

```python
rules = {
    "form_empty": {
        "sequence": [
            {"action": "click", "target": "NAME_FIELD"},
            {"action": "type_text", "parameters": {"text": "John Doe"}},
            {"action": "press_key", "parameters": {"key": "tab"}},
            {"action": "type_text", "parameters": {"text": "john@example.com"}},
            {"action": "click", "target": "SUBMIT_BUTTON"}
        ]
    }
}
```

### Error Handling

```python
rules = {
    "error_dialog": {
        "action": "click",
        "target": "OK_BUTTON"
    },
    "warning_dialog": {
        "action": "click",
        "target": "CONTINUE_BUTTON"
    }
}
```

## Resources

- **Full Documentation**: See [README.md](README.md)
- **API Reference**: See module docstrings
- **Examples**: Check `examples/` directory
- **Issues**: Report bugs on GitHub

## Tips for Success

1. **Start Simple**: Begin with a single workflow
2. **Iterate**: Add screenshots and retrain as needed
3. **Monitor**: Check logs after each run
4. **Test**: Validate on different application states
5. **Document**: Keep notes on your class definitions

Happy Automating! 🚀
