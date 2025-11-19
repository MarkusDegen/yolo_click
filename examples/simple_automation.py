"""
Simple Automation Example

This example demonstrates a basic automation workflow using the YOLO Click system.
Customize this for your specific application.
"""

import logging
from pathlib import Path

from main_loop import AutomationSystem
from agents import RuleBasedOrchestrator, ActionType
from config import load_config

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__)


def main():
    """
    Example automation workflow.

    This script demonstrates:
    1. Loading configuration
    2. Creating a rule-based orchestrator
    3. Running the automation system
    """

    # Load configuration
    config_path = Path("config.yaml")
    if not config_path.exists():
        logger.error("Config file not found. Copy config.example.yaml to config.yaml")
        return

    config = load_config(str(config_path))

    # Define automation rules
    # Customize these for your application
    custom_rules = {
        # Handle error dialogs
        "error_dialog": {
            "action": "click",
            "target": "OK_BUTTON"
        },

        # Handle confirmation dialogs
        "confirmation_required": {
            "action": "click",
            "target": "YES_BUTTON"
        },

        # Login workflow
        "login_screen": {
            "sequence": [
                {"action": "click", "target": "USERNAME_FIELD"},
                {"action": "type_text", "parameters": {"text": "admin"}},
                {"action": "press_key", "parameters": {"key": "tab"}},
                {"action": "type_text", "parameters": {"text": "password"}},
                {"action": "press_key", "parameters": {"key": "enter"}}
            ]
        },

        # Data entry workflow
        "form_empty": {
            "sequence": [
                {"action": "click", "target": "FIRST_FIELD"},
                {"action": "type_text", "parameters": {"text": "Sample Data"}},
                {"action": "click", "target": "SUBMIT_BUTTON"},
                {"action": "wait", "parameters": {"seconds": 2.0}}
            ]
        },

        # Handle unexpected popups
        "unexpected_popup": {
            "action": "press_key",
            "parameters": {"key": "esc"}
        }
    }

    # Create orchestrator with custom rules
    orchestrator = RuleBasedOrchestrator(rules=custom_rules)

    # Initialize automation system
    logger.info("Initializing automation system...")
    system = AutomationSystem(
        yolo_model_path=config.yolo_model_path,
        orchestrator=orchestrator,
        session_dir=config.log_dir,
        save_screenshots=config.save_screenshots,
        max_iterations=config.max_iterations
    )

    # Run automation
    logger.info("Starting automation...")
    try:
        summary = system.run()

        # Print results
        print("\n" + "=" * 60)
        print("Automation Complete")
        print("=" * 60)
        print(f"Session ID: {summary['session_id']}")
        print(f"Total Steps: {summary['total_steps']}")
        print(f"Duration: {summary['duration_seconds']:.2f} seconds")
        print(f"Total Actions: {summary['total_actions']}")
        print(f"Total Errors: {summary['total_errors']}")
        print(f"\nLogs saved to: {summary['session_path']}")
        print("=" * 60)

        # Action breakdown
        if summary.get('action_types'):
            print("\nAction Breakdown:")
            for action_type, count in summary['action_types'].items():
                print(f"  {action_type}: {count}")

    except KeyboardInterrupt:
        logger.info("Automation interrupted by user")
    except Exception as e:
        logger.error(f"Automation failed: {e}", exc_info=True)


if __name__ == "__main__":
    main()
