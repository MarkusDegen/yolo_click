"""
LLM-Based Automation Example

This example demonstrates using an LLM (OpenAI GPT) to control the automation.
The LLM makes decisions based on the current UI state.
"""

import logging
import os
from pathlib import Path

from main_loop import AutomationSystem
from agents import LLMOrchestrator
from config import load_config

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__)


def create_openai_llm_function():
    """
    Create an LLM function using OpenAI API.

    Requires: pip install openai
    Set environment variable: OPENAI_API_KEY
    """
    try:
        from openai import OpenAI
    except ImportError:
        raise ImportError("OpenAI library not found. Install with: pip install openai")

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY environment variable not set")

    client = OpenAI(api_key=api_key)

    def llm_function(prompt: str) -> str:
        """Call OpenAI API with prompt"""
        try:
            response = client.chat.completions.create(
                model="gpt-4",  # or "gpt-3.5-turbo" for faster/cheaper
                messages=[
                    {"role": "system", "content": "You are a UI automation assistant."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.0  # Deterministic responses
            )
            return response.choices[0].message.content
        except Exception as e:
            logger.error(f"OpenAI API call failed: {e}")
            # Fallback to safe action
            return '{"action_type": "wait", "parameters": {"seconds": 1.0}, "reason": "API error"}'

    return llm_function


def create_anthropic_llm_function():
    """
    Create an LLM function using Anthropic Claude API.

    Requires: pip install anthropic
    Set environment variable: ANTHROPIC_API_KEY
    """
    try:
        from anthropic import Anthropic
    except ImportError:
        raise ImportError("Anthropic library not found. Install with: pip install anthropic")

    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise ValueError("ANTHROPIC_API_KEY environment variable not set")

    client = Anthropic(api_key=api_key)

    def llm_function(prompt: str) -> str:
        """Call Anthropic API with prompt"""
        try:
            response = client.messages.create(
                model="claude-3-sonnet-20240229",
                max_tokens=1024,
                messages=[
                    {"role": "user", "content": prompt}
                ]
            )
            return response.content[0].text
        except Exception as e:
            logger.error(f"Anthropic API call failed: {e}")
            return '{"action_type": "wait", "parameters": {"seconds": 1.0}, "reason": "API error"}'

    return llm_function


def main():
    """
    LLM-based automation example.
    """

    # Load configuration
    config_path = Path("config.yaml")
    if not config_path.exists():
        logger.error("Config file not found. Copy config.example.yaml to config.yaml")
        return

    config = load_config(str(config_path))

    # Create LLM function
    # Choose one of the following:

    # Option 1: OpenAI
    llm_function = create_openai_llm_function()

    # Option 2: Anthropic Claude
    # llm_function = create_anthropic_llm_function()

    # Custom system prompt for your application
    system_prompt = """You are controlling a legacy desktop application.

Your goal is to: [DESCRIBE YOUR AUTOMATION GOAL HERE]
Example: Log in to the application and navigate to the reports section.

You receive JSON observations with:
- Current application state
- Detected UI elements (buttons, fields, etc.)
- Visible text

You must respond with JSON actions:
{
    "action_type": "click|type_text|press_key|wait|...",
    "target": "element_class_or_id",
    "parameters": {"key": "value"},
    "reason": "explanation"
}

Important rules:
1. Only use elements that appear in the observation
2. Only click elements with confidence > 0.75
3. Provide clear reasoning for each action
4. Be patient - use wait actions when needed
5. Handle errors gracefully

Available action types:
- click: Click a UI element
- type_text: Type text (use parameters: {"text": "..."})
- press_key: Press keyboard key (use parameters: {"key": "enter|tab|esc|..."})
- hotkey: Key combination (use parameters: {"keys": ["ctrl", "c"]})
- wait: Wait (use parameters: {"seconds": 1.0})
- scroll: Scroll (use parameters: {"clicks": 3})
"""

    # Create LLM orchestrator
    orchestrator = LLMOrchestrator(
        llm_function=llm_function,
        system_prompt=system_prompt
    )

    # Initialize automation system
    logger.info("Initializing LLM-controlled automation system...")
    system = AutomationSystem(
        yolo_model_path=config.yolo_model_path,
        orchestrator=orchestrator,
        session_dir=config.log_dir,
        save_screenshots=True,  # Important for LLM debugging
        max_iterations=config.max_iterations
    )

    # Run automation
    logger.info("Starting LLM-controlled automation...")
    try:
        summary = system.run()

        # Print results
        print("\n" + "=" * 60)
        print("LLM-Controlled Automation Complete")
        print("=" * 60)
        print(f"Session ID: {summary['session_id']}")
        print(f"Total Steps: {summary['total_steps']}")
        print(f"Duration: {summary['duration_seconds']:.2f} seconds")
        print(f"Total Actions: {summary['total_actions']}")
        print(f"Total Errors: {summary['total_errors']}")
        print(f"\nLogs saved to: {summary['session_path']}")
        print("\nReview the session logs to see LLM reasoning for each action.")
        print("=" * 60)

    except KeyboardInterrupt:
        logger.info("Automation interrupted by user")
    except Exception as e:
        logger.error(f"Automation failed: {e}", exc_info=True)


if __name__ == "__main__":
    main()
