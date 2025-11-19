"""
Agentic Orchestrator Interface

Provides interface for LLM-based agents to control the automation system.
Compatible with LangGraph, AutoGen, CrewAI, and custom agent frameworks.
"""

import logging
from typing import Dict, Any, List, Optional, Callable
from dataclasses import dataclass
from enum import Enum
from abc import ABC, abstractmethod

from agents.ui_element_map import UIElementMap
from agents.state_interpreter import StateContext, ApplicationState


logger = logging.getLogger(__name__)


class ActionType(Enum):
    """Available action types for the agent"""
    CLICK = "click"
    DOUBLE_CLICK = "double_click"
    RIGHT_CLICK = "right_click"
    TYPE_TEXT = "type_text"
    PRESS_KEY = "press_key"
    HOTKEY = "hotkey"
    SCROLL = "scroll"
    WAIT = "wait"
    VERIFY = "verify"
    EXTRACT = "extract"
    MOVE_MOUSE = "move_mouse"


@dataclass
class AgentAction:
    """Represents an action planned by the agent"""
    action_type: ActionType
    target: Optional[str] = None  # Element ID or class name
    parameters: Dict[str, Any] = None  # Action parameters
    reason: Optional[str] = None  # Why this action was chosen

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            "action_type": self.action_type.value,
            "target": self.target,
            "parameters": self.parameters or {},
            "reason": self.reason
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'AgentAction':
        """Create from dictionary"""
        return cls(
            action_type=ActionType(data["action_type"]),
            target=data.get("target"),
            parameters=data.get("parameters", {}),
            reason=data.get("reason")
        )


@dataclass
class AgentObservation:
    """Observation provided to the agent"""
    state_context: StateContext
    ui_map: UIElementMap
    available_elements: List[Dict[str, Any]]
    text_content: List[str]
    error_context: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for LLM consumption"""
        return {
            "state": {
                "current_state": self.state_context.state.value,
                "confidence": self.state_context.confidence,
                "description": self.state_context.description,
                "available_actions": self.state_context.available_actions,
            },
            "elements": self.available_elements,
            "text_content": self.text_content,
            "error": self.error_context,
            "summary": self._generate_summary()
        }

    def _generate_summary(self) -> str:
        """Generate human-readable summary for LLM"""
        summary_parts = [
            f"Current State: {self.state_context.state.value}",
            f"Description: {self.state_context.description}",
            f"Detected Elements: {len(self.available_elements)}",
        ]

        if self.text_content:
            summary_parts.append(
                f"Visible Text: {', '.join(self.text_content[:5])}"
            )

        if self.error_context:
            summary_parts.append(
                f"Error: {self.error_context.get('message', 'Unknown error')}"
            )

        return "\n".join(summary_parts)


class BaseOrchestrator(ABC):
    """
    Base class for agent orchestrators.
    Implement this class to integrate with different agent frameworks.
    """

    @abstractmethod
    def decide_action(self, observation: AgentObservation) -> AgentAction:
        """
        Decide what action to take based on observation.

        Args:
            observation: Current observation of the system

        Returns:
            AgentAction to execute
        """
        pass

    @abstractmethod
    def update_workflow(self, result: Dict[str, Any]):
        """
        Update internal workflow state based on action result.

        Args:
            result: Result of the last action
        """
        pass


class RuleBasedOrchestrator(BaseOrchestrator):
    """
    Simple rule-based orchestrator.
    Good for testing and simple workflows.
    """

    def __init__(self, rules: Optional[Dict[str, Any]] = None):
        """
        Initialize rule-based orchestrator.

        Args:
            rules: Custom rules dictionary
        """
        self.rules = rules or self._default_rules()
        self.workflow_state = {}

    def _default_rules(self) -> Dict[str, Any]:
        """Default rule set"""
        return {
            # Error handling rules
            ApplicationState.ERROR_DIALOG.value: {
                "action": ActionType.CLICK,
                "target": "OK_BUTTON",
                "fallback": {"action": ActionType.PRESS_KEY, "parameters": {"key": "enter"}}
            },

            # Login rules
            ApplicationState.LOGIN_SCREEN.value: {
                "sequence": [
                    {"action": ActionType.CLICK, "target": "USERNAME_FIELD"},
                    {"action": ActionType.TYPE_TEXT, "parameters": {"text": "${username}"}},
                    {"action": ActionType.CLICK, "target": "PASSWORD_FIELD"},
                    {"action": ActionType.TYPE_TEXT, "parameters": {"text": "${password}"}},
                    {"action": ActionType.CLICK, "target": "LOGIN_BUTTON"}
                ]
            },

            # Dialog handling
            ApplicationState.CONFIRMATION_REQUIRED.value: {
                "action": ActionType.CLICK,
                "target": "OK_BUTTON"
            },
        }

    def decide_action(self, observation: AgentObservation) -> AgentAction:
        """Decide action based on rules"""
        state = observation.state_context.state.value

        # Check if we have a rule for this state
        if state in self.rules:
            rule = self.rules[state]

            # Handle sequence of actions
            if "sequence" in rule:
                # Get next action in sequence
                step = self.workflow_state.get("sequence_step", 0)
                if step < len(rule["sequence"]):
                    action_def = rule["sequence"][step]
                    self.workflow_state["sequence_step"] = step + 1
                    return AgentAction(
                        action_type=ActionType(action_def["action"]),
                        target=action_def.get("target"),
                        parameters=action_def.get("parameters"),
                        reason=f"Rule-based: sequence step {step + 1}"
                    )

            # Handle single action
            elif "action" in rule:
                return AgentAction(
                    action_type=ActionType(rule["action"]),
                    target=rule.get("target"),
                    parameters=rule.get("parameters"),
                    reason=f"Rule-based: {state}"
                )

        # Default: wait
        return AgentAction(
            action_type=ActionType.WAIT,
            parameters={"seconds": 1.0},
            reason="No rule matched, waiting"
        )

    def update_workflow(self, result: Dict[str, Any]):
        """Update workflow state"""
        if not result.get("success"):
            # Reset sequence on failure
            self.workflow_state["sequence_step"] = 0


class LLMOrchestrator(BaseOrchestrator):
    """
    LLM-based orchestrator template.
    Provides structure for integrating with LangChain, AutoGen, etc.
    """

    def __init__(
        self,
        llm_function: Optional[Callable[[str], str]] = None,
        system_prompt: Optional[str] = None
    ):
        """
        Initialize LLM orchestrator.

        Args:
            llm_function: Function that takes prompt and returns LLM response
            system_prompt: System prompt for the LLM
        """
        self.llm_function = llm_function
        self.system_prompt = system_prompt or self._default_system_prompt()
        self.conversation_history: List[Dict[str, str]] = []

    def _default_system_prompt(self) -> str:
        """Default system prompt for LLM"""
        return """You are a UI Automation Agent controlling a legacy desktop application.

You receive JSON describing:
- Current application state
- Detected UI elements (buttons, fields, etc.)
- Visible text content
- Any errors

You must output a JSON action plan with this structure:
{
    "action_type": "click|type_text|press_key|wait|...",
    "target": "element_id or class_name",
    "parameters": {"key": "value"},
    "reason": "why you chose this action"
}

Rules:
1. Never hallucinate elements - only use elements from the observation
2. Only interact with elements that have confidence > 0.80
3. Always verify post-conditions after actions
4. Use retries before escalating errors
5. Provide clear reasoning for each action

Available action types:
- click: Click an element
- type_text: Type text into a field
- press_key: Press a keyboard key
- hotkey: Press key combination
- wait: Wait for a duration
- verify: Verify element state
- extract: Extract information
"""

    def decide_action(self, observation: AgentObservation) -> AgentAction:
        """Use LLM to decide action"""
        if not self.llm_function:
            logger.warning("No LLM function provided, using default wait action")
            return AgentAction(
                action_type=ActionType.WAIT,
                parameters={"seconds": 1.0},
                reason="No LLM function configured"
            )

        # Prepare observation for LLM
        obs_dict = observation.to_dict()
        prompt = self._build_prompt(obs_dict)

        # Get LLM response
        try:
            response = self.llm_function(prompt)
            action = self._parse_llm_response(response)
            return action

        except Exception as e:
            logger.error(f"LLM decision failed: {e}")
            return AgentAction(
                action_type=ActionType.WAIT,
                parameters={"seconds": 1.0},
                reason=f"LLM error: {str(e)}"
            )

    def _build_prompt(self, observation: Dict[str, Any]) -> str:
        """Build prompt for LLM"""
        import json

        prompt_parts = [
            self.system_prompt,
            "",
            "Current Observation:",
            json.dumps(observation, indent=2),
            "",
            "Decide the next action to take. Respond with JSON only."
        ]

        return "\n".join(prompt_parts)

    def _parse_llm_response(self, response: str) -> AgentAction:
        """Parse LLM response into AgentAction"""
        import json

        # Try to extract JSON from response
        # Handle cases where LLM returns text + JSON
        try:
            # Try direct parsing first
            data = json.loads(response)
        except json.JSONDecodeError:
            # Try to find JSON in response
            import re
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if json_match:
                data = json.loads(json_match.group())
            else:
                raise ValueError(f"Could not parse LLM response: {response}")

        return AgentAction.from_dict(data)

    def update_workflow(self, result: Dict[str, Any]):
        """Update conversation history"""
        self.conversation_history.append({
            "type": "result",
            "data": result
        })

        # Keep only recent history
        if len(self.conversation_history) > 20:
            self.conversation_history = self.conversation_history[-20:]


class OrchestratorFactory:
    """Factory for creating orchestrators"""

    @staticmethod
    def create(
        orchestrator_type: str,
        **kwargs
    ) -> BaseOrchestrator:
        """
        Create an orchestrator instance.

        Args:
            orchestrator_type: Type of orchestrator ("rule_based", "llm", etc.)
            **kwargs: Additional arguments for orchestrator

        Returns:
            BaseOrchestrator instance
        """
        if orchestrator_type == "rule_based":
            return RuleBasedOrchestrator(rules=kwargs.get("rules"))

        elif orchestrator_type == "llm":
            return LLMOrchestrator(
                llm_function=kwargs.get("llm_function"),
                system_prompt=kwargs.get("system_prompt")
            )

        else:
            raise ValueError(f"Unknown orchestrator type: {orchestrator_type}")


# Example integration helpers for popular frameworks

def create_langchain_orchestrator(llm) -> LLMOrchestrator:
    """
    Create orchestrator for LangChain integration.

    Args:
        llm: LangChain LLM instance

    Returns:
        LLMOrchestrator configured for LangChain
    """
    def llm_function(prompt: str) -> str:
        return llm.predict(prompt)

    return LLMOrchestrator(llm_function=llm_function)


def create_autogen_orchestrator(assistant) -> LLMOrchestrator:
    """
    Create orchestrator for AutoGen integration.

    Args:
        assistant: AutoGen assistant instance

    Returns:
        LLMOrchestrator configured for AutoGen
    """
    def llm_function(prompt: str) -> str:
        # This is a simplified example
        # Actual implementation would depend on AutoGen's API
        response = assistant.generate_reply(messages=[{"content": prompt}])
        return response

    return LLMOrchestrator(llm_function=llm_function)
