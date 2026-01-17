"""
Base class for LLM poker players.
"""
import asyncio
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional

from ..engine.state import GameState, PlayerState, Action, ActionType
from ..prompts.templates import (
    PokerPromptBuilder,
    parse_action_response,
    validate_action,
)


@dataclass
class PlayerAction:
    """Result of getting an action from a player."""
    action: Action
    raw_response: str
    latency_ms: float
    tokens_used: int = 0
    retries: int = 0
    error: Optional[str] = None


@dataclass
class LLMStats:
    """Statistics for an LLM player."""
    total_decisions: int = 0
    total_tokens: int = 0
    total_latency_ms: float = 0
    retries: int = 0
    errors: int = 0
    folds: int = 0
    checks: int = 0
    calls: int = 0
    raises: int = 0
    all_ins: int = 0

    def record_action(self, action: PlayerAction):
        """Record an action's stats."""
        self.total_decisions += 1
        self.total_tokens += action.tokens_used
        self.total_latency_ms += action.latency_ms
        self.retries += action.retries
        if action.error:
            self.errors += 1

        # Count action types
        if action.action.action_type == ActionType.FOLD:
            self.folds += 1
        elif action.action.action_type == ActionType.CHECK:
            self.checks += 1
        elif action.action.action_type == ActionType.CALL:
            self.calls += 1
        elif action.action.action_type in (ActionType.BET, ActionType.RAISE):
            self.raises += 1
        elif action.action.action_type == ActionType.ALL_IN:
            self.all_ins += 1

    @property
    def avg_latency_ms(self) -> float:
        if self.total_decisions == 0:
            return 0
        return self.total_latency_ms / self.total_decisions

    @property
    def avg_tokens(self) -> float:
        if self.total_decisions == 0:
            return 0
        return self.total_tokens / self.total_decisions


class BaseLLMPlayer(ABC):
    """
    Abstract base class for LLM poker players.

    Subclasses must implement:
    - _call_llm(system_prompt, user_prompt) -> (response, tokens_used)
    """

    def __init__(
        self,
        player_id: str,
        name: str,
        model_id: str,
        temperature: float = 0.4,
        max_retries: int = 3,
        timeout: float = 30.0,
    ):
        self.player_id = player_id
        self.name = name
        self.model_id = model_id
        self.temperature = temperature
        self.max_retries = max_retries
        self.timeout = timeout

        self.prompt_builder = PokerPromptBuilder()
        self.stats = LLMStats()

    @abstractmethod
    async def _call_llm(
        self,
        system_prompt: str,
        user_prompt: str
    ) -> tuple[str, int]:
        """
        Call the LLM API.

        Args:
            system_prompt: The system prompt.
            user_prompt: The user prompt (game state).

        Returns:
            (response_text, tokens_used)
        """
        pass

    async def get_action(
        self,
        game_state: GameState,
        player_state: PlayerState
    ) -> PlayerAction:
        """
        Get an action from the LLM.

        Args:
            game_state: Current game state.
            player_state: The player's state (with hole cards).

        Returns:
            PlayerAction with the decision.
        """
        system_prompt = self.prompt_builder.get_system_prompt()
        user_prompt = self.prompt_builder.build_decision_prompt(game_state, player_state)

        start_time = time.time()
        retries = 0
        raw_response = ""
        tokens_used = 0
        error = None

        while retries <= self.max_retries:
            try:
                # Call LLM with timeout
                raw_response, tokens_used = await asyncio.wait_for(
                    self._call_llm(system_prompt, user_prompt),
                    timeout=self.timeout
                )

                # Parse response
                action_type, amount, reasoning = parse_action_response(raw_response)

                # Validate action
                action_type, amount = validate_action(
                    action_type, amount, game_state, player_state
                )

                # Create action
                action = Action(
                    player_id=self.player_id,
                    player_name=self.name,
                    action_type=action_type,
                    amount=amount,
                    reasoning=reasoning,
                )

                latency_ms = (time.time() - start_time) * 1000

                player_action = PlayerAction(
                    action=action,
                    raw_response=raw_response,
                    latency_ms=latency_ms,
                    tokens_used=tokens_used,
                    retries=retries,
                )

                self.stats.record_action(player_action)
                return player_action

            except asyncio.TimeoutError:
                error = f"Timeout after {self.timeout}s"
                retries += 1

            except ValueError as e:
                error = str(e)
                retries += 1

                # Log the failed response for debugging
                print(f"    [DEBUG {self.name}] Parse failed. Raw response: {raw_response[:200]}...")

                # If we have retries left, add clarification to prompt
                if retries <= self.max_retries:
                    user_prompt += f"\n\n[Your previous response was invalid: {error}. Please respond in the EXACT format specified.]"

            except Exception as e:
                error = f"API error: {str(e)}"
                retries += 1

        # All retries exhausted - default to fold
        latency_ms = (time.time() - start_time) * 1000

        action = Action(
            player_id=self.player_id,
            player_name=self.name,
            action_type=ActionType.FOLD,
            amount=0,
            reasoning=f"(Defaulted to fold due to error: {error})",
        )

        player_action = PlayerAction(
            action=action,
            raw_response=raw_response,
            latency_ms=latency_ms,
            tokens_used=tokens_used,
            retries=retries,
            error=error,
        )

        self.stats.record_action(player_action)
        return player_action

    def get_player_state(self, stack: int = 10000, seat: int = 0) -> PlayerState:
        """Create a PlayerState for this player."""
        return PlayerState(
            player_id=self.player_id,
            name=self.name,
            stack=stack,
            seat=seat,
        )

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name}, model={self.model_id})"
