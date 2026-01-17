"""
Tournament and model configuration.
"""
import os
from dataclasses import dataclass, field
from typing import Optional
from dotenv import load_dotenv

load_dotenv()


@dataclass
class ModelConfig:
    """Configuration for a single LLM."""
    name: str
    provider: str
    model_id: str
    api_key_env: str
    temperature: float = 0.4
    max_tokens: int = 500
    timeout: float = 30.0
    base_url: Optional[str] = None

    @property
    def api_key(self) -> Optional[str]:
        return os.getenv(self.api_key_env)


@dataclass
class BlindLevel:
    """A single blind level in the tournament."""
    level: int
    small_blind: int
    big_blind: int
    hands: tuple[int, int]  # (start_hand, end_hand), -1 for unlimited


@dataclass
class TournamentConfig:
    """Tournament configuration."""
    starting_chips: int = 10000
    hands_per_level: int = 20
    max_retries: int = 3
    decision_timeout: float = 30.0

    blind_schedule: list[BlindLevel] = field(default_factory=lambda: [
        BlindLevel(1, 50, 100, (1, 20)),
        BlindLevel(2, 75, 150, (21, 40)),
        BlindLevel(3, 100, 200, (41, 60)),
        BlindLevel(4, 150, 300, (61, 80)),
        BlindLevel(5, 200, 400, (81, 100)),
        BlindLevel(6, 300, 600, (101, 120)),
        BlindLevel(7, 400, 800, (121, 140)),
        BlindLevel(8, 500, 1000, (141, 160)),
        BlindLevel(9, 750, 1500, (161, -1)),  # -1 = until end
    ])

    def get_blinds_for_hand(self, hand_number: int) -> tuple[int, int]:
        """Get (small_blind, big_blind) for a given hand number."""
        for level in self.blind_schedule:
            start, end = level.hands
            if start <= hand_number and (end == -1 or hand_number <= end):
                return level.small_blind, level.big_blind
        # Default to last level
        last = self.blind_schedule[-1]
        return last.small_blind, last.big_blind


# Model configurations
MODELS: dict[str, ModelConfig] = {
    "gpt-5.2-pro": ModelConfig(
        name="GPT-5.2 Pro",
        provider="openai",
        model_id="gpt-5.2-pro",
        api_key_env="OPENAI_API_KEY",
    ),
    "claude-opus-4.5": ModelConfig(
        name="Claude Opus 4.5",
        provider="anthropic",
        model_id="claude-opus-4-5-20251101",
        api_key_env="ANTHROPIC_API_KEY",
    ),
    "grok-4": ModelConfig(
        name="Grok 4",
        provider="xai",
        model_id="grok-4",
        api_key_env="XAI_API_KEY",
        base_url="https://api.x.ai/v1",
    ),
    "gemini-3-pro": ModelConfig(
        name="Gemini 3 Pro",
        provider="google",
        model_id="gemini-3-pro",
        api_key_env="GOOGLE_API_KEY",
    ),
    "deepseek-v3.2": ModelConfig(
        name="DeepSeek V3.2",
        provider="deepseek",
        model_id="deepseek-chat",
        api_key_env="DEEPSEEK_API_KEY",
        base_url="https://api.deepseek.com",
    ),
}

# Default tournament settings
DEFAULT_TOURNAMENT = TournamentConfig()

# Active models for tournament (can be modified)
ACTIVE_MODELS = [
    "gpt-5.2-pro",
    "claude-opus-4.5",
    "grok-4",
    "gemini-3-pro",
    "deepseek-v3.2",
]
