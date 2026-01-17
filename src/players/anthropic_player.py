"""
Anthropic Claude player implementation.
"""
import os
from anthropic import AsyncAnthropic

from .base import BaseLLMPlayer


class AnthropicPlayer(BaseLLMPlayer):
    """Player using Anthropic's Claude models."""

    def __init__(
        self,
        player_id: str = "claude-opus-4.5",
        name: str = "Claude Opus 4.5",
        model_id: str = "claude-opus-4-5-20251101",
        temperature: float = 0.4,
        max_retries: int = 3,
        timeout: float = 30.0,
        api_key: str = None,
    ):
        super().__init__(
            player_id=player_id,
            name=name,
            model_id=model_id,
            temperature=temperature,
            max_retries=max_retries,
            timeout=timeout,
        )
        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY")
        self.client = AsyncAnthropic(api_key=self.api_key)

    async def _call_llm(
        self,
        system_prompt: str,
        user_prompt: str
    ) -> tuple[str, int]:
        """Call Anthropic API."""
        response = await self.client.messages.create(
            model=self.model_id,
            max_tokens=500,
            system=system_prompt,
            messages=[
                {"role": "user", "content": user_prompt},
            ],
            temperature=self.temperature,
        )

        text = response.content[0].text if response.content else ""
        tokens = response.usage.input_tokens + response.usage.output_tokens

        return text, tokens
