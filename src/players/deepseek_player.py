"""
DeepSeek player implementation.
Uses OpenAI-compatible API.
"""
import os
from openai import AsyncOpenAI

from .base import BaseLLMPlayer


class DeepSeekPlayer(BaseLLMPlayer):
    """Player using DeepSeek models."""

    def __init__(
        self,
        player_id: str = "deepseek-v3.2",
        name: str = "DeepSeek V3.2",
        model_id: str = "deepseek-chat",
        temperature: float = 0.4,
        max_retries: int = 3,
        timeout: float = 30.0,
        api_key: str = None,
        base_url: str = "https://api.deepseek.com",
    ):
        super().__init__(
            player_id=player_id,
            name=name,
            model_id=model_id,
            temperature=temperature,
            max_retries=max_retries,
            timeout=timeout,
        )
        self.api_key = api_key or os.getenv("DEEPSEEK_API_KEY")
        self.client = AsyncOpenAI(
            api_key=self.api_key,
            base_url=base_url,
        )

    async def _call_llm(
        self,
        system_prompt: str,
        user_prompt: str
    ) -> tuple[str, int]:
        """Call DeepSeek API (OpenAI-compatible)."""
        response = await self.client.chat.completions.create(
            model=self.model_id,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=self.temperature,
            max_tokens=500,
        )

        text = response.choices[0].message.content or ""
        tokens = response.usage.total_tokens if response.usage else 0

        return text, tokens
