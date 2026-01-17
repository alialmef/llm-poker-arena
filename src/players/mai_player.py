"""
MAI player implementation (placeholder for user's custom model).
Uses OpenAI-compatible API by default - update base_url and model_id as needed.
"""
import os
from openai import AsyncOpenAI

from .base import BaseLLMPlayer


class MAIPlayer(BaseLLMPlayer):
    """
    Player using MAI model.

    This is a placeholder implementation using OpenAI-compatible API.
    Update the base_url, model_id, and api_key as needed for your MAI setup.
    """

    def __init__(
        self,
        player_id: str = "mai",
        name: str = "MAI",
        model_id: str = "mai-model",  # Update with actual model ID
        temperature: float = 0.4,
        max_retries: int = 3,
        timeout: float = 30.0,
        api_key: str = None,
        base_url: str = None,  # Update with MAI API endpoint
    ):
        super().__init__(
            player_id=player_id,
            name=name,
            model_id=model_id,
            temperature=temperature,
            max_retries=max_retries,
            timeout=timeout,
        )
        self.api_key = api_key or os.getenv("MAI_API_KEY")
        self.base_url = base_url or os.getenv("MAI_BASE_URL")

        if self.base_url:
            self.client = AsyncOpenAI(
                api_key=self.api_key,
                base_url=self.base_url,
            )
        else:
            self.client = None

    async def _call_llm(
        self,
        system_prompt: str,
        user_prompt: str
    ) -> tuple[str, int]:
        """Call MAI API."""
        if self.client is None:
            raise ValueError(
                "MAI player not configured. Set MAI_API_KEY and MAI_BASE_URL "
                "environment variables or pass them to the constructor."
            )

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
