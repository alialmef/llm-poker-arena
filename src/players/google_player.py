"""
Google Gemini player implementation.
"""
import os
from google import genai
from google.genai import types

from .base import BaseLLMPlayer


class GooglePlayer(BaseLLMPlayer):
    """Player using Google's Gemini models."""

    def __init__(
        self,
        player_id: str = "gemini-3-pro",
        name: str = "Gemini 3 Pro",
        model_id: str = "gemini-3-pro",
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
        self.api_key = api_key or os.getenv("GOOGLE_API_KEY")
        self.client = genai.Client(api_key=self.api_key)

    async def _call_llm(
        self,
        system_prompt: str,
        user_prompt: str
    ) -> tuple[str, int]:
        """Call Google Gemini API."""
        response = await self.client.aio.models.generate_content(
            model=self.model_id,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=self.temperature,
                max_output_tokens=500,
            ),
        )

        text = response.text or ""
        # Gemini doesn't always return token counts in the same way
        tokens = 0
        if hasattr(response, 'usage_metadata') and response.usage_metadata:
            tokens = (
                getattr(response.usage_metadata, 'prompt_token_count', 0) +
                getattr(response.usage_metadata, 'candidates_token_count', 0)
            )

        return text, tokens
