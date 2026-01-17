"""
OpenRouter player implementation.
Unified access to multiple models through OpenRouter's API.
Uses tool/function calling for structured responses.
"""
import json
import os
from openai import AsyncOpenAI

from .base import BaseLLMPlayer


# Tool definition for poker actions
# Reasoning comes FIRST because LLMs attend to reasoning before deciding on action
POKER_ACTION_TOOL = {
    "type": "function",
    "function": {
        "name": "poker_action",
        "description": "Analyze the situation and make a poker action.",
        "parameters": {
            "type": "object",
            "properties": {
                "reasoning": {
                    "type": "string",
                    "description": "Your analysis of the hand, position, opponents, and why you're choosing your action"
                },
                "action": {
                    "type": "string",
                    "enum": ["fold", "check", "call", "raise", "all-in"],
                    "description": "The poker action to take"
                },
                "amount": {
                    "type": ["integer", "null"],
                    "description": "The bet/raise amount. Use a number for 'raise', null for fold/check/call/all-in"
                }
            },
            "required": ["reasoning", "action", "amount"]
        }
    }
}


class OpenRouterPlayer(BaseLLMPlayer):
    """
    Player using OpenRouter's unified API.

    OpenRouter provides access to multiple models through a single endpoint.
    Model IDs follow the format: provider/model-name

    Uses tool calling for structured, reliable responses.
    """

    def __init__(
        self,
        player_id: str,
        name: str,
        model_id: str,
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
        self.api_key = api_key or os.getenv("OPENROUTER_API_KEY")
        self.client = AsyncOpenAI(
            api_key=self.api_key,
            base_url="https://openrouter.ai/api/v1",
            default_headers={
                "HTTP-Referer": "https://github.com/poker-experiment",
                "X-Title": "LLM Poker Tournament",
            }
        )

    async def _call_llm(
        self,
        system_prompt: str,
        user_prompt: str
    ) -> tuple[str, int]:
        """Call OpenRouter API with tool calling."""
        # Skip extended reasoning for slow models (Grok)
        use_reasoning = "grok" not in self.model_id.lower()

        extra = {}
        if use_reasoning:
            extra["include_reasoning"] = True

        response = await self.client.chat.completions.create(
            model=self.model_id,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            tools=[POKER_ACTION_TOOL],
            tool_choice={"type": "function", "function": {"name": "poker_action"}},
            temperature=self.temperature,
            max_tokens=500,
            extra_body=extra if extra else None,
        )

        tokens = response.usage.total_tokens if response.usage else 0
        message = response.choices[0].message

        if message.tool_calls and len(message.tool_calls) > 0:
            tool_call = message.tool_calls[0]
            args = json.loads(tool_call.function.arguments)

            action = args.get("action", "fold")
            amount = args.get("amount", 0)
            reasoning = args.get("reasoning", "No reasoning provided")

            # Build response string that matches expected format
            if amount and action == "raise":
                text = f"ACTION: {action}\nAMOUNT: {amount}\nREASONING: {reasoning}"
            else:
                text = f"ACTION: {action}\nREASONING: {reasoning}"
        else:
            # Fallback to text content if no tool call (shouldn't happen)
            text = message.content or "ACTION: fold\nREASONING: No response"

        return text, tokens


# Convenience factory functions for each model
# Model IDs from OpenRouter: https://openrouter.ai/models
#
# These are the SOTA models as of January 2026:
# - GPT-5.2: https://openrouter.ai/openai/gpt-5.2
# - Claude Opus 4.5: https://openrouter.ai/anthropic/claude-opus-4.5
# - Grok 4: https://openrouter.ai/x-ai/grok-4
# - Gemini 3 Pro: https://openrouter.ai/google/gemini-3-pro-preview
# - DeepSeek V3.2: https://openrouter.ai/deepseek/deepseek-v3.2
# - Kimi K2: https://openrouter.ai/moonshotai/kimi-k2

def create_gpt_player() -> OpenRouterPlayer:
    return OpenRouterPlayer(
        player_id="gpt-5.2-pro",
        name="GPT-5.2 Pro",
        model_id="openai/gpt-5.2",
    )


def create_claude_player() -> OpenRouterPlayer:
    return OpenRouterPlayer(
        player_id="claude-opus-4.5",
        name="Claude Opus 4.5",
        model_id="anthropic/claude-opus-4.5",
    )


def create_grok_player() -> OpenRouterPlayer:
    return OpenRouterPlayer(
        player_id="grok-4",
        name="Grok 4",
        model_id="x-ai/grok-4",
        timeout=90.0,  # Grok 4 is a large model, needs more time
    )


def create_gemini_player() -> OpenRouterPlayer:
    return OpenRouterPlayer(
        player_id="gemini-3-pro",
        name="Gemini 3 Pro",
        model_id="google/gemini-3-pro-preview",
    )


def create_deepseek_player() -> OpenRouterPlayer:
    return OpenRouterPlayer(
        player_id="deepseek-v3.2",
        name="DeepSeek V3.2",
        model_id="deepseek/deepseek-v3.2",
    )


def create_kimi_player() -> OpenRouterPlayer:
    return OpenRouterPlayer(
        player_id="kimi-k2",
        name="Kimi K2",
        model_id="moonshotai/kimi-k2",
    )
