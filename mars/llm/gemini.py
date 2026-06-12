"""Gemini provider via the unified `google-genai` SDK (not `google-generativeai`)."""

from __future__ import annotations

from google import genai

from mars.config.settings import get_env
from mars.llm.base import SchemaT, Tier
from mars.llm.retry import with_retry

TIER_MODELS: dict[Tier, str] = {
    Tier.LIGHT: "gemini-2.5-flash-lite",
    Tier.HEAVY: "gemini-2.5-flash",
}


class GeminiProvider:
    def __init__(self, api_key: str | None = None) -> None:
        api_key = api_key or get_env("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY is not set")
        self._client = genai.Client(api_key=api_key)

    async def structured_call(
        self,
        system: str,
        user: str,
        schema: type[SchemaT],
        tier: Tier,
    ) -> SchemaT:
        model = TIER_MODELS[tier]

        async def _call():
            return await self._client.aio.models.generate_content(
                model=model,
                contents=user,
                config={
                    "system_instruction": system,
                    "response_mime_type": "application/json",
                    "response_schema": schema,
                },
            )

        response = await with_retry(_call)

        parsed = response.parsed
        if isinstance(parsed, schema):
            return parsed
        if parsed is None:
            raise ValueError("Gemini response did not include parsed structured output")
        return schema.model_validate(parsed)
