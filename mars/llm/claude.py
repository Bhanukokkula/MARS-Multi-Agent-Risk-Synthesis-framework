"""Claude provider - stub.

Filled in at the M9 swap milestone using tool-use forced via
`schema.model_json_schema()`. Until then, selecting LLM_PROVIDER=claude fails
loudly and immediately rather than silently falling back to Gemini.
"""

from __future__ import annotations

from mars.llm.base import SchemaT, Tier


class ClaudeProvider:
    def __init__(self, api_key: str | None = None) -> None:
        raise NotImplementedError(
            "ClaudeProvider is a stub - implemented at the M9 swap milestone"
        )

    async def structured_call(
        self,
        system: str,
        user: str,
        schema: type[SchemaT],
        tier: Tier,
    ) -> SchemaT:
        raise NotImplementedError(
            "ClaudeProvider is a stub - implemented at the M9 swap milestone"
        )
