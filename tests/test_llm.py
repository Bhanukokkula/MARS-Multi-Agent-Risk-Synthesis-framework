import pytest

from mars.llm.base import Tier
from mars.llm.claude import ClaudeProvider
from mars.llm.factory import get_provider
from mars.llm.gemini import TIER_MODELS, GeminiProvider
from mars.llm.retry import with_retry


class FakeAPIError(Exception):
    def __init__(self, code: int) -> None:
        self.code = code
        super().__init__(str(code))


# --- retry.with_retry -------------------------------------------------------


@pytest.mark.asyncio
async def test_with_retry_returns_on_first_success():
    async def call():
        return "ok"

    assert await with_retry(call) == "ok"


@pytest.mark.asyncio
async def test_with_retry_retries_on_retryable_status_then_succeeds():
    attempts = {"n": 0}

    async def call():
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise FakeAPIError(429)
        return "ok"

    result = await with_retry(call, base_delay=0, max_retries=5)

    assert result == "ok"
    assert attempts["n"] == 3


@pytest.mark.asyncio
async def test_with_retry_raises_immediately_on_non_retryable_status():
    attempts = {"n": 0}

    async def call():
        attempts["n"] += 1
        raise FakeAPIError(400)

    with pytest.raises(FakeAPIError):
        await with_retry(call, base_delay=0, max_retries=5)

    assert attempts["n"] == 1


@pytest.mark.asyncio
async def test_with_retry_raises_after_exhausting_retries():
    attempts = {"n": 0}

    async def call():
        attempts["n"] += 1
        raise FakeAPIError(503)

    with pytest.raises(FakeAPIError):
        await with_retry(call, base_delay=0, max_retries=2)

    assert attempts["n"] == 3  # initial attempt + 2 retries


# --- gemini.GeminiProvider ---------------------------------------------------


def test_gemini_tier_model_mapping():
    assert TIER_MODELS[Tier.LIGHT] == "gemini-2.5-flash-lite"
    assert TIER_MODELS[Tier.HEAVY] == "gemini-2.5-flash"


def test_gemini_provider_requires_api_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    with pytest.raises(ValueError):
        GeminiProvider()


def test_gemini_provider_constructs_with_api_key(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")

    provider = GeminiProvider()

    assert isinstance(provider, GeminiProvider)


# --- factory.get_provider -----------------------------------------------------


def test_factory_defaults_to_gemini(monkeypatch):
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")

    provider = get_provider()

    assert isinstance(provider, GeminiProvider)


def test_factory_selects_claude_stub(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "claude")

    with pytest.raises(NotImplementedError):
        get_provider()


def test_factory_rejects_unknown_provider(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "bogus")

    with pytest.raises(ValueError):
        get_provider()


def test_claude_provider_is_a_stub():
    with pytest.raises(NotImplementedError):
        ClaudeProvider()
