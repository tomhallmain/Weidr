import pytest

from extensions.llm.client import reset_shared_state


@pytest.fixture(autouse=True)
def _fresh_llm_shared_state():
    """Failure counts, health cache and request gates are process-wide."""
    reset_shared_state()
    yield
    reset_shared_state()


@pytest.fixture(autouse=True)
def _no_refusal_retries(monkeypatch):
    """One request per question unless a test turns retries on."""
    from Weidr.utils.config import config

    monkeypatch.setattr(config, "llm_refusal_retries", 0, raising=False)
