import pytest

from app.core.config import settings
from app.orchestration.graph import configure_graph_checkpointer


@pytest.fixture(autouse=True)
def _default_uncheckpointed_graph_for_tests(monkeypatch: pytest.MonkeyPatch):
    """
    Default GRAPH_CHECKPOINT_ENABLED to False in unit tests that run outside FastAPI's
    lifespan. Tests that verify checkpointing pass `graph=...` explicitly or override
    this setting via monkeypatch.
    """
    monkeypatch.setattr(settings, "GRAPH_CHECKPOINT_ENABLED", False)
    configure_graph_checkpointer(None)
    yield
    configure_graph_checkpointer(None)