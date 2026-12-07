"""Shared pytest fixtures for isolated, zero-API-key Shelfie tests."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from shelfie.tools.pantry_tools import reset_pantry_to_seed


@dataclass
class FakeActions:
    """Minimal stand-in for ADK EventActions."""

    escalate: bool = False
    skip_summarization: bool = False


@dataclass
class FakeContext:
    """Minimal stand-in for ADK ToolContext / CallbackContext in deterministic unit tests."""

    agent_name: str = "shelfie_coordinator"
    user_id: str = "test_user"
    invocation_id: str = "inv_test_001"
    state: dict[str, Any] = field(default_factory=dict)
    actions: FakeActions = field(default_factory=FakeActions)
    tool_confirmation: Any = None
    requested_confirmations: list[dict[str, Any]] = field(default_factory=list)
    memory_saved: bool = False
    raise_no_memory_service: bool = False

    def request_confirmation(
        self,
        *,
        hint: str | None = None,
        payload: Any | None = None,
    ) -> None:
        self.requested_confirmations.append({"hint": hint, "payload": payload})

    async def add_session_to_memory(self) -> None:
        if self.raise_no_memory_service:
            raise ValueError("Cannot add session to memory: memory service is not available.")
        self.memory_saved = True


@dataclass
class FakeTool:
    """Minimal stand-in for ADK BaseTool."""

    name: str


@pytest.fixture(autouse=True)
def isolated_shelfie_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Isolate every test to a fresh temporary SQLite database and trace file."""
    db_path = tmp_path / "test_shelfie.db"
    trace_path = tmp_path / "test_traces.jsonl"

    monkeypatch.setenv("SHELFIE_DB_PATH", str(db_path))
    monkeypatch.setenv("SHELFIE_TRACE_FILE", str(trace_path))
    monkeypatch.setenv("SHELFIE_TRACE_EXPORTER", "none")
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_ENDPOINT", raising=False)
    monkeypatch.setenv("SHELFIE_USE_MCP", "false")
    monkeypatch.setenv("SHELFIE_MEMORY_BACKEND", "in_memory")

    reset_pantry_to_seed(db_path=db_path)
    return db_path


@pytest.fixture
def fake_context() -> FakeContext:
    """Provide a fresh fake ADK context for callback and tool tests."""
    return FakeContext()
