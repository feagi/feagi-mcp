"""A read FEAGI refuses is reported as unread, never as "nothing there"."""

from __future__ import annotations

import asyncio
from typing import Any

from feagi_mcp.aligned_trace import record_aligned_trace_window
from feagi_mcp.motor_channel_explain import lint_channel
from feagi_mcp.weight_watch import freeze_mapping, watch_weights

UNREAD = {"mapping_exists": True, "synapse_fetch_error": {"error": "HTTP 501"}}


class Client:
    async def get_mapping_plasticity_diagnostics(self, *_a: Any, **_k: Any) -> dict[str, Any]:
        return UNREAD

    async def set_mapping_plasticity_frozen(self, *_a: Any) -> dict[str, Any]:
        return {}

    async def get_mapping_plasticity_frozen(self, *_a: Any) -> dict[str, Any]:
        return {"frozen": True}


def test_freeze_does_not_claim_unread_weights_were_preserved() -> None:
    result = asyncio.run(freeze_mapping(Client(), "a", "b", True))
    assert result["frozen"] is True
    assert result["weights_preserved"] is None
    assert result["weights_before"]["error"] == "weights_unread"


def test_watch_lists_unread_samples_as_errors() -> None:
    async def diagnose() -> dict[str, Any]:
        return UNREAD

    result = asyncio.run(watch_weights(diagnose, 0, 1, cap=None, max_samples=1))
    assert result["samples"] == []
    assert result["errors"][0]["error"] == {"error": "HTTP 501"}


def test_lint_says_unread_instead_of_no_writer() -> None:
    explained = {"area": "A", "channel": 0, "writers": None, "writers_unread": "refused"}
    assert [w["code"] for w in lint_channel(explained)] == ["writers_unread"]


def test_trace_without_firing_data_is_an_error() -> None:
    async def refused() -> dict[str, Any]:
        return {"error": "HTTP 404"}

    async def physics() -> dict[str, Any]:
        return {}

    result = asyncio.run(record_aligned_trace_window(refused, physics, 0.05, ["a"]))
    assert result["error"] == "fire_queue_unavailable"
