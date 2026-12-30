"""get_genome_info reports whether a brain is loaded, from what FEAGI 0.1.3 serves."""

from __future__ import annotations

import asyncio
from typing import Any

from feagi_mcp.feagi_client import FeagiClient

BASE = "http://localhost:1"


def _client(replies: dict[str, tuple[int, Any]]) -> tuple[FeagiClient, list[str]]:
    urls: list[str] = []

    class Resp:
        def __init__(self, status: int, payload: Any) -> None:
            self.status_code = status
            self._payload = payload

        def json(self) -> Any:
            return self._payload

    class Http:
        async def get(self, url: str) -> Resp:
            urls.append(url)
            return Resp(*replies.get(url.removeprefix(BASE), (404, {})))

    client = FeagiClient(host="localhost", port=1, timeout=1)
    client._client = Http()  # type: ignore[assignment]
    return client, urls


def test_loaded() -> None:
    client, urls = _client(
        {
            "/v1/system/health_check": (
                200,
                {
                    "genome_availability": True,
                    "cortical_area_count": 12,
                    "simulation_timestep": 0.025,
                },
            ),
            "/v1/genome/name": (200, {"name": "My Genome"}),
        }
    )
    info = asyncio.run(client.get_genome_info())
    assert info["status"] == "loaded"
    assert info["loaded"] is True
    assert info["genome_title"] == info["genome_name"] == "My Genome"
    assert info["cortical_area_count"] == 12
    assert info["simulation_timestep"] == 0.025
    assert urls == [f"{BASE}/v1/system/health_check", f"{BASE}/v1/genome/name"]


def test_not_loaded() -> None:
    client, urls = _client({"/v1/system/health_check": (200, {"genome_availability": False})})
    info = asyncio.run(client.get_genome_info())
    assert info["status"] == "not_loaded"
    assert info["genome_name"] is None
    assert urls == [f"{BASE}/v1/system/health_check"]


def test_reply_without_availability_is_unknown() -> None:
    client, _ = _client({"/v1/system/health_check": (200, {})})
    info = asyncio.run(client.get_genome_info())
    assert info["status"] == "unknown"
    assert "loaded" not in info


def test_non_200_is_unknown() -> None:
    client, _ = _client({"/v1/system/health_check": (503, {})})
    info = asyncio.run(client.get_genome_info())
    assert info["status"] == "unknown"
    assert info["http_status"] == 503
