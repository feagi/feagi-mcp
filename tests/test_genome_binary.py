"""Genome tools with FEAGI's own binary genome format (FEAGI 0.1.3)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx
import pytest

from feagi_mcp import server
from feagi_mcp.feagi_client import FeagiClient
from feagi_mcp.snapshots import SnapshotManager

BINARY = b"FEAGIGEN\x0c\x00\x01\x00\xff\x00"


def _client(requests: list[httpx.Request]) -> FeagiClient:
    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.method == "GET":
            return httpx.Response(200, content=BINARY)
        return httpx.Response(200, json={"success": True, "cortical_area_count": 2})

    client = FeagiClient()
    client._client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
    return client


@pytest.fixture
def feagi(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[httpx.Request]:
    requests: list[httpx.Request] = []
    monkeypatch.setattr(server, "feagi", _client(requests))
    monkeypatch.setattr(server, "snapshot_manager", SnapshotManager(tmp_path / "snapshots"))
    monkeypatch.setattr(server, "studio_present", lambda *_: False)
    return requests


@pytest.mark.usefixtures("feagi")
async def test_download_writes_the_file_unchanged(tmp_path: Path) -> None:
    result = await server.download_genome()
    assert result["bytes"] == len(BINARY)
    assert Path(result["file_path"]).read_bytes() == BINARY
    assert Path(result["file_path"]).parent == tmp_path / "genomes"

    named = await server.download_genome(str(tmp_path / "copy.genome"))
    assert Path(named["file_path"]).read_bytes() == BINARY

    again = await server.download_genome(str(tmp_path / "copy.genome"))
    assert again["error"] == "file_exists"


async def test_download_refuses_another_extension(
    feagi: list[httpx.Request], tmp_path: Path
) -> None:
    result = await server.download_genome(str(tmp_path / "brain.json"))
    assert "error" in result and not feagi


@pytest.mark.usefixtures("feagi")
async def test_tools_that_read_the_genome_get_a_clear_error() -> None:
    result: dict[str, Any] = await server.feagi.download_genome()
    assert "FEAGI's own format" in result["error"]


async def test_snapshot_and_restore_send_the_same_bytes(feagi: list[httpx.Request]) -> None:
    saved = await server.snapshot_genome("binary")
    assert Path(saved["path"]).read_bytes() == BINARY

    restored = await server.restore_genome_snapshot("binary")
    assert restored["upload"]["success"] is True
    assert feagi[-1].url.path == "/v1/genome/upload/file"
    assert feagi[-1].content == BINARY


async def test_load_from_file_sends_the_same_bytes(
    feagi: list[httpx.Request], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def health() -> dict[str, Any]:
        return {"genome_num": 1}

    monkeypatch.setattr(server.feagi, "health_check", health)
    path = tmp_path / "brain.genome"
    path.write_bytes(BINARY)

    result = await server.load_genome_from_file(str(path))

    assert result["success"] is True
    assert result["cortical_area_count"] == 2
    assert result["genome_title"] is None
    assert feagi[-1].url.path == "/v1/genome/upload/file"
    assert feagi[-1].content == BINARY


@pytest.mark.usefixtures("feagi")
async def test_area_info_comes_from_the_area_record(monkeypatch: pytest.MonkeyPatch) -> None:
    async def record(_area_id: str) -> dict[str, Any]:
        return {"cortical_name": "gate_out", "dev_count": 3}

    monkeypatch.setattr(server.feagi, "fetch_cortical_area_properties", record)

    info = await server.feagi.get_area_semantic_info("a1")

    assert (info["name"], info["device_count"]) == ("gate_out", 3)
