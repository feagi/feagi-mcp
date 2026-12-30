"""monitor_activity on a FEAGI without ``/v1/monitoring/cortical_activity`` (FEAGI 0.1.3)."""

from __future__ import annotations

from typing import Any

import httpx

from feagi_mcp.feagi_client import FeagiClient


async def test_activity_is_counted_from_firing_history() -> None:
    requests: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.path == "/v1/monitoring/cortical_activity":
            return httpx.Response(404, text="Not Found")
        if request.method == "DELETE":
            return httpx.Response(200, json={})
        # bursts already held by an earlier subscription must not be read or counted
        frames: list[dict[str, Any]] = [
            {"burst": 9, "voxels": [[3, 0, 0]], "memory_neuron_ids": []}
        ]
        if "since" in request.url.params:
            frames = [
                {"burst": 11, "voxels": [[0, 0, 0], [1, 0, 0]], "memory_neuron_ids": []},
                {"burst": 12, "voxels": [], "memory_neuron_ids": []},
                {"burst": 13, "voxels": [[0, 0, 0]], "memory_neuron_ids": []},
            ]
        area = {"frames": frames}
        return httpx.Response(200, json={"current_burst": 10, "areas": {"a1": area}})

    client = FeagiClient()
    client._client = httpx.AsyncClient(transport=httpx.MockTransport(handle))

    result = await client.monitor_activity(
        "a1", duration_ms=1, include_lifetime_stats=False, summary_only=False
    )

    assert result["bursts_observed"] == 3
    assert result["firing_statistics"]["total_spikes"] == 3
    assert result["firing_statistics"]["active_neuron_count"] == 2
    assert [f["burst"] for f in result["spike_history"]] == [11, 13]
    reads = [r for r in requests if r.url.path == "/v1/burst_engine/fire_history"]
    since = [r.url.params.get("since") for r in reads if r.method == "GET"]
    assert since == [None, "11"]
    # another program may use the subscription, so it is left to expire
    assert not [r for r in requests if r.method == "DELETE"]
