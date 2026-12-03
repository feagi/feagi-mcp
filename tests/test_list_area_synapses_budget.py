"""``list_area_synapses``: reply size budget, source/destination filters, capped weight lists.

The fixture is a memory area with 8 memory neurons that project to 6 destination areas, every
synapse carrying its own learned weight (the case that produced a 56 KB reply: ``view="edges"``
with no ``limit`` returns every edge).
"""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from feagi_mcp import server
from feagi_mcp.area_refs import AREA_ARGS
from feagi_mcp.feagi_client import (
    MEMORY_NEURON_ID_BASE,
    SYNAPSE_EDGES_DEFAULT_PAGE,
    SYNAPSE_SUMMARY_MAX_UNIQUE_VALUES,
    FeagiClient,
    _evenly_sampled,
    _shape_synapse_view,
    filter_synapse_edges,
)

REPLY_BUDGET_BYTES = 20_000
# Measured once: 198 synapses came back as 54.4 KB through the MCP, about 275 B per edge.
MEASURED_EDGE_ROW_BYTES = 275
MEMORY_NEURONS = 8
DESTINATIONS = 6
TARGETS_PER_DESTINATION = 40
MEM_AREA = "bUJTX01lbco="
DEST_AREAS = [f"ZGVzdA{i}=" for i in range(DESTINATIONS)]


def _target_id(dest: int, target: int) -> int:
    return 1000 * (dest + 1) + target


def _edges() -> list[dict[str, Any]]:
    """Every memory neuron to every target of every destination, one distinct weight each."""
    edges: list[dict[str, Any]] = []
    for n in range(MEMORY_NEURONS):
        for d in range(DESTINATIONS):
            for t in range(TARGETS_PER_DESTINATION):
                edges.append(
                    {
                        "source_neuron_id": MEMORY_NEURON_ID_BASE + n,
                        "target_neuron_id": _target_id(d, t),
                        "synapse_type": 0,
                        "edge_flags": 1,
                        "edge_flag_names": ["associative_memory"],
                        "modulation_group": 0,
                        "weight": 1.0 + (len(edges) * 0.000731),
                        "postsynaptic_potential": 1.0 + (len(edges) * 0.0001),
                    }
                )
    return edges


def _dest_incoming(dest: int) -> list[dict[str, Any]]:
    """What the destination's incoming endpoint returns: one edge per target neuron."""
    return [
        {"source_neuron_id": MEMORY_NEURON_ID_BASE, "target_neuron_id": _target_id(dest, t)}
        for t in range(TARGETS_PER_DESTINATION)
    ]


def _response(payload: Any, status: int = 200) -> MagicMock:
    response = MagicMock()
    response.status_code = status
    response.json.return_value = payload
    response.text = json.dumps(payload)
    return response


def _size(reply: dict[str, Any]) -> int:
    return len(json.dumps(reply))


@pytest.fixture
def client() -> FeagiClient:
    """FeagiClient whose HTTP layer serves the fixture area and its six destinations."""
    brain = FeagiClient()
    edges = _edges()

    async def fake_get(url: str, **_kwargs: Any) -> MagicMock:
        if url.endswith("/synapses/incoming"):
            for d, dest in enumerate(DEST_AREAS):
                if f"/{dest.replace('=', '%3D')}/" in url:
                    return _response(_dest_incoming(d))
            return _response([])
        if url.endswith("/synapses"):
            return _response(edges)
        raise AssertionError(f"unexpected GET {url}")

    brain._client = AsyncMock()
    brain._client.get = AsyncMock(side_effect=fake_get)
    return brain


def test_fixture_matches_the_reported_case() -> None:
    assert len(_edges()) == MEMORY_NEURONS * DESTINATIONS * TARGETS_PER_DESTINATION


async def test_cause_of_the_56kb_reply_was_an_unpaged_edge_list(client: FeagiClient) -> None:
    """Every edge in one reply is over budget; this is what the default page now prevents."""
    reply = await client.list_area_synapses(MEM_AREA, view="edges", all_edges=True)
    assert reply["returned"] == reply["synapse_count"] > 1000
    assert reply["next_offset"] is None and reply["limit"] is None
    assert _size(reply) > REPLY_BUDGET_BYTES


async def test_edges_without_limit_return_one_default_page_under_budget(
    client: FeagiClient,
) -> None:
    reply = await client.list_area_synapses(MEM_AREA, view="edges")
    total = len(_edges())
    assert reply["synapse_count"] == total
    assert reply["returned"] == reply["limit"] == SYNAPSE_EDGES_DEFAULT_PAGE
    assert reply["offset"] == 0 and reply["truncated"] is True
    assert reply["next_offset"] == SYNAPSE_EDGES_DEFAULT_PAGE
    assert _size(reply) < REPLY_BUDGET_BYTES


async def test_default_page_walk_covers_every_edge_once(client: FeagiClient) -> None:
    seen: list[tuple[int, int]] = []
    offset: int | None = 0
    pages = 0
    while offset is not None:
        reply = await client.list_area_synapses(MEM_AREA, view="edges", offset=offset)
        assert _size(reply) < REPLY_BUDGET_BYTES
        seen.extend((s["source_neuron_id"], s["target_neuron_id"]) for s in reply["synapses"])
        offset = reply["next_offset"]
        pages += 1
    assert seen == [(e["source_neuron_id"], e["target_neuron_id"]) for e in _edges()]
    assert pages == -(-len(_edges()) // SYNAPSE_EDGES_DEFAULT_PAGE)


async def test_explicit_limit_overrides_the_default_page(client: FeagiClient) -> None:
    reply = await client.list_area_synapses(MEM_AREA, view="edges", limit=7)
    assert reply["returned"] == reply["limit"] == 7 and reply["next_offset"] == 7


async def test_last_page_has_no_next_offset(client: FeagiClient) -> None:
    last = (len(_edges()) // SYNAPSE_EDGES_DEFAULT_PAGE) * SYNAPSE_EDGES_DEFAULT_PAGE
    reply = await client.list_area_synapses(MEM_AREA, view="edges", offset=last)
    assert reply["truncated"] is False and reply["next_offset"] is None


async def test_both_directions_default_page_stays_under_budget(client: FeagiClient) -> None:
    reply = await client.list_area_synapses(MEM_AREA, direction="both", view="edges")
    half = SYNAPSE_EDGES_DEFAULT_PAGE // 2
    assert reply["outgoing"]["returned"] == half and reply["outgoing"]["limit"] == half
    assert reply["outgoing_synapse_count"] == len(_edges())
    assert _size(reply) < REPLY_BUDGET_BYTES


def test_default_page_fits_the_budget_at_the_measured_row_size() -> None:
    """The derivation: a row measured at about 275 B (198 synapses = 54.4 KB) per edge."""
    padded = [{**e, "pad": "x" * 60} for e in _edges()]
    row_bytes = _size({"s": padded}) / len(padded)
    assert row_bytes >= MEASURED_EDGE_ROW_BYTES
    reply = _shape_synapse_view(padded, "edges", SYNAPSE_EDGES_DEFAULT_PAGE, 0)
    assert _size(reply) < REPLY_BUDGET_BYTES
    assert int(0.8 * REPLY_BUDGET_BYTES / MEASURED_EDGE_ROW_BYTES) == SYNAPSE_EDGES_DEFAULT_PAGE


async def test_all_edges_cannot_be_combined_with_limit(client: FeagiClient) -> None:
    reply = await client.list_area_synapses(MEM_AREA, view="edges", all_edges=True, limit=5)
    assert "all_edges" in reply["error"]


def test_server_docstring_states_the_default_page() -> None:
    doc = server.list_area_synapses.__doc__ or ""
    assert f"{SYNAPSE_EDGES_DEFAULT_PAGE} edges" in doc


async def test_server_tool_edges_default_stays_under_budget(
    client: FeagiClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(server, "feagi", client)
    reply = await server.list_area_synapses(MEM_AREA, view="edges")
    assert reply["returned"] == SYNAPSE_EDGES_DEFAULT_PAGE
    assert _size(reply) < REPLY_BUDGET_BYTES


async def test_summary_stays_under_budget_with_all_distinct_weights(client: FeagiClient) -> None:
    reply = await client.list_area_synapses(MEM_AREA, view="summary")
    assert _size(reply) < REPLY_BUDGET_BYTES
    assert reply["synapse_count"] == len(_edges())
    assert reply["unique_weight_count"] == len(_edges())
    assert reply["unique_weights_truncated"] is True
    assert len(reply["unique_weights"]) == SYNAPSE_SUMMARY_MAX_UNIQUE_VALUES
    assert len(reply["unique_postsynaptic_potentials"]) == SYNAPSE_SUMMARY_MAX_UNIQUE_VALUES
    assert reply["unique_weights"] == sorted(reply["unique_weights"])
    all_weights = [e["weight"] for e in _edges()]
    assert reply["unique_weights"][0] == min(all_weights)
    assert reply["unique_weights"][-1] == max(all_weights)
    assert reply["all_weights_equal"] is False


async def test_summary_default_through_the_server_tool_stays_under_budget(
    client: FeagiClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(server, "feagi", client)
    reply = await server.list_area_synapses(MEM_AREA)
    assert reply["view"] == "summary"
    assert _size(reply) < REPLY_BUDGET_BYTES


async def test_short_weight_lists_are_not_truncated(client: FeagiClient) -> None:
    client._client.get = AsyncMock(
        return_value=_response(
            [
                {"source_neuron_id": 1, "target_neuron_id": 2, "weight": 0.5},
                {"source_neuron_id": 1, "target_neuron_id": 3, "weight": 1.5},
            ]
        )
    )
    reply = await client.list_area_synapses(MEM_AREA, view="summary")
    assert reply["unique_weights"] == [0.5, 1.5]
    assert reply["unique_weight_count"] == 2
    assert reply["unique_weights_truncated"] is False


async def test_filter_by_source_neuron_id(client: FeagiClient) -> None:
    neuron = MEMORY_NEURON_ID_BASE + 3
    reply = await client.list_area_synapses(MEM_AREA, view="edges", source_neuron_id=neuron)
    assert reply["synapse_count"] == DESTINATIONS * TARGETS_PER_DESTINATION
    assert {e["source_neuron_id"] for e in reply["synapses"]} == {neuron}
    assert reply["filters"] == {"source_neuron_id": neuron}
    assert reply["unfiltered_synapse_count"] == len(_edges())


async def test_filter_by_destination_area(client: FeagiClient) -> None:
    reply = await client.list_area_synapses(MEM_AREA, view="edges", destination_area=DEST_AREAS[2])
    assert reply["synapse_count"] == MEMORY_NEURONS * TARGETS_PER_DESTINATION
    targets = {e["target_neuron_id"] for e in reply["synapses"]}
    assert targets == {_target_id(2, t) for t in range(TARGETS_PER_DESTINATION)}
    assert reply["filters"] == {"destination_area": DEST_AREAS[2]}


async def test_both_filters_with_a_page_stay_under_budget(client: FeagiClient) -> None:
    neuron = MEMORY_NEURON_ID_BASE + 5
    reply = await client.list_area_synapses(
        MEM_AREA,
        view="edges",
        limit=25,
        source_neuron_id=neuron,
        destination_area=DEST_AREAS[0],
    )
    assert reply["synapse_count"] == TARGETS_PER_DESTINATION
    assert reply["returned"] == 25 and reply["truncated"] is True
    assert _size(reply) < REPLY_BUDGET_BYTES
    assert reply["filters"] == {"source_neuron_id": neuron, "destination_area": DEST_AREAS[0]}


async def test_filtered_summary_counts_only_matching_edges(client: FeagiClient) -> None:
    reply = await client.list_area_synapses(
        MEM_AREA, view="summary", source_neuron_id=MEMORY_NEURON_ID_BASE
    )
    assert reply["synapse_count"] == DESTINATIONS * TARGETS_PER_DESTINATION
    assert reply["unique_source_count"] == 1
    assert _size(reply) < REPLY_BUDGET_BYTES


async def test_no_match_returns_an_empty_listing_not_an_error(client: FeagiClient) -> None:
    reply = await client.list_area_synapses(MEM_AREA, view="edges", source_neuron_id=7)
    assert "error" not in reply
    assert reply["synapse_count"] == 0 and reply["synapses"] == []


async def test_source_filter_applies_to_both_directions(client: FeagiClient) -> None:
    neuron = MEMORY_NEURON_ID_BASE
    reply = await client.list_area_synapses(
        MEM_AREA, direction="both", view="edges", limit=5, source_neuron_id=neuron
    )
    assert reply["outgoing_synapse_count"] == DESTINATIONS * TARGETS_PER_DESTINATION
    assert reply["filters"] == {"source_neuron_id": neuron}


@pytest.mark.parametrize("direction", ["incoming", "both"])
async def test_destination_area_requires_outgoing(client: FeagiClient, direction: str) -> None:
    reply = await client.list_area_synapses(
        MEM_AREA, direction=direction, destination_area=DEST_AREAS[0]
    )
    assert "outgoing" in reply["error"]


@pytest.mark.parametrize("bad", [-1, True, "3", 1.5])
async def test_bad_source_neuron_id_is_rejected(client: FeagiClient, bad: Any) -> None:
    reply = await client.list_area_synapses(MEM_AREA, source_neuron_id=bad)
    assert "source_neuron_id" in reply["error"]


async def test_empty_destination_area_is_rejected(client: FeagiClient) -> None:
    reply = await client.list_area_synapses(MEM_AREA, destination_area="  ")
    assert "destination_area" in reply["error"]


async def test_destination_lookup_failure_is_an_error_without_fallback(
    client: FeagiClient,
) -> None:
    client._client.get = AsyncMock(return_value=_response({"detail": "nope"}, status=404))
    reply = await client.list_area_synapses(MEM_AREA, destination_area=DEST_AREAS[0])
    assert reply["error"].startswith("destination_area")
    assert "synapses" not in reply


async def test_server_tool_passes_the_filters_through(
    client: FeagiClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, Any] = {}

    async def fake_list(area: str, **kwargs: Any) -> dict[str, Any]:
        seen.update(kwargs)
        return {"cortical_area_id": area}

    monkeypatch.setattr(client, "list_area_synapses", fake_list)
    monkeypatch.setattr(server, "feagi", client)
    await server.list_area_synapses(
        MEM_AREA, view="edges", limit=3, source_neuron_id=9, destination_area=DEST_AREAS[1]
    )
    assert seen["source_neuron_id"] == 9 and seen["destination_area"] == DEST_AREAS[1]
    assert seen["limit"] == 3


def test_destination_area_is_resolved_like_other_area_arguments() -> None:
    assert "destination_area" in AREA_ARGS["list_area_synapses"]


def test_evenly_sampled_keeps_min_max_and_order() -> None:
    values = [float(i) for i in range(100)]
    sample = _evenly_sampled(values, 5)
    assert sample == [0.0, 25.0, 50.0, 74.0, 99.0]
    assert _evenly_sampled(values[:3], 5) == values[:3]
    assert _evenly_sampled(values, 1) == [0.0]


def test_filter_synapse_edges_ignores_malformed_rows_only_when_filtering() -> None:
    rows: list[Any] = [{"source_neuron_id": 1, "target_neuron_id": 2}, "junk", {"src_id": 1}]
    assert filter_synapse_edges(rows) is rows
    assert filter_synapse_edges(rows, source_neuron_id=1) == [rows[0], rows[2]]
    assert filter_synapse_edges(rows, target_neuron_ids={2}) == [rows[0]]
    assert filter_synapse_edges(rows, source_neuron_id=1, target_neuron_ids={9}) == []


async def test_mapping_plasticity_diagnostics_reads_every_edge_not_one_page(
    client: FeagiClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The weight statistics cover all matched synapses, so the scan must not be paged."""
    calls: list[dict[str, Any]] = []
    real_list = client.list_area_synapses

    async def recording(area: str, **kwargs: Any) -> dict[str, Any]:
        calls.append(kwargs)
        return await real_list(area, **kwargs)

    async def mapping(src: str, dst: str) -> dict[str, Any]:
        return {"src_area": src, "dst_area": dst, "rules": []}

    async def properties(cid: str) -> dict[str, Any]:
        return {"cortical_id": cid}

    monkeypatch.setattr(client, "list_area_synapses", recording)
    monkeypatch.setattr(client, "get_cortical_mapping", mapping)
    monkeypatch.setattr(client, "fetch_cortical_area_properties", properties)
    result = await client.get_mapping_plasticity_diagnostics(MEM_AREA, DEST_AREAS[0])
    assert calls and all(call.get("all_edges") is True for call in calls[:2])
    assert result["synapse_scan"]["outgoing_synapse_count_from_src"] == len(_edges())
