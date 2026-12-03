"""``get_region_circuit(compact=True)``: reply size budget, edge summary default, rules, paging.

The fixture is a 30-area region (named like real areas, one to four mapping rules per edge) whose
compact reply used to be about 30 KB: every edge carried its whole rule list. The measured split
is asserted below, so a change that brings the rules back by default fails here.
"""

from __future__ import annotations

import json
from typing import Any
from urllib.parse import unquote

import pytest

from feagi_mcp import server
from feagi_mcp.compact_views import (
    REGION_EDGE_PAGE,
    REGION_EDGE_PAGE_WITH_RULES,
    compact_rule,
)
from feagi_mcp.feagi_client import FeagiClient

REPLY_BUDGET_BYTES = 20_000
AREAS = 30
EDGES_PER_AREA = 3
REGION = "region-1"
RULE_NAMES = ["block_to_block", "lateral_pairs_z", "all_to_all_projection", "episodic_memory_link"]


def _cid(i: int) -> str:
    return f"AREA{i:04d}=="


def _name(i: int) -> str:
    return f"circuit_stage_{i:02d}_population"


GEOMETRY = {
    _cid(i): {"cortical_name": _name(i), "cortical_dimensions": [i % 7 + 1, 4, 2]}
    for i in range(AREAS)
}
GEOMETRY["OUTSIDE=="] = {"cortical_name": "outside_source_area", "cortical_dimensions": [1, 1, 1]}
REGIONS = {REGION: {"title": "Detector circuit", "areas": [_cid(i) for i in range(AREAS)]}}


def _rules(k: int) -> list[dict[str, Any]]:
    return [
        {
            "morphology_id": RULE_NAMES[(k + r) % len(RULE_NAMES)],
            "morphology_scalar": [1, 1, 1],
            "postSynapticCurrent_multiplier": 1.5,
            "synaptic_delay_bursts": 1,
            "plasticity_flag": False,
        }
        for r in range(k % 4 + 1)
    ]


def _cortical_map() -> dict[str, Any]:
    cmap: dict[str, Any] = {}
    for i in range(AREAS):
        for hop in range(1, EDGES_PER_AREA + 1):
            cmap.setdefault(_cid(i), {})[_cid((i + hop * 3) % AREAS)] = _rules(i + hop)
    cmap["OUTSIDE=="] = {_cid(0): _rules(1)}
    return cmap


CMAP = _cortical_map()
EDGE_COUNT = sum(len(dsts) for dsts in CMAP.values())


class Resp:
    def __init__(self, data: Any, status: int = 200) -> None:
        self._data = data
        self.status_code = status
        self.text = str(data)

    def json(self) -> Any:
        return self._data


class Http:
    """The FEAGI HTTP transport: regions, mapping graph, geometry and realized synapses."""

    def __init__(self) -> None:
        self.synapse_urls: list[str] = []

    async def get(self, url: str, **_: Any) -> Resp:
        if url.endswith("/cortical_map_detailed"):
            return Resp(CMAP)
        if url.endswith("/regions_members"):
            return Resp(REGIONS)
        if url.endswith("/cortical_area/geometry"):
            return Resp(GEOMETRY)
        if "/v1/connectome/" in url:
            self.synapse_urls.append(url)
            area = unquote(url.split("/v1/connectome/")[1].split("/synapses")[0])
            if url.endswith("/synapses/incoming"):
                return Resp([{"target_neuron_id": 100 + _index(area)}])
            return Resp(
                [{"target_neuron_id": 100 + _index(d)} for d in CMAP.get(area, {})],
            )
        return Resp({}, 404)


def _index(cortical_id: str) -> int:
    return int(cortical_id[4:8]) if cortical_id.startswith("AREA") else 999


def _size(reply: dict[str, Any]) -> int:
    return len(json.dumps(reply))


@pytest.fixture
def http() -> Http:
    return Http()


@pytest.fixture
def client(http: Http) -> FeagiClient:
    brain = FeagiClient()
    brain._client = http  # type: ignore[assignment]
    return brain


def _old_reply(counts: dict[tuple[str, str], int]) -> dict[str, Any]:
    """The reply before the change: every edge, each with its full rule list and count."""
    edges = [
        {
            "src": GEOMETRY[s]["cortical_name"],
            "dst": GEOMETRY[d]["cortical_name"],
            "rules": [compact_rule(r) for r in rules],
            "synapses": counts[(s, d)],
            "scope": "internal",
        }
        for s, dsts in CMAP.items()
        for d, rules in dsts.items()
    ]
    return {"members": list(GEOMETRY.values())[:AREAS], "edges": edges}


def test_measured_cause_edge_rules_dominate_the_old_reply() -> None:
    old = _old_reply({(s, d): 1234 for s, dsts in CMAP.items() for d in dsts})
    assert _size(old) > REPLY_BUDGET_BYTES
    rules_bytes = sum(_size({"r": e["rules"]}) for e in old["edges"])
    members_bytes = _size({"m": old["members"]})
    edges_bytes = _size({"e": old["edges"]})
    assert edges_bytes > 0.9 * _size(old)
    assert members_bytes < 0.1 * _size(old)
    # rules are the largest single part of the edge rows; dropping them halves the reply
    assert rules_bytes > 0.4 * _size(old)


async def test_default_reply_is_an_edge_summary_page_under_budget(client: FeagiClient) -> None:
    reply = await client.get_region_circuit(REGION, compact=True)
    assert _size(reply) < REPLY_BUDGET_BYTES
    assert reply["edge_count"] == EDGE_COUNT
    assert reply["rules_included"] is False
    assert reply["limit"] == REGION_EDGE_PAGE
    assert reply["returned"] == min(REGION_EDGE_PAGE, EDGE_COUNT)
    assert all(set(e) == {"src", "dst", "scope", "synapses"} for e in reply["edges"])
    assert reply["member_count"] == AREAS == len(reply["members"])


async def test_default_reply_is_much_smaller_than_the_old_one(client: FeagiClient) -> None:
    old = _old_reply({(s, d): 1234 for s, dsts in CMAP.items() for d in dsts})
    reply = await client.get_region_circuit(REGION, compact=True)
    assert _size(reply) < _size(old) / 2


async def test_default_reply_through_the_server_tool_stays_under_budget(
    client: FeagiClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(server, "feagi", client)
    reply = await server.get_region_circuit(REGION, compact=True)
    assert _size(reply) < REPLY_BUDGET_BYTES


async def test_paging_walks_every_edge_once_and_ends_with_no_next_offset(
    client: FeagiClient,
) -> None:
    seen: list[tuple[str, str]] = []
    offset: int | None = 0
    first = True
    while offset is not None:
        reply = await client.get_region_circuit(REGION, compact=True, limit=40, offset=offset)
        assert _size(reply) < REPLY_BUDGET_BYTES
        assert ("members" in reply) is first  # members on the first page only
        first = False
        seen.extend((e["src"], e["dst"]) for e in reply["edges"])
        offset = reply["next_offset"]
    assert len(seen) == len(set(seen)) == EDGE_COUNT


async def test_include_rules_adds_the_rule_lists_in_smaller_pages(client: FeagiClient) -> None:
    reply = await client.get_region_circuit(REGION, compact=True, include_rules=True)
    assert reply["rules_included"] is True
    assert reply["limit"] == REGION_EDGE_PAGE_WITH_RULES
    assert all(e["rules"] and e["rules"][0]["rule"] in RULE_NAMES for e in reply["edges"])
    assert _size(reply) < REPLY_BUDGET_BYTES
    assert reply["next_offset"] == REGION_EDGE_PAGE_WITH_RULES


async def test_scoping_to_one_area_returns_its_edges_with_rules(client: FeagiClient) -> None:
    area = _cid(0)
    reply = await client.get_region_circuit(REGION, compact=True, area=area)
    expected = {(s, d) for s, dsts in CMAP.items() for d in dsts if area in (s, d)}
    assert reply["edge_count"] == len(expected)
    assert reply["area"] == _name(0)
    assert reply["rules_included"] is True
    assert all(_name(0) in (e["src"], e["dst"]) and e["rules"] for e in reply["edges"])
    assert _size(reply) < REPLY_BUDGET_BYTES


async def test_synapse_counts_are_read_for_the_returned_page_only(
    client: FeagiClient, http: Http
) -> None:
    await client.get_region_circuit(REGION, compact=True, limit=3)
    assert 0 < len(http.synapse_urls) <= 2 * 3  # at most one outgoing and one incoming per edge
    http.synapse_urls.clear()
    reply = await client.get_region_circuit(REGION, compact=True, limit=3, synapse_counts=False)
    assert http.synapse_urls == []
    assert all("synapses" not in e for e in reply["edges"])


async def test_counts_come_from_the_realized_edges(client: FeagiClient) -> None:
    reply = await client.get_region_circuit(REGION, compact=True, limit=5)
    assert all(e["synapses"] == 1 for e in reply["edges"])


async def test_unknown_region_is_an_error(client: FeagiClient) -> None:
    reply = await client.get_region_circuit("nope", compact=True)
    assert reply["error"] == "unknown_region"


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"limit": 0}, "limit"),
        ({"limit": True}, "limit"),
        ({"offset": -1}, "offset"),
        ({"offset": "2"}, "offset"),
    ],
)
async def test_bad_paging_arguments_are_rejected(
    client: FeagiClient, kwargs: dict[str, Any], message: str
) -> None:
    reply = await client.get_region_circuit(REGION, compact=True, **kwargs)
    assert message in reply["error"]


@pytest.mark.parametrize(
    "kwargs", [{"include_rules": True}, {"area": "AREA0001=="}, {"limit": 5}, {"offset": 1}]
)
async def test_compact_only_arguments_are_rejected_without_compact(
    client: FeagiClient, kwargs: dict[str, Any]
) -> None:
    reply = await client.get_region_circuit(REGION, **kwargs)
    assert "compact=True" in reply["error"]


async def test_full_view_is_unchanged_by_the_paging_arguments_existing(
    client: FeagiClient,
) -> None:
    client.get_cortical_id_name_mapping = _names  # type: ignore[method-assign]
    reply = await client.get_region_circuit(REGION)
    assert "boundary" in reply and "edges" in reply and "next_offset" not in reply


async def _names() -> dict[str, str]:
    return {_cid(i): _name(i) for i in range(AREAS)}


def test_server_docstring_states_the_default_pages() -> None:
    doc = " ".join((server.get_region_circuit.__doc__ or "").split())
    assert f"{REGION_EDGE_PAGE} summary edges" in doc
    assert f"{REGION_EDGE_PAGE_WITH_RULES} edges with rules" in doc
