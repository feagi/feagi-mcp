"""Tests for the region-scoped circuit view (``get_region_circuit``)."""

from __future__ import annotations

import base64
from unittest.mock import AsyncMock, MagicMock

import pytest

from feagi_mcp.feagi_client import FeagiClient
from feagi_mcp.region_circuit import (
    area_role,
    collect_member_areas,
    crossing_violations,
    mapping_edges,
    region_io_blockers,
    summarize_region_circuit,
)


def _cid(raw: bytes) -> str:
    """Base64 cortical id from 8 raw bytes."""
    assert len(raw) == 8
    return base64.b64encode(raw).decode("ascii")


IPU = _cid(b"isvi\x00\x00\x00\x00")
OPU = _cid(b"omot\x00\x00\x00\x00")
HIDDEN = _cid(b"chidden0")
NESTED = _cid(b"cnested0")
LONELY = _cid(b"clonely0")
OUTSIDE_SRC = _cid(b"coutsrc0")
OUTSIDE_DST = _cid(b"coutdst0")

RULE = [{"morphology_id": "projector", "postSynapticCurrent_multiplier": 1.0}]


def _regions() -> dict:
    return {
        "root": {"title": "Root", "areas": [OUTSIDE_SRC, OUTSIDE_DST], "regions": ["circ"]},
        "circ": {
            "title": "Detector",
            "parent_region_id": "root",
            "areas": [IPU, HIDDEN, OPU, LONELY],
            "regions": ["child"],
            "designated_inputs": [IPU],
            "designated_outputs": [],
        },
        "child": {"title": "Inner", "parent_region_id": "circ", "areas": [NESTED], "regions": []},
    }


def _cortical_map() -> dict:
    return {
        OUTSIDE_SRC: {HIDDEN: RULE},
        IPU: {HIDDEN: RULE},
        HIDDEN: {NESTED: RULE, OPU: RULE + RULE},
        NESTED: {OUTSIDE_DST: RULE},
        OPU: {HIDDEN: []},
    }


def _names() -> dict:
    return {IPU: "Vision", OPU: "Motor", HIDDEN: "Hidden", NESTED: "Nested"}


def _areas() -> dict:
    records = {cid: {"cortical_group": "CUSTOM"} for cid in (HIDDEN, NESTED, LONELY)}
    records[IPU] = {"cortical_group": "IPU"}
    records[OPU] = {"cortical_group": "OPU"}
    return records


class TestPureHelpers:
    def test_area_role_from_the_record(self):
        assert area_role({"cortical_group": "IPU"}) == "sensory"
        assert area_role({"cortical_group": "OPU"}) == "motor"
        assert area_role({"cortical_group": "CUSTOM"}) == "internal"
        assert area_role(None) == "undecodable"

    def test_members_are_recursive_unless_disabled(self):
        members, visited = collect_member_areas(_regions(), "circ", True)
        assert members == sorted([IPU, HIDDEN, OPU, LONELY, NESTED])
        assert visited == ["child", "circ"]
        members, visited = collect_member_areas(_regions(), "circ", False)
        assert NESTED not in members
        assert visited == ["circ"]

    def test_region_cycles_terminate(self):
        regions = {"a": {"areas": ["x"], "regions": ["b"]}, "b": {"areas": ["y"], "regions": ["a"]}}
        members, visited = collect_member_areas(regions, "a", True)
        assert members == ["x", "y"]
        assert visited == ["a", "b"]

    def test_unknown_child_region_raises(self):
        regions = {"a": {"areas": [], "regions": ["ghost"]}}
        with pytest.raises(KeyError):
            collect_member_areas(regions, "a", True)

    def test_edges_are_distinct_and_skip_empty_rule_lists(self):
        edges = mapping_edges(_cortical_map())
        assert (HIDDEN, OPU) in edges
        assert edges.count((HIDDEN, OPU)) == 1
        assert (OPU, HIDDEN) not in edges
        assert edges == sorted(edges)


class TestSummarize:
    def test_boundary_edges_and_isolation(self):
        out = summarize_region_circuit(
            _regions(), _cortical_map(), _names(), " circ ", True, _areas()
        )
        assert out["region_id"] == "circ"
        assert out["title"] == "Detector"
        assert out["member_count"] == 5
        assert out["edges"]["incoming"] == [[OUTSIDE_SRC, HIDDEN]]
        assert out["edges"]["outgoing"] == [[NESTED, OUTSIDE_DST]]
        assert sorted(out["edges"]["internal"]) == sorted(
            [[IPU, HIDDEN], [HIDDEN, NESTED], [HIDDEN, OPU]]
        )
        assert out["boundary"]["input_area_ids"] == sorted([IPU, HIDDEN])
        assert out["boundary"]["output_area_ids"] == sorted([OPU, NESTED])
        assert out["isolated_area_ids"] == [LONELY]
        assert out["designated"] == {"inputs": [IPU], "outputs": []}
        names = {m["cortical_id"]: (m["name"], m["role"]) for m in out["members"]}
        assert names[IPU] == ("Vision", "sensory")
        assert names[LONELY] == ("", "internal")

    def test_without_children_nested_area_becomes_outside(self):
        out = summarize_region_circuit(
            _regions(), _cortical_map(), _names(), "circ", include_child_regions=False
        )
        assert [HIDDEN, NESTED] in out["edges"]["outgoing"]
        assert HIDDEN in out["boundary"]["output_area_ids"]
        assert out["regions_included"] == ["circ"]

    def test_unknown_region_is_reported(self):
        out = summarize_region_circuit(_regions(), {}, {}, "nope")
        assert out["error"] == "unknown_region"
        assert out["region_id"] == "nope"

    def test_response_omits_mapping_rules(self):
        out = summarize_region_circuit(_regions(), _cortical_map(), _names(), "circ")
        assert "projector" not in repr(out)


def _response(payload: dict, status: int = 200) -> MagicMock:
    response = MagicMock()
    response.status_code = status
    response.json.return_value = payload
    response.text = "boom"
    return response


@pytest.fixture
def client() -> FeagiClient:
    """FeagiClient whose HTTP transport (outside the unit under test) is mocked."""
    instance = FeagiClient()
    instance._client = AsyncMock()
    return instance


class TestClientIntegration:
    @pytest.mark.asyncio
    async def test_fetches_public_endpoints_and_summarizes(self, client):
        payloads = {
            "/v1/region/regions_members": _regions(),
            "/v1/cortical_area/cortical_map_detailed": _cortical_map(),
            "/v1/cortical_area/cortical_id_name_mapping": _names(),
            "/v1/connectome/cortical_areas/list/detailed": _areas(),
        }

        async def get(url, **_kwargs):
            for path, payload in payloads.items():
                if url.endswith(path):
                    return _response(payload)
            raise AssertionError(f"unexpected url {url}")

        client._client.get.side_effect = get
        out = await client.get_region_circuit("circ")
        assert out["member_count"] == 5
        assert out["boundary"]["output_area_ids"] == sorted([OPU, NESTED])
        called = sorted(
            call.args[0].split("/v1/", 1)[1] for call in client._client.get.call_args_list
        )
        assert called == [
            "connectome/cortical_areas/list/detailed",
            "cortical_area/cortical_id_name_mapping",
            "cortical_area/cortical_map_detailed",
            "region/regions_members",
        ]

    @pytest.mark.asyncio
    async def test_upstream_failure_is_surfaced(self, client):
        async def get(url, **_kwargs):
            if url.endswith("cortical_map_detailed"):
                return _response({}, status=503)
            return _response(_regions())

        client._client.get.side_effect = get
        out = await client.get_region_circuit("circ")
        assert out["error"] == "cortical_map_detailed failed"
        assert out["detail"]["error"] == "HTTP 503"


class TestRegionIoBlockers:
    def test_incoming_from_outside_blocks_output_only(self):
        out = region_io_blockers(_regions(), _cortical_map(), _names(), HIDDEN)
        assert out["region_id"] == "circ"
        assert out["can_be_output"] is False
        assert [r["area_id"] for r in out["blocks_output"]["incoming_from_outside"]] == [
            OUTSIDE_SRC
        ]
        # a mapping into a nested child region crosses the child's edge (R2)
        assert out["can_be_input"] is False
        assert [r["area_id"] for r in out["blocks_input"]["outgoing_to_outside"]] == [NESTED]
        assert {v["needs"] for v in out["violations"]} >= {"input_port"}

    def test_area_with_only_internal_mappings_can_be_either(self):
        out = region_io_blockers(_regions(), _cortical_map(), _names(), IPU)
        assert out["can_be_input"] is True and out["can_be_output"] is True
        assert out["designated_input"] is True and out["designated_output"] is False

    def test_outgoing_to_outside_blocks_input(self):
        out = region_io_blockers(_regions(), _cortical_map(), _names(), NESTED, "child")
        assert out["can_be_input"] is False
        assert out["blocks_input"]["outgoing_to_outside"][0]["area_id"] == OUTSIDE_DST
        assert out["can_be_output"] is False  # HIDDEN (circ) feeds it from another region

    def test_region_mismatch_and_regionless_area_are_errors(self):
        assert region_io_blockers(_regions(), _cortical_map(), _names(), IPU, "root")["error"] == (
            "area_not_in_region"
        )
        assert region_io_blockers(_regions(), _cortical_map(), _names(), "ghost")["error"] == (
            "area_not_in_a_region"
        )

    def _blockers(self, src, dst, area, regions=None):
        regs = regions or _regions()
        return region_io_blockers(regs, {src: {dst: RULE}}, {}, area)

    def test_child_region_internal_area_is_not_reachable_from_parent(self):
        out = self._blockers(HIDDEN, NESTED, HIDDEN)
        assert out["can_be_input"] is False
        assert [(v["region_id"], v["needs"]) for v in out["violations"]] == [
            ("child", "input_port")
        ]

    def test_exported_port_chain_is_valid(self):
        regs = _regions()
        regs["child"]["designated_inputs"] = [NESTED]
        regs["circ"]["designated_inputs"] = [IPU, NESTED]  # exported: not a member of circ
        # HIDDEN (circ) -> NESTED enters child only; NESTED is child's input port
        assert crossing_violations(regs, HIDDEN, NESTED) == []

    def test_exported_entry_without_child_listing_is_invalid(self):
        regs = _regions()
        regs["circ"]["designated_inputs"] = [IPU, NESTED]
        # from outside the root board: needs NESTED exported by circ AND listed by child
        out = crossing_violations(regs, OUTSIDE_SRC, NESTED)
        assert {"circ", "child"} >= {v["region_id"] for v in out} and out

    def test_exported_chain_from_outside(self):
        regs = _regions()
        regs["child"]["designated_inputs"] = [NESTED]
        regs["circ"]["designated_inputs"] = [IPU, NESTED]
        regs["root"]["designated_outputs"] = []
        # source on root (the LCA) enters circ then child through exported ports: valid
        assert crossing_violations(regs, OUTSIDE_SRC, NESTED) == []

    def test_sibling_regions_need_output_and_input_ports(self):
        regs = _regions()
        sib = _cid(b"csibling")
        regs["root"]["regions"] = ["circ", "sib"]
        regs["sib"] = {"title": "Sibling", "parent_region_id": "root", "areas": [sib]}
        out = crossing_violations(regs, HIDDEN, sib)
        assert [(v["region_id"], v["needs"]) for v in out] == [
            ("circ", "output_port"),
            ("sib", "input_port"),
        ]
        regs["circ"]["designated_outputs"] = [HIDDEN]
        regs["sib"]["designated_inputs"] = [sib]
        assert crossing_violations(regs, HIDDEN, sib) == []

    def test_three_level_chain_needs_every_edge(self):
        regs = _regions()
        grand = _cid(b"cgrand00")
        regs["child"]["regions"] = ["grand"]
        regs["grand"] = {"title": "Deep", "parent_region_id": "child", "areas": [grand]}
        out = crossing_violations(regs, HIDDEN, grand)
        assert [v["region_id"] for v in out] == ["grand", "child"]  # innermost first

    def test_same_region_mapping_has_no_violation(self):
        assert crossing_violations(_regions(), HIDDEN, OPU) == []

    def test_parent_other_areas_blocker_for_the_child(self):
        assert self._blockers(NESTED, HIDDEN, NESTED)["can_be_input"] is False
        assert self._blockers(HIDDEN, OPU, HIDDEN)["can_be_input"] is True

    async def test_client_tool_reads_the_three_payloads(self):
        client = FeagiClient()
        client._resolve_area_refs = AsyncMock(return_value=([HIDDEN], None))  # type: ignore[method-assign]
        client.get_regions_members = AsyncMock(return_value=_regions())  # type: ignore[method-assign]
        client.get_cortical_map_detailed = AsyncMock(return_value=_cortical_map())  # type: ignore[method-assign]
        client.get_cortical_id_name_mapping = AsyncMock(return_value=_names())  # type: ignore[method-assign]
        out = await client.get_region_io_blockers("Hidden")
        assert out["can_be_output"] is False and out["name"] == "Hidden"
        client.get_regions_members = AsyncMock(return_value={"error": "HTTP 500"})  # type: ignore[method-assign]
        assert (await client.get_region_io_blockers("Hidden"))["error"] == "regions_members failed"
