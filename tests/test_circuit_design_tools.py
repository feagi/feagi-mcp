"""Tests for Tier 1 slim listings, circuit-design helpers, and embodiment proxies.

Covers the MCP improvements added on top of the deficiency gap-fillers:

* ``list_morphologies_summary`` (filtered + paginated slim view).
* ``get_connectivity_summary`` (slim tabular view from cortical_map_detailed).
* ``inspect_cortical_areas_minimal`` (plasticity-relevant projection of the
  multi-area inspection payload).
* ``build_reflex_mapping`` (compose ``create_morphology`` + ``update_cortical_mapping``).
* ``auto_polarity_probe`` (force-fire each OPU column, compare sensor centroid
  against baseline).
* ``embodiment_get_physics_state`` / ``embodiment_set_joint_state`` HTTP proxies.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from feagi_mcp.feagi_client import FeagiClient
from feagi_mcp.stance_mapping import compile_stance_offset_rows as compile_rows
from tests.io_fixtures import OPU_ID, FakeFeagi, opu_area, registration, servo_coding


@pytest.fixture
def mock_client() -> FeagiClient:
    """FeagiClient with a mocked HTTPX client."""
    client = FeagiClient()
    client._client = AsyncMock()
    return client


def _ok(payload):
    """Build a MagicMock that mimics a 200 httpx response."""
    response = MagicMock()
    response.status_code = 200
    response.json.return_value = payload
    return response


class TestListMorphologiesSummary:
    @pytest.mark.asyncio
    async def test_returns_slim_rows_and_pagination(self, mock_client):
        full = {
            "0_0_0-1_0_0": {
                "class": "custom",
                "name": "0_0_0-1_0_0",
                "type": "patterns",
                "source": "genome",
                "parameters": {"patterns": [[[0, 0, 0], [1, 0, 0]]]},
            },
            "all_to_all": {
                "class": "core",
                "name": "all_to_all",
                "type": "patterns",
                "source": "genome",
                "parameters": {"patterns": [[["*", "*", "*"], ["*", "*", "*"]]]},
            },
            "lateral_+x": {
                "class": "core",
                "name": "lateral_+x",
                "type": "vectors",
                "source": "genome",
                "parameters": {"vectors": [[1, 0, 0]]},
            },
        }
        mock_client._client.get.return_value = _ok(full)

        out = await mock_client.list_morphologies_summary(limit=2, offset=0)

        assert out["total_unfiltered"] == 3
        assert out["total_filtered"] == 3
        assert out["returned"] == 2
        assert [r["name"] for r in out["items"]] == ["0_0_0-1_0_0", "all_to_all"]
        assert out["items"][0]["pattern_count"] == 1
        assert out["items"][1]["type"] == "patterns"
        # Each row stays small.
        for row in out["items"]:
            assert set(row.keys()) == {"name", "type", "class", "pattern_count", "source"}

    @pytest.mark.asyncio
    async def test_filters_apply_before_pagination(self, mock_client):
        full = {
            "lateral_+x": {
                "class": "core",
                "type": "vectors",
                "parameters": {"vectors": [[1, 0, 0]]},
            },
            "lateral_-x": {
                "class": "core",
                "type": "vectors",
                "parameters": {"vectors": [[-1, 0, 0]]},
            },
            "tile": {"class": "core", "type": "composite", "parameters": {}},
        }
        mock_client._client.get.return_value = _ok(full)

        out = await mock_client.list_morphologies_summary(name_substring="lateral")
        assert out["total_filtered"] == 2

        out = await mock_client.list_morphologies_summary(type_filter="vectors")
        assert out["total_filtered"] == 2

        out = await mock_client.list_morphologies_summary(
            class_filter="core",
            type_filter="composite",
        )
        assert out["total_filtered"] == 1

    @pytest.mark.asyncio
    async def test_returns_empty_summary_when_upstream_returns_no_data(self, mock_client):
        mock_client._client.get.return_value = MagicMock(status_code=500, text="boom")
        out = await mock_client.list_morphologies_summary()
        assert out["total_unfiltered"] == 0
        assert out["total_filtered"] == 0
        assert out["items"] == []


class TestGetConnectivitySummary:
    @pytest.mark.asyncio
    async def test_flattens_detailed_map(self, mock_client):
        mock_client._client.get.return_value = _ok(
            {
                "src_a": {
                    "dst_x": [
                        {
                            "morphology_id": "all_to_all",
                            "postSynapticCurrent_multiplier": 5,
                            "plasticity_flag": False,
                            "plasticity_constant": 0,
                        },
                        {
                            "morphology_id": "lateral_+x",
                            "postSynapticCurrent_multiplier": 1,
                            "plasticity_flag": True,
                            "plasticity_constant": 7,
                        },
                    ],
                    "dst_y": [
                        {
                            "morphology_id": "tile",
                            "postSynapticCurrent_multiplier": -2,
                            "plasticity_flag": False,
                            "plasticity_constant": 0,
                        }
                    ],
                },
                "src_b": {
                    "dst_x": [
                        {
                            "morphology_id": "all_to_0-0-0",
                            "postSynapticCurrent_multiplier": 3,
                            "plasticity_flag": False,
                            "plasticity_constant": 0,
                        }
                    ],
                },
            }
        )

        out = await mock_client.get_connectivity_summary()
        assert out["total_filtered"] == 4
        names = [(r["src"], r["dst"], r["morphology"]) for r in out["items"]]
        assert ("src_a", "dst_x", "all_to_all") in names
        required_keys = {"src", "dst", "morphology", "psc_mult", "plasticity"}
        assert all(set(r.keys()) >= required_keys for r in out["items"])
        shared = [r for r in out["items"] if r["src"] == "src_a" and r["dst"] == "dst_x"]
        assert all(r["edge_morphologies"] == ["all_to_all", "lateral_+x"] for r in shared)
        single = [r for r in out["items"] if (r["src"], r["dst"]) != ("src_a", "dst_x")]
        assert all("edge_morphologies" not in r for r in single)

    @pytest.mark.asyncio
    async def test_filters_and_pagination(self, mock_client):
        mock_client._client.get.return_value = _ok(
            {
                "src_a": {
                    "dst_x": [{"morphology_id": "m1", "postSynapticCurrent_multiplier": 1}],
                    "dst_y": [{"morphology_id": "m2", "postSynapticCurrent_multiplier": 2}],
                },
                "src_b": {
                    "dst_x": [{"morphology_id": "m3", "postSynapticCurrent_multiplier": 3}],
                },
            }
        )
        out = await mock_client.get_connectivity_summary(src_filter="src_a", limit=1)
        assert out["total_filtered"] == 2
        assert out["returned"] == 1

        out2 = await mock_client.get_connectivity_summary(dst_filter="dst_x")
        assert {r["src"] for r in out2["items"]} == {"src_a", "src_b"}


class TestInspectCorticalAreasMinimal:
    @pytest.mark.asyncio
    async def test_projects_to_known_fields(self, mock_client):
        full_payload = {
            "id_a": {
                "cortical_name": "imu-0",
                "area_type": "IPU",
                "cortical_dimensions": [3, 1, 10],
                "neuron_count": 30,
                "neuron_fire_threshold": 1.0,
                "neuron_post_synaptic_potential": 5.0,
                "neuron_post_synaptic_potential_max": 50.0,
                "neuron_excitability": 100,
                "neuron_leak_coefficient": 0.0,
                "neuron_refractory_period": 1,
                "neuron_snooze_period": 0,
                "neuron_consecutive_fire_count": 1,
                "neuron_plasticity_constant": 0,
                "neuron_psp_uniform_distribution": True,
                "neuron_mp_charge_accumulation": False,
                "neuron_burst_engine_active": True,
                "incoming_synapse_count": 0,
                "outgoing_synapse_count": 30,
                "visualization_geometry": "BIG_BLOB_THAT_SHOULD_BE_DROPPED",
                "encoding_options": ["lots", "of", "stuff"],
            },
        }
        mock_client._client.post.return_value = _ok(full_payload)

        out = await mock_client.inspect_cortical_areas_minimal(["id_a"])
        assert "id_a" in out
        projected = out["id_a"]
        assert "visualization_geometry" not in projected
        assert "encoding_options" not in projected
        assert projected["neuron_post_synaptic_potential_max"] == 50.0
        assert projected["incoming_synapse_count"] == 0

    @pytest.mark.asyncio
    async def test_includes_rate_modulated_leak_from_properties(self, mock_client):
        rml = {
            "enabled": True,
            "target_firing_per_burst": 0.1,
            "rate_ema_tau_bursts": 50.0,
        }
        full_payload = {
            "id_b": {
                "cortical_name": "custom_a",
                "area_type": "CUSTOM",
                "cortical_dimensions": [1, 1, 1],
                "neuron_count": 1,
                "properties": {"rate_modulated_leak": rml},
            },
        }
        mock_client._client.post.return_value = _ok(full_payload)
        out = await mock_client.inspect_cortical_areas_minimal(["id_b"])
        assert "id_b" in out
        assert out["id_b"]["rate_modulated_leak"] == rml

    @pytest.mark.asyncio
    async def test_exposes_constant_leak_and_leak_current_fields(self, mock_client):
        rml = {
            "enabled": True,
            "leak_target": "current",
            "leak_current_min": 0.0,
            "leak_current_max": 4.0,
        }
        payload = {
            "cortical_name": "c",
            "area_type": "CUSTOM",
            "neuron_constant_leak": 0.25,
            "properties": {"rate_modulated_leak": rml},
        }
        mock_client._client.post.return_value = _ok({"id_k": payload})
        out = await mock_client.inspect_cortical_areas_minimal(["id_k"])
        assert out["id_k"]["neuron_constant_leak"] == 0.25
        assert out["id_k"]["rate_modulated_leak"] == rml
        mock_client._client.post.return_value = _ok(payload)
        one = await mock_client.get_area_parameters("id_k")
        assert one["neuron_constant_leak"] == 0.25
        assert one["rate_modulated_leak"]["leak_target"] == "current"
        # Compact: the projection stays small.
        assert len(str(one)) < 2000

    @pytest.mark.asyncio
    async def test_get_area_parameters_returns_whole_rate_modulated_leak(self, mock_client):
        rml = {
            "enabled": True,
            "target_mode": "per_neuron",
            "arm_bursts": 20,
            "arm_tau_bursts": 5.0,
            "min_target_firing_per_burst": 0.01,
            "arm_epoch": 3,
        }
        mock_client._client.post.return_value = _ok(
            {
                "cortical_name": "c",
                "area_type": "CUSTOM",
                "properties": {"rate_modulated_leak": rml},
            }
        )
        out = await mock_client.get_area_parameters("id_p")
        assert out["rate_modulated_leak"] == rml

    @pytest.mark.asyncio
    async def test_update_cortical_mapping_sends_postsynaptic_current_key(self, mock_client):
        mock_client._client.put.return_value = _ok({"message": "ok"})
        rules = [{"morphology_id": "m", "psc_multiplier": 0.5}]
        await mock_client.update_cortical_mapping("a", "b", rules)
        sent = mock_client._client.put.call_args.kwargs["json"]["mapping_string"]
        assert sent == [{"morphology_id": "m", "postSynapticCurrent_multiplier": 0.5}]
        assert rules[0] == {"morphology_id": "m", "psc_multiplier": 0.5}

    @pytest.mark.asyncio
    async def test_prefers_top_level_rate_modulated_leak(self, mock_client):
        top: dict = {"enabled": True}
        nested: dict = {"enabled": False}
        full_payload = {
            "id_c": {
                "cortical_name": "custom_b",
                "area_type": "CUSTOM",
                "cortical_dimensions": [1, 1, 1],
                "neuron_count": 1,
                "rate_modulated_leak": top,
                "properties": {"rate_modulated_leak": nested},
            },
        }
        mock_client._client.post.return_value = _ok(full_payload)
        out = await mock_client.inspect_cortical_areas_minimal(["id_c"])
        assert out["id_c"]["rate_modulated_leak"] == top

    @pytest.mark.asyncio
    async def test_rejects_empty_list(self, mock_client):
        out = await mock_client.inspect_cortical_areas_minimal([])
        assert "error" in out
        mock_client._client.post.assert_not_called()


class TestBuildReflexMapping:
    @pytest.mark.asyncio
    async def test_creates_morphology_then_updates_mapping(self, mock_client):
        mock_client.create_morphology = AsyncMock(return_value={"success": True})
        mock_client.get_cortical_mapping = AsyncMock(return_value={"rules": []})
        mock_client.update_cortical_mapping = AsyncMock(return_value={"success": True})

        out = await mock_client.build_reflex_mapping(
            src_area_id="src",
            dst_area_id="dst",
            morphology_name="hinge_to_cart",
            voxel_mappings=[
                {"src": [0, 0, 0], "dst": [0, 0, 4]},
                {"src": [0, 0, 1], "dst": [0, 0, 3]},
            ],
            postsynaptic_current_multiplier=5,
            plasticity_flag=True,
            plasticity_constant=2,
        )

        assert out["patterns_count"] == 2
        assert out["rule"]["postSynapticCurrent_multiplier"] == 5
        assert out["rule"]["plasticity_flag"] is True
        assert out["rule"]["morphology_id"] == "hinge_to_cart"

        mock_client.create_morphology.assert_awaited_once()
        morph_args = mock_client.create_morphology.await_args.kwargs
        assert morph_args["morphology_name"] == "hinge_to_cart"
        assert morph_args["morphology_type"] == "patterns"
        patterns = morph_args["morphology_parameters"]["patterns"]
        assert patterns == [[[0, 0, 0], [0, 0, 4]], [[0, 0, 1], [0, 0, 3]]]

        mock_client.update_cortical_mapping.assert_awaited_once()
        rules_sent = mock_client.update_cortical_mapping.await_args.kwargs["mapping_rules"]
        assert rules_sent[0]["morphology_id"] == "hinge_to_cart"

    @pytest.mark.asyncio
    async def test_replace_existing_skips_existing_rules_fetch(self, mock_client):
        mock_client.create_morphology = AsyncMock(return_value={"success": True})
        mock_client.get_cortical_mapping = AsyncMock(return_value={"rules": []})
        mock_client.update_cortical_mapping = AsyncMock(return_value={"success": True})

        await mock_client.build_reflex_mapping(
            src_area_id="src",
            dst_area_id="dst",
            morphology_name="m",
            voxel_mappings=[{"src": [0, 0, 0], "dst": [0, 0, 0]}],
            postsynaptic_current_multiplier=1,
            replace_existing=True,
        )
        mock_client.get_cortical_mapping.assert_not_awaited()
        rules_sent = mock_client.update_cortical_mapping.await_args.kwargs["mapping_rules"]
        assert len(rules_sent) == 1

    @pytest.mark.asyncio
    async def test_appends_to_existing_rules(self, mock_client):
        mock_client.create_morphology = AsyncMock(return_value={"success": True})
        existing_rule = {
            "morphology_id": "old",
            "postSynapticCurrent_multiplier": 1,
            "plasticity_flag": False,
        }
        mock_client.get_cortical_mapping = AsyncMock(return_value={"rules": [existing_rule]})
        mock_client.update_cortical_mapping = AsyncMock(return_value={"success": True})

        await mock_client.build_reflex_mapping(
            src_area_id="src",
            dst_area_id="dst",
            morphology_name="new",
            voxel_mappings=[{"src": [0, 0, 0], "dst": [0, 0, 0]}],
            postsynaptic_current_multiplier=2,
        )
        rules_sent = mock_client.update_cortical_mapping.await_args.kwargs["mapping_rules"]
        assert len(rules_sent) == 2
        assert rules_sent[0]["morphology_id"] == "old"
        assert rules_sent[1]["morphology_id"] == "new"

    @pytest.mark.asyncio
    async def test_rejects_bad_voxel_mapping_shape(self, mock_client):
        mock_client.create_morphology = AsyncMock()
        out = await mock_client.build_reflex_mapping(
            src_area_id="s",
            dst_area_id="d",
            morphology_name="m",
            voxel_mappings=[{"src": [0, 0], "dst": [0, 0, 0]}],
            postsynaptic_current_multiplier=1,
        )
        assert "error" in out
        mock_client.create_morphology.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_propagates_morphology_create_failure(self, mock_client):
        mock_client.create_morphology = AsyncMock(return_value={"error": "duplicate"})
        mock_client.update_cortical_mapping = AsyncMock()
        out = await mock_client.build_reflex_mapping(
            src_area_id="s",
            dst_area_id="d",
            morphology_name="m",
            voxel_mappings=[{"src": [0, 0, 0], "dst": [0, 0, 0]}],
            postsynaptic_current_multiplier=1,
        )
        assert out["error"] == "create_morphology_failed"
        mock_client.update_cortical_mapping.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_modulators_max_weight_and_plasticity_eta_pass_through(self, mock_client):
        mock_client.create_morphology = AsyncMock(return_value={"success": True})
        mock_client.get_cortical_mapping = AsyncMock(return_value={"rules": []})
        mock_client.update_cortical_mapping = AsyncMock(return_value={"success": True})
        out = await mock_client.build_reflex_mapping(
            src_area_id="src",
            dst_area_id="dst",
            morphology_name="m",
            voxel_mappings=[{"src": [0, 0, 0], "dst": [0, 0, 0]}],
            postsynaptic_current_multiplier=1,
            plasticity_flag=True,
            plasticity_mode="rstdp",
            eligibility_decay_bursts=10,
            modulators=["joy", "ouch"],
            max_weight=10.0,
            plasticity_eta=0.01,
        )
        r = out["rule"]
        assert r["modulators"] == ["joy", "ouch"]
        assert "reward_source_area" not in r
        assert r["max_weight"] == 10.0
        assert r["plasticity_eta"] == 0.01
        assert mock_client.update_cortical_mapping.await_args.kwargs["mapping_rules"][-1] == r

    @pytest.mark.asyncio
    async def test_ltp_multiplier_rejected_outside_i8(self, mock_client):
        mock_client.create_morphology = AsyncMock(return_value={"success": True})
        out = await mock_client.build_reflex_mapping(
            src_area_id="src",
            dst_area_id="dst",
            morphology_name="m",
            voxel_mappings=[{"src": [0, 0, 0], "dst": [0, 0, 0]}],
            postsynaptic_current_multiplier=1,
            ltp_multiplier=200,
        )
        assert "error" in out
        assert "i8" in out["error"]


class TestConnectivityRuleIntelligence:
    @pytest.mark.asyncio
    async def test_describe_connectivity_rules_includes_core_use_case_metadata(self, mock_client):
        mock_client.list_morphologies_summary = AsyncMock(
            return_value={
                "items": [
                    {
                        "name": "block_to_block",
                        "type": "vectors",
                        "class": "core",
                        "pattern_count": 1,
                        "source": "genome",
                    },
                    {
                        "name": "my_custom_rule",
                        "type": "patterns",
                        "class": "custom",
                        "pattern_count": 1,
                        "source": "genome",
                    },
                ]
            }
        )

        out = await mock_client.describe_connectivity_rules(include_classes=["core"], detail="full")
        assert out["total"] == 1
        assert out["items"][0]["name"] == "block_to_block"
        assert out["items"][0]["use_case"]["requires_same_dimensions"] is True
        assert "one-to-one" in out["items"][0]["use_case"]["intent_tags"]
        assert out["pattern_language"]["rule_shape"]
        assert "propose_connectivity_rule" in out["authoring_note"]

    @pytest.mark.asyncio
    async def test_describe_connectivity_rules_default_is_compact(self, mock_client):
        mock_client.list_morphologies_summary = AsyncMock(
            return_value={
                "items": [
                    {"name": "block_to_block", "type": "vectors", "class": "core"},
                ]
            }
        )
        out = await mock_client.describe_connectivity_rules()
        assert "pattern_language" not in out
        assert "authoring_note" not in out
        assert set(out["items"][0]) == {"name", "class", "description"}
        with_pl = await mock_client.describe_connectivity_rules(include_pattern_language=True)
        assert with_pl["pattern_language"]["rule_shape"]
        bad = await mock_client.describe_connectivity_rules(detail="x")
        assert bad["error"] == "invalid_detail"

    @pytest.mark.asyncio
    async def test_recommend_connectivity_rules_prefers_core_identity_when_dimensions_match(
        self, mock_client
    ):
        mock_client.list_morphologies_summary = AsyncMock(
            return_value={
                "items": [
                    {
                        "name": "all_to_all",
                        "type": "patterns",
                        "class": "core",
                        "pattern_count": 1,
                        "source": "genome",
                    },
                    {
                        "name": "block_to_block",
                        "type": "vectors",
                        "class": "core",
                        "pattern_count": 1,
                        "source": "genome",
                    },
                ]
            }
        )
        mock_client.get_area_parameters = AsyncMock(
            side_effect=[
                {"cortical_dimensions": [2, 2, 1]},
                {"cortical_dimensions": [2, 2, 1]},
            ]
        )

        out = await mock_client.recommend_connectivity_rules(
            src_area="src",
            dst_area="dst",
            intent="one-to-one identity map",
            prefer_core=True,
            limit=3,
        )
        assert out["selected"]["name"] == "block_to_block"
        assert out["selected"]["dimension_fit"] == "compatible"
        assert out["construction"]["reuse"]["morphology_id"] == "block_to_block"

    @pytest.mark.asyncio
    async def test_recommend_connectivity_rules_returns_error_when_no_intent_match(
        self, mock_client
    ):
        mock_client.list_morphologies_summary = AsyncMock(
            return_value={
                "items": [
                    {
                        "name": "all_to_all",
                        "type": "patterns",
                        "class": "core",
                        "pattern_count": 1,
                        "source": "genome",
                    }
                ]
            }
        )
        mock_client.get_area_parameters = AsyncMock(
            side_effect=[
                {"cortical_dimensions": [1, 1, 1]},
                {"cortical_dimensions": [1, 1, 1]},
            ]
        )

        out = await mock_client.recommend_connectivity_rules(
            src_area="src",
            dst_area="dst",
            intent="diagonal gyro transform",
        )
        assert out["error"] == "no_rule_match_for_intent"
        assert "construction" in out
        assert out["pattern_language"]["source_relative"]

    @pytest.mark.asyncio
    async def test_apply_connectivity_rule_appends_existing_mapping(self, mock_client):
        mock_client.list_morphologies_summary = AsyncMock(
            return_value={
                "items": [
                    {
                        "name": "block_to_block",
                        "type": "vectors",
                        "class": "core",
                        "pattern_count": 1,
                        "source": "genome",
                    }
                ]
            }
        )
        mock_client.get_area_parameters = AsyncMock(
            side_effect=[
                {"cortical_dimensions": [1, 1, 1]},
                {"cortical_dimensions": [1, 1, 1]},
            ]
        )
        mock_client.get_cortical_mapping = AsyncMock(
            return_value={
                "rules": [
                    {
                        "morphology_id": "all_to_all",
                        "postSynapticCurrent_multiplier": 1,
                        "plasticity_flag": False,
                    }
                ]
            }
        )
        mock_client.update_cortical_mapping = AsyncMock(return_value={"success": True})

        out = await mock_client.apply_connectivity_rule(
            src_area="src",
            dst_area="dst",
            intent="one-to-one identity",
            postsynaptic_current_multiplier=3,
            replace_existing=False,
        )
        assert out["selected_rule"]["name"] == "block_to_block"
        sent_rules = mock_client.update_cortical_mapping.await_args.kwargs["mapping_rules"]
        assert len(sent_rules) == 2
        assert sent_rules[1]["morphology_id"] == "block_to_block"
        assert sent_rules[1]["postSynapticCurrent_multiplier"] == 3

    @pytest.mark.asyncio
    async def test_create_morphology_rejects_enumerated_offset_dump(self, mock_client):
        patterns = [[[x, 0, z], [x, 0, z + 17]] for x in range(4) for z in range(2)]
        out = await mock_client.create_morphology(
            "babble_sit",
            "patterns",
            {"patterns": patterns},
        )
        assert out["error"] == "invalid_connectivity_rule"
        mock_client._client.post.assert_not_called()

    @pytest.mark.asyncio
    async def test_create_morphology_accepts_compact_pattern(self, mock_client):
        mock_client._client.post.return_value = _ok({"success": True})
        out = await mock_client.create_morphology(
            "babble_sit",
            "patterns",
            {"patterns": [[[382, "*", "*"], ["?", "?", 0]]]},
        )
        assert out.get("success") is True
        mock_client._client.post.assert_called_once()

    @pytest.mark.asyncio
    async def test_update_morphology_rejects_enumerated_source_x_dump(self, mock_client):
        patterns = [[[x, "*", "*"], ["?", "?", 0]] for x in range(10)]
        out = await mock_client.update_morphology(
            "babble_sit",
            "patterns",
            {"patterns": patterns},
        )
        assert out["error"] == "invalid_connectivity_rule"
        mock_client._client.put.assert_not_called()

    @pytest.mark.asyncio
    async def test_build_reflex_accepts_nonzero_z_in_src_and_dst(self, mock_client):
        mock_client.create_morphology = AsyncMock(return_value={"success": True})
        mock_client.get_cortical_mapping = AsyncMock(return_value={"rules": []})
        mock_client.update_cortical_mapping = AsyncMock(return_value={"success": True})
        mock_client.fetch_cortical_area_properties = AsyncMock(
            return_value={"cortical_subtype": "opse", "subunit_id": 0}
        )
        out = await mock_client.build_reflex_mapping(
            src_area_id="src",
            dst_area_id="b3BzZQEAAAA=",
            morphology_name="offset_reflex",
            voxel_mappings=[
                {"src": [3, 0, 2], "dst": [1, 0, 7]},
                {"src": [4, 0, 5], "dst": [1, 0, 11]},
            ],
            postsynaptic_current_multiplier=1,
        )
        assert "error" not in out
        sent = mock_client.create_morphology.await_args.kwargs["morphology_parameters"]
        assert sent["patterns"] == [[[3, 0, 2], [1, 0, 7]], [[4, 0, 5], [1, 0, 11]]]
        assert out["warnings"]

    @pytest.mark.asyncio
    async def test_propose_connectivity_rule_is_local_for_explicit_dims(self, mock_client):
        out = await mock_client.propose_connectivity_rule(
            intent="sit motor",
            dst_area="b3BzZQEAAAA=",
            source_x_channels=[382, 394],
            src_dimensions=[416, 1, 5],
            dst_dimensions=[416, 1, 20],
        )
        assert out["error"] is None
        assert out["custom"]["parameters"]["patterns"][0][1][2] == 0
        mock_client._client.get.assert_not_called()


class TestAutoPolarityProbe:
    @pytest.mark.asyncio
    async def test_infers_direction_from_z_centroid_shift(self, mock_client):
        # Sequence of sensor snapshots: baseline, after col0, after col1.
        snapshots = [
            {"areas": [{"samples": [{"z": 5, "potential": 1.0}]}]},
            {"areas": [{"samples": [{"z": 7, "potential": 1.0}]}]},
            {"areas": [{"samples": [{"z": 3, "potential": 1.0}]}]},
        ]
        mock_client.get_sensor_snapshot_last = AsyncMock(side_effect=snapshots)
        mock_client.stimulate_areas = AsyncMock(return_value={"success": True})

        with patch("asyncio.sleep", new=AsyncMock()):
            out = await mock_client.auto_polarity_probe(
                opu_id="opu",
                sensor_id="sensor",
                columns=[0, 1],
                intensity_z=5,
                repeats=1,
                settle_ms=10,
            )

        assert out["baseline_z_centroid"] == pytest.approx(5.0)
        assert out["inferred_direction_map"]["col_0"] == "positive_z"
        assert out["inferred_direction_map"]["col_1"] == "negative_z"
        assert mock_client.stimulate_areas.await_count == 2

    @pytest.mark.asyncio
    async def test_marks_indeterminate_when_sensor_silent(self, mock_client):
        mock_client.get_sensor_snapshot_last = AsyncMock(
            side_effect=[
                {"areas": []},
                {"areas": []},
            ]
        )
        mock_client.stimulate_areas = AsyncMock(return_value={"success": True})

        with patch("asyncio.sleep", new=AsyncMock()):
            out = await mock_client.auto_polarity_probe(
                opu_id="opu",
                sensor_id="sensor",
                columns=[0],
                repeats=1,
                settle_ms=0,
            )
        assert out["inferred_direction_map"]["col_0"] == "indeterminate"


class TestEmbodimentProxies:
    @pytest.mark.asyncio
    async def test_get_physics_state_calls_introspection_url(self):
        client = FeagiClient()
        with patch("feagi_mcp.feagi_client.httpx.AsyncClient") as ctor:
            inner = AsyncMock()
            inner.get.return_value = _ok({"time": 1.5, "joints": {}})
            ctor.return_value.__aenter__.return_value = inner
            out = await client.embodiment_get_physics_state("http://localhost:9876")
        assert out == {"time": 1.5, "joints": {}}
        inner.get.assert_awaited_once_with("http://localhost:9876/v1/state")

    @pytest.mark.asyncio
    async def test_set_joint_state_posts_payload(self):
        client = FeagiClient()
        with patch("feagi_mcp.feagi_client.httpx.AsyncClient") as ctor:
            inner = AsyncMock()
            inner.post.return_value = _ok({"status": "queued", "request_id": 1})
            ctor.return_value.__aenter__.return_value = inner
            out = await client.embodiment_set_joint_state(
                "http://localhost:9876/",
                joint_qpos={"hinge": 0.3},
                joint_qvel={"slider": 0.0},
            )
        assert out["status"] == "queued"
        post_call = inner.post.await_args
        assert post_call.args[0] == "http://localhost:9876/v1/set_state"
        body = post_call.kwargs["json"]
        assert body == {"joint_qpos": {"hinge": 0.3}, "joint_qvel": {"slider": 0.0}}

    @pytest.mark.asyncio
    async def test_set_joint_state_rejects_empty(self):
        client = FeagiClient()
        out = await client.embodiment_set_joint_state("http://localhost:9876")
        assert "error" in out

    @pytest.mark.asyncio
    async def test_reset_simulation_time_stats_posts(self):
        client = FeagiClient()
        with patch("feagi_mcp.feagi_client.httpx.AsyncClient") as ctor:
            inner = AsyncMock()
            inner.post.return_value = _ok(
                {
                    "status": "ok",
                    "mujoco_simulation_time_max_session_s": 0.0,
                    "mujoco_simulation_time_s": 1.23,
                }
            )
            ctor.return_value.__aenter__.return_value = inner
            out = await client.embodiment_reset_simulation_time_stats("http://localhost:9876/")
        assert out["status"] == "ok"
        inner.post.assert_awaited_once_with(
            "http://localhost:9876/v1/reset_simulation_time_stats", json={}
        )


class TestStanceRelative:
    """Neutral fixture: 20-bin channel, joint range +-90, z=0 is the maximum."""

    ARGS = {
        "src_axis": "z",
        "src_bins": 11,
        "src_fixed": [2, 0, 0],
        "channels": [{"channel": 3, "reference": 0.0}],
        "coding": servo_coding(20),
        "joint_range": [-90.0, 90.0],
    }

    @staticmethod
    def _z_by_bin(out):
        return {r["src"][2]: r["dst"][2] for r in out["voxel_mappings"]}

    def test_conversion_follows_opu_direction(self):
        from feagi_mcp.stance_mapping import range_fraction

        coding = servo_coding(20)
        assert coding.bin_for_fraction(range_fraction(90, -90, 90)) == 0
        assert coding.bin_for_fraction(range_fraction(-90, -90, 90)) == 19
        with pytest.raises(ValueError, match="greater than range min"):
            range_fraction(1.0, 5.0, 5.0)

    def test_positive_gain_moves_toward_lower_z(self):
        from feagi_mcp.stance_mapping import compile_stance_offset_rows

        out = compile_stance_offset_rows(gain=10.0, **self.ARGS)
        z = self._z_by_bin(out)
        assert out["stance"][0]["stance_dst"] == [3, 0, 10]
        assert 5 not in z  # center bin: zero offset, left to the stance command
        assert z[10] < 10 < z[0]

    def test_sign_flip_mirrors(self):
        from feagi_mcp.stance_mapping import compile_stance_offset_rows

        pos = self._z_by_bin(compile_stance_offset_rows(gain=10.0, **self.ARGS))
        neg = self._z_by_bin(compile_stance_offset_rows(gain=-10.0, **self.ARGS))
        assert all(abs((pos[i] - 10) + (neg[i] - 10)) <= 1 for i in pos)
        assert neg[10] > 10 > neg[0]

    def test_deadband_maps_nothing(self):
        from feagi_mcp.stance_mapping import compile_stance_offset_rows

        out = compile_stance_offset_rows(gain=10.0, deadband=2, **self.ARGS)
        assert sorted(self._z_by_bin(out)) == [0, 1, 2, 8, 9, 10] or 5 not in self._z_by_bin(out)
        assert not {3, 4, 5, 6, 7} & set(self._z_by_bin(out))
        assert all(t["dst_z"] is None for t in out["table"] if 3 <= t["src_bin"] <= 7)

    def test_max_offset_clamps(self):
        from feagi_mcp.stance_mapping import compile_stance_offset_rows

        out = compile_stance_offset_rows(gain=10.0, max_offset=20.0, **self.ARGS)
        offsets = [t["offset"] for t in out["table"] if t.get("offset") is not None]
        assert max(offsets) == 20.0 and min(offsets) == -20.0

    def test_mean_compensation_with_one_stance_voxel(self):
        from feagi_mcp.stance_mapping import compile_stance_offset_rows

        out = compile_stance_offset_rows(gain=2.0, n_stance_voxels=1, **self.ARGS)
        row = next(t for t in out["table"] if t["src_bin"] == 7)
        # bin 7 offset +4 -> target between z=10 and z=9; mean of stance and reflex matches
        assert abs((10 + row["dst_z"]) / 2 - 9.5) <= 1.0

    def test_coactive_z_compensates_against_other_rest_voxel(self):
        from feagi_mcp.stance_mapping import compile_stance_offset_rows

        # depth 80 over range 0..79 (1 unit per z, z=0 is the maximum): reference 19 -> z_ref 60;
        # gain -6 on bin 1 (center 0) -> value 13 -> z_t 66.
        args = {
            "src_axis": "z",
            "src_bins": 2,
            "src_fixed": [0, 0, 0],
            "channels": [{"channel": 0, "reference": 19.0}],
            "coding": servo_coding(80),
            "joint_range": [0.0, 79.0],
            "src_center": 0.0,
        }
        out = compile_stance_offset_rows(gain=-6.0, coactive_z=59, **args)
        assert out["stance"][0]["stance_dst"] == [0, 0, 60]
        row = next(t for t in out["table"] if t["src_bin"] == 1)
        assert row["dst_z"] == 2 * 66 - 59 == 73
        assert row["target_value"] == pytest.approx(79.0 - 66, abs=1e-4)  # mean z 66
        assert not out["warnings"]
        # a per-channel mapping (dict or JSON string) gives the same rows
        by_dict = compile_stance_offset_rows(gain=-6.0, coactive_z={0: 59}, **args)
        by_json = compile_stance_offset_rows(gain=-6.0, coactive_z='{"0": 59}', **args)
        assert by_dict["voxel_mappings"] == out["voxel_mappings"] == by_json["voxel_mappings"]

    def test_coactive_z_clamps_with_warning(self):
        from feagi_mcp.stance_mapping import compile_stance_offset_rows

        args = dict(self.ARGS)
        # z_ref 10, coactive 0, gain -10: bin 10 (offset -50) targets z_t 15 -> 2*15-0 = 30 > 19
        out = compile_stance_offset_rows(gain=-10.0, coactive_z=0, **args)
        row = next(t for t in out["table"] if t["src_bin"] == 10)
        assert row["dst_z"] == 19
        assert any("coactive voxel z=0" in w and "clamped" in w for w in out["warnings"])

    def test_coactive_z_with_n_stance_voxels_rejected(self):
        from feagi_mcp.stance_mapping import compile_stance_offset_rows

        with pytest.raises(ValueError, match="not both"):
            compile_stance_offset_rows(gain=10.0, n_stance_voxels=1, coactive_z=9, **self.ARGS)

    def test_per_channel_overrides_win(self):
        from feagi_mcp.stance_mapping import compile_stance_offset_rows

        args = dict(self.ARGS)
        args["channels"] = [
            {"channel": 1, "reference": 0.0},
            {"channel": 2, "reference": 0.0, "gain": 20.0, "max_offset": 30.0, "deadband": 1},
        ]
        out = compile_stance_offset_rows(gain=10.0, **args)
        by_ch = {}
        for t in out["table"]:
            by_ch.setdefault(t["channel"], []).append(t)
        assert max(t["offset"] for t in by_ch[1] if t.get("offset") is not None) == 50.0
        assert max(t["offset"] for t in by_ch[2] if t.get("offset") is not None) == 30.0
        assert [t["src_bin"] for t in by_ch[2] if t["dst_z"] is None] == [4, 5, 6]
        assert [t["src_bin"] for t in by_ch[1] if t["dst_z"] is None] == [5]

    def test_unknown_channel_key_rejected(self):
        from feagi_mcp.stance_mapping import compile_stance_offset_rows

        args = dict(self.ARGS)
        args["channels"] = [{"channel": 1, "reference": 0.0, "gian": 5.0}]
        with pytest.raises(ValueError, match="gian"):
            compile_stance_offset_rows(gain=10.0, **args)

    def test_sub_bin_gain_warns(self):
        from feagi_mcp.stance_mapping import compile_stance_offset_rows

        args = dict(self.ARGS)
        args["channels"] = [{"channel": 1, "reference": 0.0, "gain": 2.0}]
        out = compile_stance_offset_rows(gain=10.0, **args)
        assert any("smaller than one dst z bin" in w for w in out["warnings"])
        assert not compile_stance_offset_rows(gain=10.0, **self.ARGS)["warnings"]

    @pytest.mark.asyncio
    async def test_dry_run_does_not_write_and_live_calls_build(self):
        fake = FakeFeagi()
        fake.areas = [
            opu_area(cortical_dimensions=[4, 1, 20], cortical_dimensions_per_device=[1, 1, 20])
        ]
        fake.add_agent("agent-a", registration())
        client = fake.client()
        client.build_reflex_mapping = AsyncMock(return_value={"ok": True})
        kw = dict(
            src_area_id="s",
            dst_area_id=OPU_ID,
            morphology_name="m",
            gain=10.0,
            dst_depth=20,
            joint_range=[-90.0, 90.0],
            **{k: v for k, v in self.ARGS.items() if k not in ("coding", "joint_range")},
        )
        dry = await client.build_stance_relative_mapping(**kw)
        assert dry["dry_run"] and "table_text" in dry and dry["dst_depth"] == 20
        client.build_reflex_mapping.assert_not_awaited()
        live = await client.build_stance_relative_mapping(dry_run=False, **kw)
        assert live["build"] == {"ok": True}
        sent = client.build_reflex_mapping.await_args.kwargs["voxel_mappings"]
        assert sent == live["voxel_mappings"]
        # the rows are the ones the compiler gives for the registered coding
        assert sent == compile_rows(gain=10.0, **self.ARGS)["voxel_mappings"]
        bad_depth = await client.build_stance_relative_mapping(**{**kw, "dst_depth": 21})
        assert (
            bad_depth["error"] == "invalid_stance_mapping" and "z depth 20" in bad_depth["message"]
        )
        await client.close()

    @pytest.mark.asyncio
    async def test_stance_builder_needs_a_registered_driving_agent(self):
        fake = FakeFeagi()
        fake.areas = [
            opu_area(cortical_dimensions=[4, 1, 20], cortical_dimensions_per_device=[1, 1, 20])
        ]
        client = fake.client()
        kw = {k: v for k, v in self.ARGS.items() if k != "coding"}
        out = await client.build_stance_relative_mapping(
            src_area_id="s", dst_area_id=OPU_ID, morphology_name="m", gain=10.0, **kw
        )
        assert out["error"] == "invalid_stance_mapping"
        assert "no registered agent drives" in out["message"]
        missing = await client.build_stance_relative_mapping(
            src_area_id="s", dst_area_id="ZZZZZZZZZZZ=", morphology_name="m", gain=10.0, **kw
        )
        assert "not found" in missing["message"]
        await client.close()
