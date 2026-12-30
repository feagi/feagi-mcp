"""Test new MCP tools for agent introspection and genome editing."""

import json
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from feagi_mcp.feagi_client import FeagiClient, collect_device_registrations


@pytest.fixture
def mock_client():
    """Create a FeagiClient with mocked HTTP client."""
    client = FeagiClient()
    client._client = AsyncMock()
    return client


class TestAgentIntrospection:
    """Test agent introspection tools."""

    @pytest.mark.asyncio
    async def test_get_agent_properties(self, mock_client):
        """Test fetching agent properties."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "test_agent_id": {
                "agent_name": "MuJoCo_Spot",
                "capabilities": {"motor": True},
            }
        }
        mock_client._client.get.return_value = mock_response

        result = await mock_client.get_agent_properties("test_agent_id")

        assert result["agent_name"] == "MuJoCo_Spot"
        assert "capabilities" in result

    @pytest.mark.asyncio
    async def test_get_agent_device_registrations(self, mock_client):
        """Test fetching device registrations."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "test_agent_id": {
                "agent_name": "MuJoCo_Spot",
                "capabilities": {
                    "motor": True,
                    "device_registrations": {
                        "output_units_and_decoder_properties": {
                            "PositionalServo": [
                                [
                                    {
                                        "cortical_unit_index": 0,
                                        "device_grouping": [
                                            {
                                                "device_properties": {
                                                    "joint_name": {
                                                        "type": "String",
                                                        "value": "fl_hx",
                                                    }
                                                }
                                            }
                                        ],
                                    }
                                ]
                            ]
                        }
                    },
                },
            }
        }
        mock_client._client.get.return_value = mock_response

        result = await mock_client.get_agent_device_registrations("test_agent_id")

        assert "device_registrations" in result
        assert "output_units_and_decoder_properties" in result["device_registrations"]

    @pytest.mark.asyncio
    async def test_get_agent_device_registrations_falls_back_to_capabilities_level(
        self, mock_client
    ):
        """Top-level capability registrations are normalized into device_registrations."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "test_agent_id": {
                "agent_name": "Lite6",
                "capabilities": {
                    "motor": True,
                    "device_registrations": {},
                    "output_units_and_decoder_properties": {
                        "SpatialPointer": [[[{"cortical_unit_index": 1}, {}]]]
                    },
                },
            }
        }
        mock_client._client.get.return_value = mock_response

        result = await mock_client.get_agent_device_registrations("test_agent_id")

        dev_reg = result["device_registrations"]
        assert "output_units_and_decoder_properties" in dev_reg

    @pytest.mark.asyncio
    async def test_get_agent_device_registrations_reads_sibling_field(self, mock_client):
        """Live FEAGI puts device_registrations beside capabilities, not inside it."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "myo_agent": {
                "agent_name": "myosuite_scene_muscl",
                "capabilities": {
                    "motor": True,
                    "sensory": True,
                },
                "device_registrations": {
                    "output_units_and_decoder_properties": {"PositionalServo": []},
                    "input_units_and_encoder_properties": {},
                    "feedbacks": [],
                },
            }
        }
        mock_client._client.get.return_value = mock_response

        result = await mock_client.get_agent_device_registrations("myo_agent")

        dev_reg = result["device_registrations"]
        assert "output_units_and_decoder_properties" in dev_reg
        assert "PositionalServo" in dev_reg["output_units_and_decoder_properties"]


def test_collect_device_registrations_prefers_sibling_map() -> None:
    """Sibling registrations win over empty nested capability maps."""
    collected = collect_device_registrations(
        {
            "capabilities": {"device_registrations": {}, "motor": True},
            "device_registrations": {
                "output_units_and_decoder_properties": {"PositionalServo": []}
            },
        }
    )
    assert collected["output_units_and_decoder_properties"] == {"PositionalServo": []}


class TestVersionInfo:
    """Test FEAGI version info retrieval."""

    @pytest.mark.asyncio
    async def test_get_version_info_success(self, mock_client):
        """Fetches version payload from /v1/system/versions."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "feagi_core": "2.0.0",
            "rust": "1.79.0",
            "build_timestamp": "2026-08-12T15:00:00Z",
        }
        mock_client._client.get.return_value = mock_response

        result = await mock_client.get_version_info()

        assert result["feagi_core"] == "2.0.0"
        assert result["rust"] == "1.79.0"

    @pytest.mark.asyncio
    async def test_get_version_info_http_error(self, mock_client):
        """Surfaces HTTP failures from /v1/system/versions."""
        mock_response = MagicMock()
        mock_response.status_code = 404
        mock_response.text = "not found"
        mock_client._client.get.return_value = mock_response

        result = await mock_client.get_version_info()

        assert result["error"] == "HTTP 404"
        assert "message" in result


class TestMemoryAreaRuntimeConfigTool:
    """Runtime memory lifecycle config tool (single-source diagnostic payload)."""

    @pytest.fixture(autouse=True)
    def _wiring_and_health(self, monkeypatch):
        """Stub the mapping table and health_check; tests override per case."""
        from feagi_mcp import server

        self.mapping_items = [{"src": "upstream", "dst": "mem_id", "morphology": "episodic_memory"}]
        self.memory_area_stats: dict[str, Any] = {}

        async def fake_summary(**kwargs):
            assert kwargs["dst_filter"] == "mem_id"
            return {"items": self.mapping_items}

        async def fake_health():
            return {"status": "ok", "memory_area_stats": self.memory_area_stats}

        monkeypatch.setattr(server.feagi, "get_connectivity_summary", fake_summary)
        monkeypatch.setattr(server.feagi, "health_check", fake_health)

    @pytest.mark.asyncio
    async def test_reports_upstream_totals_and_findings(self, monkeypatch):
        """Scan-only wiring and full churn both surface as findings with totals."""
        server = self._patch_memory_endpoints(monkeypatch, {}, None)
        self.mapping_items = [{"src": "field", "dst": "mem_id", "morphology": "episodic_scan"}]
        self.memory_area_stats = {
            "mem_id": {"created_total": 9, "deleted_total": 9, "neuron_count": 0}
        }
        result = await server.get_memory_area_runtime_config("mem_id")
        assert result["episodic_upstream"] == []
        assert result["scan_sources"] == ["field"]
        assert result["lifecycle_totals"]["created_total"] == 9
        assert result["lifecycle_totals"]["deleted_total"] == 9
        assert [f["code"] for f in result["findings"]] == [
            "memory_no_episodic_upstream",
            "memory_neurons_expire_unmatched",
        ]

    @pytest.mark.asyncio
    async def test_interval_over_foreground_budget_rejected_before_sleep(self, monkeypatch):
        from feagi_mcp import server

        patched = self._patch_memory_endpoints(monkeypatch, {}, None)
        slept = []

        async def fake_sleep(s):
            slept.append(s)

        monkeypatch.setattr(server.asyncio, "sleep", fake_sleep)
        over = await patched.get_memory_area_runtime_config(
            "mem_id", interval_s=server.FOREGROUND_BUDGET_S + 1
        )
        assert "lifecycle_totals" in over["error"]
        assert f"{server.FOREGROUND_BUDGET_S:g}" in over["error"]
        assert slept == []
        ok = await patched.get_memory_area_runtime_config(
            "mem_id", interval_s=server.FOREGROUND_BUDGET_S
        )
        assert slept == [server.FOREGROUND_BUDGET_S] and "error" not in ok

    @pytest.mark.asyncio
    async def test_interval_returns_rematch_rate_over_two_samples(self, monkeypatch):
        """Two health samples interval_s apart give the re-match rate and its deltas."""
        from feagi_mcp import server

        patched = self._patch_memory_endpoints(monkeypatch, {}, None)
        samples = [
            {"created_total": 4, "reactivated_total": 10},  # tool's initial read
            {"created_total": 5, "reactivated_total": 13},  # after the wait
        ]

        async def fake_health():
            stats = samples.pop(0) if len(samples) > 1 else samples[0]
            return {"status": "ok", "memory_area_stats": {"mem_id": dict(stats)}}

        monkeypatch.setattr(server.feagi, "health_check", fake_health)
        result = await patched.get_memory_area_runtime_config("mem_id", interval_s=0.001)
        assert result["lifecycle_totals"]["reactivated_total"] == 10
        assert result["rematch"]["rate"] == 0.75  # 3 / (3 + 1)
        assert result["rematch"]["delta_reactivated"] == 3
        assert result["rematch"]["delta_created"] == 1
        bad = await patched.get_memory_area_runtime_config("mem_id", interval_s=0)
        assert bad["error"]
        plain = await patched.get_memory_area_runtime_config("mem_id")
        assert plain["rematch"] is None

    @pytest.mark.asyncio
    async def test_capture_fields_pass_through_and_null_on_older_feagi(self, monkeypatch):
        """Capture fields come from the memory endpoint; absent ones are null, never errors."""
        server = self._patch_memory_endpoints(monkeypatch, {}, None)
        older = await server.get_memory_area_runtime_config("mem_id")
        assert older["capture"] == {
            "recording": None,
            "episode_neuron_count": None,
            "replay_blocked_by_lockout": None,
            "replay_blocked_by_recording": None,
        }

        async def fake_bv_operation(_operation_id: str, **_kwargs):
            return {
                "short_term_neuron_count": 0,
                "long_term_neuron_count": 0,
                "total_memory_neuron_ids": 0,
                "memory_parameters": {},
                "recording": True,
                "episode_neuron_count": 7,
                "replay_blocked_by_lockout": 2,
                "replay_blocked_by_recording": 5,
            }

        monkeypatch.setattr(server.feagi, "brain_visualizer_operation", fake_bv_operation)
        result = await server.get_memory_area_runtime_config("mem_id")
        assert result["capture"] == {
            "recording": True,
            "episode_neuron_count": 7,
            "replay_blocked_by_lockout": 2,
            "replay_blocked_by_recording": 5,
        }

    @pytest.mark.asyncio
    async def test_healthy_wiring_has_no_findings(self, monkeypatch):
        """An episodic_memory source and no stats yield no findings and unknown totals."""
        server = self._patch_memory_endpoints(monkeypatch, {}, None)
        result = await server.get_memory_area_runtime_config("mem_id")
        assert result["episodic_upstream"] == ["upstream"]
        assert result["lifecycle_totals"]["created_total"] is None
        assert result["lifecycle_totals"]["deleted_total"] is None
        assert result["findings"] == []

    @pytest.mark.asyncio
    async def test_formation_suppressed_total_and_finding(self, monkeypatch):
        """A memory.formation subscriber with suppressed creations gets an info finding."""
        server = self._patch_memory_endpoints(monkeypatch, {}, None)

        async def fake_props(_cortical_id: str):
            return {
                "cortical_id": "mem_id",
                "cortical_type": "memory",
                "properties": {"modulators": ["no_new_memory"]},
            }

        async def fake_modulators():
            return {"no_new_memory": {"type": "memory.formation"}}

        monkeypatch.setattr(server.feagi, "fetch_cortical_area_properties", fake_props)
        monkeypatch.setattr(server.feagi, "list_modulators", fake_modulators)
        self.memory_area_stats = {
            "mem_id": {
                "created_total": 4,
                "deleted_total": 0,
                "neuron_count": 4,
                "formation_suppressed_total": 7,
            }
        }
        result = await server.get_memory_area_runtime_config("mem_id")
        assert result["lifecycle_totals"]["formation_suppressed_total"] == 7
        assert result["lifecycle_totals"]["creation_failed_total"] is None
        assert [f["code"] for f in result["findings"]] == ["memory_formation_suppressed"]

        # Not subscribed: counter is reported, no finding. Older FEAGI: null, no error.
        async def other_modulators():
            return {"no_new_memory": {"type": "neuro.leak"}}

        monkeypatch.setattr(server.feagi, "list_modulators", other_modulators)
        result = await server.get_memory_area_runtime_config("mem_id")
        assert result["findings"] == []
        self.memory_area_stats = {"mem_id": {"created_total": 1, "neuron_count": 1}}
        result = await server.get_memory_area_runtime_config("mem_id")
        assert result["lifecycle_totals"]["formation_suppressed_total"] is None
        assert result["findings"] == []

    @pytest.mark.asyncio
    async def test_mapping_table_error_is_returned(self, monkeypatch):
        """A failed mapping read is reported, not treated as an empty upstream list."""
        server = self._patch_memory_endpoints(monkeypatch, {}, None)

        async def failing_summary(**_kwargs):
            return {"error": "boom"}

        monkeypatch.setattr(server.feagi, "get_connectivity_summary", failing_summary)
        result = await server.get_memory_area_runtime_config("mem_id")
        assert result["error"] == "mapping_table_unavailable"

    @pytest.mark.asyncio
    async def test_prefers_runtime_memory_parameters(self, monkeypatch):
        """Runtime memory params should win when both endpoints provide values."""
        from feagi_mcp import server

        async def fake_props(_cortical_id: str):
            return {
                "cortical_id": "mem_id",
                "cortical_name": "mem_a",
                "cortical_idx": 9,
                "cortical_type": "memory",
                "properties": {"is_mem_type": True},
                "neuron_init_lifespan": 1,
                "neuron_lifespan_growth_rate": 1.0,
                "neuron_longterm_mem_threshold": 10,
            }

        async def fake_bv_operation(_operation_id: str, **_kwargs):
            return {
                "cortical_id": "mem_id",
                "cortical_name": "mem_a",
                "cortical_idx": 9,
                "short_term_neuron_count": 2,
                "long_term_neuron_count": 3,
                "total_memory_neuron_ids": 5,
                "memory_parameters": {
                    "init_lifespan": 9,
                    "lifespan_growth_rate": 2.0,
                    "longterm_mem_threshold": 100,
                },
            }

        monkeypatch.setattr(server.feagi, "fetch_cortical_area_properties", fake_props)
        monkeypatch.setattr(server.feagi, "brain_visualizer_operation", fake_bv_operation)

        result = await server.get_memory_area_runtime_config("mem_id")
        lifecycle = result["effective_lifecycle"]

        assert lifecycle["init_lifespan"]["value"] == 9
        assert lifecycle["init_lifespan"]["source"] == "runtime_memory_parameters"
        assert lifecycle["lifespan_growth_rate"]["value"] == 2.0
        assert lifecycle["longterm_mem_threshold"]["value"] == 100
        assert result["consistency"]["st_plus_lt_matches_total"] is True
        assert sorted(result["consistency"]["lifecycle_param_mismatches"]) == [
            "init_lifespan",
            "lifespan_growth_rate",
            "longterm_mem_threshold",
        ]

    @pytest.mark.asyncio
    async def test_falls_back_to_cortical_properties_when_runtime_zero(self, monkeypatch):
        """Zero runtime lifecycle values should fall back to cortical properties."""
        from feagi_mcp import server

        async def fake_props(_cortical_id: str):
            return {
                "cortical_id": "mem_id",
                "cortical_name": "mem_b",
                "cortical_idx": 11,
                "cortical_type": "memory",
                "properties": {"is_mem_type": True},
                "neuron_init_lifespan": 7,
                "neuron_lifespan_growth_rate": 1.5,
                "neuron_longterm_mem_threshold": 70,
            }

        async def fake_bv_operation(_operation_id: str, **_kwargs):
            return {
                "short_term_neuron_count": 0,
                "long_term_neuron_count": 4,
                "total_memory_neuron_ids": 4,
                "memory_parameters": {
                    "init_lifespan": 0,
                    "lifespan_growth_rate": 0.0,
                    "longterm_mem_threshold": 0,
                },
            }

        monkeypatch.setattr(server.feagi, "fetch_cortical_area_properties", fake_props)
        monkeypatch.setattr(server.feagi, "brain_visualizer_operation", fake_bv_operation)

        result = await server.get_memory_area_runtime_config("mem_id")
        lifecycle = result["effective_lifecycle"]

        assert lifecycle["init_lifespan"]["value"] == 7
        assert lifecycle["init_lifespan"]["source"] == "cortical_properties"
        assert lifecycle["lifespan_growth_rate"]["value"] == 1.5
        assert lifecycle["longterm_mem_threshold"]["value"] == 70

    @pytest.mark.asyncio
    async def test_reports_cap_eviction_pool_and_findings(self, monkeypatch):
        """New cap/eviction fields, counters and pool block surface with sources and findings."""
        from feagi_mcp import server

        async def fake_props(_cortical_id: str):
            return {"cortical_id": "mem_id", "cortical_type": "memory", "properties": {}}

        async def fake_bv_operation(_operation_id: str, **_kwargs):
            return {
                "short_term_neuron_count": 0,
                "long_term_neuron_count": 0,
                "total_memory_neuron_ids": 0,
                "memory_parameters": {"memory_neuron_cap": 0, "ltm_eviction": "LRU"},
                "memory_pool": {"pool_capacity": 100, "pool_in_use": 95, "pool_ltm": 60},
            }

        monkeypatch.setattr(server.feagi, "fetch_cortical_area_properties", fake_props)
        monkeypatch.setattr(server.feagi, "brain_visualizer_operation", fake_bv_operation)

        async def fake_summary(**_kwargs):
            return {"items": [{"src": "u", "dst": "mem_id", "morphology": "episodic_memory"}]}

        async def fake_health():
            return {
                "memory_area_stats": {
                    "mem_id": {
                        "created_total": 3,
                        "deleted_total": 1,
                        "neuron_count": 2,
                        "evicted_total": 2,
                        "creation_failed_total": 4,
                    }
                }
            }

        monkeypatch.setattr(server.feagi, "get_connectivity_summary", fake_summary)
        monkeypatch.setattr(server.feagi, "health_check", fake_health)

        result = await server.get_memory_area_runtime_config("mem_id")
        lifecycle = result["effective_lifecycle"]
        assert lifecycle["memory_neuron_cap"] == {
            "value": 0,
            "source": "runtime_memory_parameters",
        }
        assert lifecycle["ltm_eviction"] == {
            "value": "lru",
            "source": "runtime_memory_parameters",
        }
        assert result["lifecycle_totals"]["evicted_total"] == 2
        assert result["lifecycle_totals"]["creation_failed_total"] == 4
        assert result["memory_pool"]["pool_in_use"] == 95
        assert [f["code"] for f in result["findings"]] == [
            "memory_pool_nearly_full",
            "memory_creation_failed",
        ]

    @pytest.mark.asyncio
    async def test_older_feagi_without_new_fields_reports_null(self, monkeypatch):
        """No cap/eviction/pool/counters: nulls and no error."""
        server = self._patch_memory_endpoints(monkeypatch, {}, None)
        result = await server.get_memory_area_runtime_config("mem_id")
        lifecycle = result["effective_lifecycle"]
        assert lifecycle["memory_neuron_cap"] == {"value": None, "source": "missing"}
        assert lifecycle["ltm_eviction"] == {"value": None, "source": "missing"}
        assert result["lifecycle_totals"]["evicted_total"] is None
        assert result["lifecycle_totals"]["creation_failed_total"] is None
        assert result["memory_pool"]["pool_capacity"] is None
        assert result["findings"] == []

    @staticmethod
    def _patch_memory_endpoints(monkeypatch, memory_parameters, effective_mp_mode):
        from feagi_mcp import server

        async def fake_props(_cortical_id: str):
            return {"cortical_id": "mem_id", "cortical_type": "memory", "properties": {}}

        async def fake_bv_operation(_operation_id: str, **_kwargs):
            return {
                "short_term_neuron_count": 0,
                "long_term_neuron_count": 0,
                "total_memory_neuron_ids": 0,
                "memory_parameters": memory_parameters,
                "effective_mp_mode": effective_mp_mode,
            }

        monkeypatch.setattr(server.feagi, "fetch_cortical_area_properties", fake_props)
        monkeypatch.setattr(server.feagi, "brain_visualizer_operation", fake_bv_operation)
        return server

    @pytest.mark.asyncio
    async def test_mp_encoding_reports_active_differential(self, monkeypatch):
        """An active change mode reports its own quantization and disables replay."""
        server = self._patch_memory_endpoints(
            monkeypatch,
            {
                "temporal_depth": 2,
                "mp_learning_enabled": False,
                "mp_change_mode": "mp_differential",
                "mp_delta_quantization": 0.5,
                "mp_ratio_quantization": 20.0,
            },
            "mp_differential",
        )
        enc = (await server.get_memory_area_runtime_config("mem_id"))["mp_encoding"]
        assert enc["configured_mode"] == "mp_differential"
        assert enc["effective_mode"] == "mp_differential"
        assert enc["auto_disabled"] is False
        assert enc["replay_enabled"] is False
        assert enc["quantization"] == {"mp_delta_quantization": 0.5}

    @pytest.mark.asyncio
    async def test_mp_encoding_flags_auto_disable_at_depth_one(self, monkeypatch):
        """A change mode FEAGI dropped for temporal_depth < 2 is flagged, not hidden."""
        server = self._patch_memory_endpoints(
            monkeypatch,
            {
                "temporal_depth": 1,
                "mp_learning_enabled": False,
                "mp_change_mode": "mp_ratio",
                "mp_ratio_quantization": 20.0,
            },
            "pattern_only",
        )
        enc = (await server.get_memory_area_runtime_config("mem_id"))["mp_encoding"]
        assert enc["configured_mode"] == "mp_ratio"
        assert enc["effective_mode"] == "pattern_only"
        assert enc["auto_disabled"] is True
        assert enc["replay_enabled"] is True
        assert enc["temporal_depth"] == 1

    @pytest.mark.asyncio
    async def test_mp_encoding_maps_learning_and_none(self, monkeypatch):
        """MP learning and plain pattern mode use FEAGI's effective vocabulary."""
        server = self._patch_memory_endpoints(
            monkeypatch,
            {"mp_learning_enabled": True, "mp_change_mode": "none"},
            "mp_learning",
        )
        enc = (await server.get_memory_area_runtime_config("mem_id"))["mp_encoding"]
        assert enc["configured_mode"] == "mp_learning"
        assert enc["quantization"] == {}
        assert enc["replay_enabled"] is True

        server = self._patch_memory_endpoints(
            monkeypatch,
            {"mp_learning_enabled": False, "mp_change_mode": "none"},
            "pattern_only",
        )
        enc = (await server.get_memory_area_runtime_config("mem_id"))["mp_encoding"]
        assert enc["configured_mode"] == "pattern_only"
        assert enc["auto_disabled"] is False

    @pytest.mark.asyncio
    async def test_mp_encoding_unknown_when_feagi_omits_fields(self, monkeypatch):
        """Older FEAGI builds without the fields yield None rather than a guessed mode."""
        server = self._patch_memory_endpoints(monkeypatch, {}, None)
        enc = (await server.get_memory_area_runtime_config("mem_id"))["mp_encoding"]
        assert enc["configured_mode"] is None
        assert enc["effective_mode"] is None
        assert enc["replay_enabled"] is None
        assert enc["auto_disabled"] is False


class TestSetMemoryMpEncoding:
    """One-call MP encoding setter: local validation, both keys sent, effective mode verified."""

    @staticmethod
    def _patch(monkeypatch, effective_mp_mode, memory_parameters, put_result=None):
        from feagi_mcp import server

        calls: dict[str, Any] = {"put": [], "get": 0}

        async def fake_update(cortical_id: str, updates: dict):
            calls["put"].append((cortical_id, updates))
            return put_result if put_result is not None else {"success": True}

        async def fake_bv_operation(_operation_id: str, **_kwargs):
            calls["get"] += 1
            return {
                "memory_parameters": memory_parameters,
                "effective_mp_mode": effective_mp_mode,
            }

        monkeypatch.setattr(server.feagi, "update_cortical_area", fake_update)
        monkeypatch.setattr(server.feagi, "brain_visualizer_operation", fake_bv_operation)
        return server, calls

    @pytest.mark.parametrize(
        ("mode", "learning", "change"),
        [
            ("none", False, "none"),
            ("mp_learning", True, "none"),
            ("mp_differential", False, "mp_differential"),
            ("mp_ratio", False, "mp_ratio"),
        ],
    )
    def test_payload_always_sets_both_keys(self, mode, learning, change):
        from feagi_mcp.server import _mp_encoding_updates

        assert _mp_encoding_updates(mode, None, None) == {
            "mp_learning_enabled": learning,
            "mp_change_mode": change,
        }

    @pytest.mark.parametrize(
        ("mode", "delta", "ratio", "error"),
        [
            ("mp_diff", None, None, "invalid_mode"),
            ("mp_ratio", 1.0, None, "quantization_not_for_mode"),
            ("none", None, 20.0, "quantization_not_for_mode"),
            ("mp_differential", 0.0, None, "invalid_quantization"),
            ("mp_differential", float("nan"), None, "invalid_quantization"),
            ("mp_ratio", None, True, "invalid_quantization"),
        ],
    )
    @pytest.mark.asyncio
    async def test_invalid_input_is_rejected_without_http(
        self, monkeypatch, mode, delta, ratio, error
    ):
        server, calls = self._patch(monkeypatch, None, {})
        result = await server.set_memory_mp_encoding("mem_id", mode, delta, ratio)
        assert result["error"] == error
        assert calls == {"put": [], "get": 0}

    @pytest.mark.asyncio
    async def test_applies_and_reports_effective_mode(self, monkeypatch):
        server, calls = self._patch(
            monkeypatch,
            "mp_ratio",
            {
                "temporal_depth": 3,
                "mp_learning_enabled": False,
                "mp_change_mode": "mp_ratio",
                "mp_ratio_quantization": 10.0,
            },
        )
        result = await server.set_memory_mp_encoding("mem_id", "mp_ratio", ratio_quantization=10)
        assert calls["put"] == [
            (
                "mem_id",
                {
                    "mp_learning_enabled": False,
                    "mp_change_mode": "mp_ratio",
                    "mp_ratio_quantization": 10.0,
                },
            )
        ]
        assert calls["get"] == 1
        assert result["success"] is True
        assert result["mp_encoding"]["effective_mode"] == "mp_ratio"
        assert result["mp_encoding"]["quantization"] == {"mp_ratio_quantization": 10.0}
        assert "warning" not in result

    @pytest.mark.asyncio
    async def test_warns_when_feagi_auto_disables(self, monkeypatch):
        server, _calls = self._patch(
            monkeypatch,
            "pattern_only",
            {
                "temporal_depth": 1,
                "mp_learning_enabled": False,
                "mp_change_mode": "mp_differential",
            },
        )
        result = await server.set_memory_mp_encoding("mem_id", "mp_differential")
        assert result["mp_encoding"]["auto_disabled"] is True
        assert "temporal_depth is 1" in result["warning"]

    @pytest.mark.asyncio
    async def test_update_failure_skips_verification(self, monkeypatch):
        server, calls = self._patch(
            monkeypatch, None, {}, put_result={"error": "HTTP 400", "message": "mutually exclusive"}
        )
        result = await server.set_memory_mp_encoding("mem_id", "mp_learning")
        assert result["error"] == "update_failed"
        assert result["details"]["message"] == "mutually exclusive"
        assert calls["get"] == 0


class TestAgentJointMap:
    """Joint-map extraction from legacy and current registration payloads."""

    @pytest.mark.asyncio
    async def test_get_agent_joint_map_parses_decoder_properties_shape(self, mock_client):
        """Extract joints from output_units_and_decoder_properties payloads."""
        mock_client.get_agent_device_registrations = AsyncMock(
            return_value={
                "agent_id": "agent_a",
                "device_registrations": {
                    "output_units_and_decoder_properties": {
                        "PositionalServo": [
                            [
                                {
                                    "cortical_unit_index": 0,
                                    "io_configuration_flags": {"frame_change_handling": "Absolute"},
                                    "device_grouping": [
                                        {
                                            "channel_index_override": None,
                                            "device_properties": {
                                                "joint_name": {
                                                    "type": "String",
                                                    "value": "joint1",
                                                }
                                            },
                                            "friendly_name": "joint1",
                                        },
                                        {
                                            "channel_index_override": 5,
                                            "device_properties": {
                                                "joint_name": {
                                                    "type": "String",
                                                    "value": "joint6",
                                                }
                                            },
                                            "friendly_name": "joint6",
                                        },
                                    ],
                                },
                                {},
                            ]
                        ]
                    }
                },
            }
        )
        mock_client.list_cortical_areas = AsyncMock(
            return_value=[
                {
                    "cortical_id": "b3BzZQEAAAA=",
                    "cortical_group": "OPU",
                    "cortical_subtype": "opse",
                    "unit_id": 0,
                    "subunit_id": 0,
                }
            ]
        )

        result = await mock_client.get_agent_joint_map("agent_a")

        assert result["total_joints"] == 2
        assert result["opu_cortical_ids"] == ["b3BzZQEAAAA="]
        assert result["joints"][0]["joint_name"] == "joint1"
        assert result["joints"][0]["control_mode"] == "Absolute"
        assert result["joints"][0]["cortical_id"] == "b3BzZQEAAAA="
        assert result["joints"][0]["channel_kind"] == "joint"
        assert result["joints"][1]["channel_index"] == 5
        assert result["channel_kind_counts"]["joint"] == 2

    @pytest.mark.asyncio
    async def test_get_agent_joint_map_lists_muscle_actuators(self, mock_client):
        """Muscle/tendon servos with empty joint_name are listed by actuator_name."""
        mock_client.get_agent_device_registrations = AsyncMock(
            return_value={
                "agent_id": "myo_agent",
                "device_registrations": {
                    "output_units_and_decoder_properties": {
                        "PositionalServo": [
                            [
                                {
                                    "cortical_unit_index": 0,
                                    "friendly_name": "ungrouped",
                                    "io_configuration_flags": {"frame_change_handling": "Absolute"},
                                    "device_grouping": [
                                        {
                                            "channel_index_override": None,
                                            "friendly_name": "IL_L1_l",
                                            "device_properties": {
                                                "joint_name": {
                                                    "type": "String",
                                                    "value": "",
                                                },
                                                "actuator_name": {
                                                    "type": "String",
                                                    "value": "IL_L1_l",
                                                },
                                                "source_entity": {
                                                    "type": "String",
                                                    "value": "IL_L1_l",
                                                },
                                                "bundle_id": {
                                                    "type": "String",
                                                    "value": "ungrouped",
                                                },
                                            },
                                        },
                                        {
                                            "channel_index_override": 1,
                                            "friendly_name": "rect_abd_l",
                                            "device_properties": {
                                                "joint_name": {
                                                    "type": "String",
                                                    "value": "",
                                                },
                                                "actuator_name": {
                                                    "type": "String",
                                                    "value": "rect_abd_l",
                                                },
                                                "source_entity": {
                                                    "type": "String",
                                                    "value": "rect_abd_l",
                                                },
                                            },
                                        },
                                    ],
                                },
                                {"PositionalServo": [{"value": 10}, "Linear"]},
                            ]
                        ]
                    }
                },
            }
        )
        mock_client.list_cortical_areas = AsyncMock(
            return_value=[
                {
                    "cortical_id": "b3BzZQEAAAA=",
                    "cortical_group": "OPU",
                    "cortical_subtype": "opse",
                    "unit_id": 0,
                    "subunit_id": 0,
                }
            ]
        )

        result = await mock_client.get_agent_joint_map("myo_agent")

        assert result["total_joints"] == 2
        names = [j["joint_name"] for j in result["joints"]]
        assert names == ["IL_L1_l", "rect_abd_l"]
        assert result["joints"][0]["channel_kind"] == "muscle"
        assert result["joints"][0]["actuator_name"] == "IL_L1_l"
        assert "driven_joint" not in result["joints"][0]
        assert result["channel_kind_counts"] == {"muscle": 2}
        # The second one has no bundle_id, so it takes the unit's name
        assert [j["bundle_id"] for j in result["joints"]] == ["ungrouped", "ungrouped"]


class TestMotorGroupSummary:
    """Compact group summaries must not return per-channel dumps."""

    @pytest.mark.asyncio
    async def test_get_motor_group_summary_counts_catch_all(self, mock_client):
        mock_client.list_agent_capabilities_all = AsyncMock(
            return_value={
                "myo_agent": {
                    "agent_name": "myosuite_scene_muscl",
                    "device_registrations": {
                        "output_units_and_decoder_properties": {
                            "PositionalServo": [
                                [
                                    {
                                        "cortical_unit_index": 0,
                                        "friendly_name": "ungrouped",
                                        "device_grouping": [
                                            {
                                                "friendly_name": "IL_L1_l",
                                                "device_properties": {
                                                    "joint_name": {
                                                        "type": "String",
                                                        "value": "",
                                                    },
                                                    "actuator_name": {
                                                        "type": "String",
                                                        "value": "IL_L1_l",
                                                    },
                                                    "bundle_id": {
                                                        "type": "String",
                                                        "value": "ungrouped",
                                                    },
                                                },
                                            }
                                        ],
                                    },
                                    {},
                                ]
                            ]
                        }
                    },
                }
            }
        )
        result = await mock_client.get_motor_group_summary("myo_agent")
        assert result["agent_count"] == 1
        groups = result["agents"][0]["groups"]
        assert len(groups) == 1
        assert groups[0]["channel_count"] == 1
        assert groups[0]["is_catch_all"] is True
        assert "device_grouping" not in groups[0]

    @pytest.mark.asyncio
    async def test_explain_cortical_area_naming_uses_inspect_and_summary(self, mock_client):
        mock_client.fetch_cortical_area_properties = AsyncMock(
            return_value={
                "cortical_name": "ungrouped-1",
                "cortical_subtype": "opse",
                "unit_id": 0,
                "subunit_id": 1,
                "encoding_type": "Incremental",
                "dev_count": 416,
            }
        )
        mock_client.get_motor_group_summary = AsyncMock(
            return_value={
                "agents": [
                    {
                        "agent_id": "myo_agent",
                        "agent_name": "myosuite_scene_muscl",
                        "groups": [
                            {
                                "friendly_name": "ungrouped",
                                "unit_id": 0,
                                "is_catch_all": True,
                                "channel_count": 416,
                            }
                        ],
                    }
                ]
            }
        )
        result = await mock_client.explain_cortical_area_naming("b3BzZREBAAA=")
        assert result["naming_cause"]
        assert result["area"]["subunit_id"] == 1
        assert result["matching_groups"][0]["agent_name"] == "myosuite_scene_muscl"


class TestGenomeEditing:
    """Test genome editing tools."""

    @pytest.mark.asyncio
    async def test_create_cortical_area_opu(self, mock_client):
        """Test creating OPU cortical area."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "message": "Created 1 cortical areas",
            "cortical_id": "b3BzZQEAAAA=",
        }
        mock_client._client.post.return_value = mock_response

        result = await mock_client.create_cortical_area(
            name="fl_hip",
            cortical_type="OPU",
            dimensions=[3, 1, 10],
            position=[800, 400, -30],
            device_count=3,
            properties={"grp_id": 0},
            cortical_id="omot",
            data_type_configs_by_subunit={"0": 256},
        )

        assert result["message"] == "Created 1 cortical areas"
        assert "cortical_id" in result
        body = mock_client._client.post.call_args.kwargs["json"]
        assert body["cortical_name"] == "fl_hip"

    @pytest.mark.asyncio
    async def test_create_cortical_area_opu_blank_name_uses_default(self, mock_client):
        """A blank name is not sent, so FEAGI names the area."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "message": "Created 1 cortical areas",
            "cortical_id": "b3BzZQEAAAA=",
        }
        mock_client._client.post.return_value = mock_response

        result = await mock_client.create_cortical_area(
            name="  ",
            cortical_type="OPU",
            dimensions=[3, 1, 10],
            position=[800, 400, -30],
            device_count=3,
            properties={"grp_id": 0},
            cortical_id="omot",
            data_type_configs_by_subunit={"0": 256},
        )

        assert result["message"] == "Created 1 cortical areas"
        assert "cortical_id" in result
        body = mock_client._client.post.call_args.kwargs["json"]
        assert "cortical_name" not in body

    @pytest.mark.asyncio
    async def test_create_cortical_area_custom(self, mock_client):
        """Test creating custom cortical area."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "message": "Custom cortical area created successfully",
            "cortical_id": "Y0hpcEZM",
        }
        mock_client._client.post.return_value = mock_response
        mock_client.get_cortical_area_geometry = AsyncMock(return_value={})
        mock_client.get_regions_members = AsyncMock(
            return_value={
                "00000000-0000-0000-0000-000000000001": {"title": "Sit"},
            }
        )

        result = await mock_client.create_cortical_area(
            name="TestArea",
            cortical_type="CUSTOM",
            dimensions=[5, 5, 5],
            position=[50, 50, 0],
            brain_region_id="00000000-0000-0000-0000-000000000001",
        )

        assert "cortical_id" in result
        posted = mock_client._client.post.call_args.kwargs["json"]
        assert "sub_group_id" not in posted

    @pytest.mark.asyncio
    async def test_create_custom_applies_neuron_properties_via_update(self, mock_client):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"cortical_id": "Y0hpcEZM"}
        mock_client._client.post.return_value = mock_response
        mock_client.get_cortical_area_geometry = AsyncMock(return_value={})
        mock_client.get_regions_members = AsyncMock(
            return_value={"00000000-0000-0000-0000-000000000001": {"title": "Sit"}}
        )
        mock_client.update_cortical_area = AsyncMock(return_value={"message": "ok"})

        result = await mock_client.create_cortical_area(
            name="TestArea",
            cortical_type="CUSTOM",
            dimensions=[5, 5, 5],
            position=[50, 50, 0],
            brain_region_id="00000000-0000-0000-0000-000000000001",
            properties={"neuron_fire_threshold": 3.0, "neuron_excitability": 0.5},
        )

        mock_client.update_cortical_area.assert_awaited_once_with(
            "Y0hpcEZM", {"neuron_fire_threshold": 3.0, "neuron_excitability": 0.5}
        )
        assert result["applied_properties"] == {
            "neuron_fire_threshold": 3.0,
            "neuron_excitability": 0.5,
        }
        assert result["rejected_properties"] == {}

    @pytest.mark.asyncio
    async def test_create_memory_area_sends_sub_group_id(self, mock_client):
        """MEMORY must post sub_group_id MEMORY; FEAGI ignores cortical_type."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "message": "Custom cortical area created successfully",
            "cortical_id": "bVRTRkVfc2I=",
        }
        mock_client._client.post.return_value = mock_response
        mock_client.get_regions_members = AsyncMock(
            return_value={"region-1": {"title": "Time Series Feature Extractor"}}
        )

        result = await mock_client.create_cortical_area(
            name="TSFE slope",
            cortical_type="memory",
            dimensions=[1, 1, 1],
            position=[40, 104, 40],
            brain_region_id="region-1",
            properties={"sub_group_id": "CUSTOM"},
            skip_placement_validation=True,
        )

        assert result["cortical_id"] == "bVRTRkVfc2I="
        posted = mock_client._client.post.call_args_list[0].kwargs["json"]
        assert posted["cortical_type"] == "memory"
        assert posted["sub_group_id"] == "MEMORY"

    @pytest.mark.asyncio
    async def test_create_memory_area_rejects_custom_id(self, mock_client):
        """A record that does not say MEMORY means FEAGI did not create a memory area."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "cortical_id": "Y1RpbWVzZTc=",
            "cortical_group": "CUSTOM",
        }
        mock_client._client.post.return_value = mock_response
        mock_client.get_regions_members = AsyncMock(
            return_value={"region-1": {"title": "Time Series Feature Extractor"}}
        )

        result = await mock_client.create_cortical_area(
            name="TSFE slope",
            cortical_type="MEMORY",
            dimensions=[1, 1, 1],
            position=[40, 104, 40],
            brain_region_id="region-1",
            skip_placement_validation=True,
        )

        assert result["error"] == "memory_area_not_created"
        assert result["cortical_id"] == "Y1RpbWVzZTc="

    @pytest.mark.asyncio
    async def test_create_cortical_area_custom_requires_brain_region_id(self, mock_client):
        """CUSTOM/MEMORY require brain_region_id (API + client guard)."""
        result = await mock_client.create_cortical_area(
            name="TestArea",
            cortical_type="CUSTOM",
            dimensions=[5, 5, 5],
            position=[0, 0, 0],
        )
        assert result.get("error")
        assert "brain_region_id" in result["error"]

    @pytest.mark.asyncio
    async def test_update_cortical_area(self, mock_client):
        """Test updating cortical area properties."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "message": "Cortical area updated",
            "cortical_id": "test_id",
        }
        mock_client._client.put.return_value = mock_response

        result = await mock_client.update_cortical_area("test_id", {"neuron_fire_threshold": 50.0})

        assert result["message"] == "Cortical area updated"

    @pytest.mark.asyncio
    async def test_delete_cortical_area(self, mock_client):
        """Test deleting cortical area."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"message": "Cortical area deleted"}
        mock_client._client.request.return_value = mock_response

        result = await mock_client.delete_cortical_area("test_id")

        assert result["message"] == "Cortical area deleted"
        mock_client._client.request.assert_called_once()
        call_kw = mock_client._client.request.call_args
        assert call_kw[0][0] == "DELETE"
        assert "cortical_area/cortical_area" in str(call_kw[0][1])


class TestConnectionManagement:
    """Test connection management tools."""

    @pytest.mark.asyncio
    async def test_get_cortical_mapping(self, mock_client):
        """Test fetching cortical mapping from source area properties."""
        mock_client.fetch_cortical_area_properties = AsyncMock(
            return_value={
                "cortical_name": "ECG Window IPU",
                "properties": {
                    "cortical_mapping_dst": {
                        "dst_area": [
                            {
                                "morphology_id": "projector",
                                "postSynapticCurrent_multiplier": 1.0,
                                "plasticity_flag": False,
                            }
                        ]
                    }
                },
            }
        )

        result = await mock_client.get_cortical_mapping("src_area", "dst_area")

        assert result["src_area"] == "src_area"
        assert result["dst_area"] == "dst_area"
        assert result["src_name"] == "ECG Window IPU"
        assert result["rule_count"] == 1
        assert result["rules"][0]["morphology_id"] == "projector"
        assert result["source"] == "cortical_area_properties"

    @pytest.mark.asyncio
    async def test_get_cortical_mapping_resolves_area_names_to_ids(self, mock_client):
        """Names resolve to ids before the properties read and the destination lookup."""
        mock_client.get_cortical_id_name_mapping = AsyncMock(
            return_value={"idSRC": "Source", "idDST": "Target", "idDUP": "Dup", "idDUP2": "Dup"}
        )
        mock_client.fetch_cortical_area_properties = AsyncMock(
            return_value={
                "cortical_name": "Source",
                "properties": {
                    "cortical_mapping_dst": {"idDST": [{"morphology_id": "all_to_all"}]}
                },
            }
        )

        result = await mock_client.get_cortical_mapping("Source", "Target")

        mock_client.fetch_cortical_area_properties.assert_awaited_once_with("idSRC")
        assert result["src_id"] == "idSRC" and result["dst_id"] == "idDST"
        assert result["rule_count"] == 1
        assert result["rules"][0]["morphology_id"] == "all_to_all"
        # An id passes through untouched.
        again = await mock_client.get_cortical_mapping("idSRC", "idDST")
        assert again["rule_count"] == 1
        # An ambiguous name is an error naming the candidates, not a guess.
        dup = await mock_client.get_cortical_mapping("Source", "Dup")
        assert "matches 2 areas" in dup["error"]

    @pytest.mark.asyncio
    async def test_update_cortical_mapping(self, mock_client):
        """Test updating cortical mapping."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "message": "Cortical mapping properties updated successfully",
            "synapse_count": 100,
        }
        mock_client._client.put.return_value = mock_response

        mapping_rules = [
            {
                "morphology_id": "all_to_all",
                "morphology_scalar": [1, 1, 1],
                "postSynapticCurrent_multiplier": 25.0,
                "plasticity_flag": False,
                "plasticity_constant": 1,
                "ltp_multiplier": 1,
                "ltd_multiplier": 1,
                "plasticity_window": 0,
            }
        ]

        result = await mock_client.update_cortical_mapping("cHipFL", "opose1", mapping_rules)

        assert "synapse_count" in result

    @pytest.mark.asyncio
    async def test_delete_cortical_mapping(self, mock_client):
        """Test deleting cortical mapping."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"message": "Mapping deletion not yet implemented"}
        mock_client._client.delete.return_value = mock_response

        result = await mock_client.delete_cortical_mapping("src_area", "dst_area")

        assert "message" in result

    @pytest.mark.asyncio
    async def test_delete_cortical_mapping_resolves_names_to_ids(self, mock_client):
        src_id, dst_id = "AAAAAAAAAAAA", "BBBBBBBBBBBB"
        mock_client.get_cortical_id_name_mapping = AsyncMock(
            return_value={src_id: "Gate", dst_id: "Target"}
        )
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"message": "ok"}
        mock_client._client.delete.return_value = mock_response

        await mock_client.delete_cortical_mapping("Gate", dst_id)

        params = mock_client._client.delete.call_args.kwargs["params"]
        assert params == {"src_cortical_area": src_id, "dst_cortical_area": dst_id}

    @pytest.mark.asyncio
    async def test_delete_cortical_mapping_unknown_name_is_an_error(self, mock_client):
        mock_client.get_cortical_id_name_mapping = AsyncMock(return_value={"AAAAAAAAAAAA": "Gate"})
        result = await mock_client.delete_cortical_mapping("Gate", "Nope")
        assert "unknown cortical area" in result["error"]
        mock_client._client.delete.assert_not_called()

    @pytest.mark.asyncio
    async def test_get_memory_twin_diagnostic(self, mock_client):
        """Test fetching memory twin diagnostic."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "src_cortical_area": "src_area",
            "dst_cortical_area": "dst_area",
            "mapping_exists": True,
            "episodic_rule_count": 1,
            "twin_expected": True,
            "twin_present": False,
            "reason": "twin_expected_but_missing",
        }
        mock_client._client.get.return_value = mock_response

        result = await mock_client.get_memory_twin_diagnostic("src_area", "dst_area")

        assert result["mapping_exists"] is True
        assert result["twin_expected"] is True
        assert result["twin_present"] is False
        assert result["reason"] == "twin_expected_but_missing"
        mock_client._client.get.assert_called_once_with(
            "http://localhost:8000/v1/cortical_mapping/twin_diagnostic",
            params={
                "src_cortical_area": "src_area",
                "dst_cortical_area": "dst_area",
            },
        )

    @pytest.mark.asyncio
    async def test_server_diagnose_memory_twin_mapping_tool(self, monkeypatch):
        """Server tool should delegate twin diagnostics to FeagiClient."""
        from feagi_mcp import server

        async def fake_diag(src: str, dst: str):
            return {
                "src_cortical_area": src,
                "dst_cortical_area": dst,
                "twin_expected": True,
                "twin_present": True,
            }

        monkeypatch.setattr(server.feagi, "get_memory_twin_diagnostic", fake_diag)
        result = await server.diagnose_memory_twin_mapping("A", "B")
        assert result["src_cortical_area"] == "A"
        assert result["dst_cortical_area"] == "B"
        assert result["twin_present"] is True

    @pytest.mark.asyncio
    async def test_get_mapping_plasticity_diagnostics_filters_src_dst_weights(self, mock_client):
        """Mapping plasticity diagnostics should isolate realized src->dst synapses."""
        mock_client.get_cortical_mapping = AsyncMock(
            return_value={
                "src_area": "src_area",
                "dst_area": "dst_area",
                "rules": [
                    {
                        "morphology_id": "associative_memory",
                        "plasticity_flag": True,
                        "plasticity_constant": 1,
                    }
                ],
            }
        )
        mock_client.fetch_cortical_area_properties = AsyncMock(
            return_value={
                "cortical_id": "dst_area",
                "cortical_idx": 99,
                "cortical_name": "Destination memory",
            }
        )
        mock_client.list_area_synapses = AsyncMock(
            return_value={
                "cortical_area_id": "src_area",
                "direction": "outgoing",
                "synapse_count": 3,
                "synapses": [
                    {
                        "source_neuron_id": 1,
                        "target_neuron_id": 10,
                        "weight": 1.5,
                        "postsynaptic_potential": 500.0,
                        "target_cortical_id": None,
                        "target_cortical_idx": 0,
                    },
                    {
                        "source_neuron_id": 2,
                        "target_neuron_id": 11,
                        "weight": 0.0,
                        "postsynaptic_potential": 500.0,
                    },
                    {
                        "source_neuron_id": 3,
                        "target_neuron_id": 12,
                        "weight": 4.0,
                        "postsynaptic_potential": 500.0,
                    },
                ],
            }
        )
        outgoing_payload = mock_client.list_area_synapses.return_value
        incoming_payload = {"synapses": []}

        async def _by_direction(_area, direction="outgoing", **_kw):
            return outgoing_payload if direction == "outgoing" else incoming_payload

        mock_client.list_area_synapses = AsyncMock(side_effect=_by_direction)
        neuron_list_response = MagicMock()
        neuron_list_response.status_code = 200
        neuron_list_response.json.return_value = [10, 11]
        mock_client._client.get.return_value = neuron_list_response

        result = await mock_client.get_mapping_plasticity_diagnostics("src_area", "dst_area")

        assert result["mapping_exists"] is True
        assert result["plastic_rules_count"] == 1
        assert result["is_associative_memory_mapping"] is True
        scan = result["synapse_scan"]
        assert scan["outgoing_synapse_count_from_src"] == 3
        assert scan["matched_synapse_count_src_to_dst"] == 2
        stats = scan["weight_stats"]
        assert stats["min"] == 0.0
        assert stats["max"] == 1.5
        assert stats["sum"] == 1.5
        assert stats["zero_weight_count"] == 1
        assert stats["nonzero_weight_count"] == 1
        assert scan["sample"][0]["target_cortical_id"] == "dst_area"
        assert scan["sample"][0]["target_cortical_idx"] == 99
        assert scan["sample"][0]["target_identity_source"] == "destination_neuron_membership"
        assert scan["sample"][0]["reported_target_cortical_id"] is None
        assert scan["sample"][0]["reported_target_cortical_idx"] == 0
        assert result["resolution"]["destination_cortical_idx"] == 99

    @pytest.mark.asyncio
    async def test_mapping_diagnostic_matches_memory_targets_from_the_incoming_listing(
        self, mock_client
    ):
        """Memory targets resolve from the incoming listing, not a neuron-id page."""
        mock_client.get_cortical_mapping = AsyncMock(
            return_value={
                "rules": [
                    {
                        "morphology_id": "associative_memory",
                        "plasticity_flag": True,
                    }
                ]
            }
        )
        mock_client.fetch_cortical_area_properties = AsyncMock(
            return_value={
                "cortical_id": "memory_dst",
                "cortical_idx": 16,
                "cortical_type": "memory",
                "properties": {"is_mem_type": True},
            }
        )
        mock_client.list_area_synapses = AsyncMock(
            side_effect=lambda _area, direction="outgoing", **_kw: (
                {"synapses": [{"source_neuron_id": 50000001, "target_neuron_id": 50000002}]}
                if direction == "incoming"
                else {
                    "synapses": [
                        {
                            "source_neuron_id": 50000001,
                            "target_neuron_id": 50000002,
                            "weight": 2.5,
                            "target_cortical_id": None,
                            "target_cortical_idx": 0,
                        }
                    ]
                }
            )
        )
        mock_client.list_memory_neurons = AsyncMock(
            return_value={"total_memory_neuron_ids": 2, "has_more": True}
        )

        result = await mock_client.get_mapping_plasticity_diagnostics("memory_src", "memory_dst")

        assert result["synapse_scan"]["matched_synapse_count_src_to_dst"] == 1
        sample = result["synapse_scan"]["sample"][0]
        assert sample["target_neuron_id"] == 50000002
        assert sample["target_cortical_id"] == "memory_dst"
        assert sample["target_cortical_idx"] == 16
        assert sample["target_identity_source"] == "destination_neuron_membership"
        assert result["resolution"]["destination_neuron_count"] == 2
        assert result["resolution"]["destination_is_memory_area"] is True
        assert mock_client.list_memory_neurons.await_count == 1
        mock_client._client.get.assert_not_called()

    @pytest.mark.asyncio
    async def test_mapping_diagnostic_memory_to_memory_counts_both_synapse_kinds(self, mock_client):
        """Placeholder and memory-neuron synapses into a memory area both match."""
        mock_client.get_cortical_mapping = AsyncMock(
            return_value={
                "rules": [{"morphology_id": "associative_memory", "plasticity_flag": True}]
            }
        )
        mock_client.fetch_cortical_area_properties = AsyncMock(
            return_value={"cortical_idx": 10, "cortical_type": "memory"}
        )
        outgoing = {
            "synapses": [
                {"source_neuron_id": 980, "target_neuron_id": 583, "weight": 1304.0},
                {"source_neuron_id": 50000065, "target_neuron_id": 50000064, "weight": 867.0},
                {"source_neuron_id": 980, "target_neuron_id": 7, "weight": 5.0},
            ]
        }
        incoming = {
            "synapses": [
                {"source_neuron_id": 980, "target_neuron_id": 583, "weight": 1304.0},
                {"source_neuron_id": 50000065, "target_neuron_id": 50000064, "weight": 867.0},
            ]
        }
        mock_client.list_area_synapses = AsyncMock(
            side_effect=lambda _area, direction="outgoing", **_kw: (
                incoming if direction == "incoming" else outgoing
            )
        )
        mock_client.list_memory_neurons = AsyncMock(
            return_value={"total_memory_neuron_ids": 1, "has_more": False}
        )

        result = await mock_client.get_mapping_plasticity_diagnostics("mem_src", "mem_dst")

        scan = result["synapse_scan"]
        assert scan["matched_synapse_count_src_to_dst"] == 2
        assert scan["memory_neuron_synapse_count"] == 1
        assert scan["placeholder_synapse_count"] == 1
        assert scan["weight_stats"]["min"] == 867.0
        assert scan["weight_stats"]["max"] == 1304.0
        assert result["resolution"]["destination_neuron_count"] == 1

    @pytest.mark.asyncio
    async def test_mapping_diagnostic_incoming_only_memory_synapse_matches(self, mock_client):
        """A memory-neuron edge visible only in dst incoming still matches via its source."""
        mock_client.get_cortical_mapping = AsyncMock(return_value={"rules": []})
        mock_client.fetch_cortical_area_properties = AsyncMock(
            return_value={"cortical_idx": 10, "cortical_type": "memory"}
        )
        outgoing = {"synapses": [{"source_neuron_id": 50000065, "target_neuron_id": 3}]}
        incoming = {
            "synapses": [{"source_neuron_id": 50000065, "target_neuron_id": 50000064, "weight": 9}]
        }
        mock_client.list_area_synapses = AsyncMock(
            side_effect=lambda _area, direction="outgoing", **_kw: (
                incoming if direction == "incoming" else outgoing
            )
        )
        mock_client.list_memory_neurons = AsyncMock(
            return_value={"memory_neuron_ids": [], "has_more": False}
        )
        result = await mock_client.get_mapping_plasticity_diagnostics("a", "b")
        assert result["synapse_scan"]["matched_synapse_count_src_to_dst"] == 1
        assert result["synapse_scan"]["memory_neuron_synapse_count"] == 1

    @pytest.mark.asyncio
    async def test_server_diagnose_mapping_plasticity_tool(self, monkeypatch):
        """Server tool should delegate mapping plasticity diagnostics to FeagiClient."""
        from feagi_mcp import server

        async def fake_diag(src: str, dst: str, sample_limit: int = 20):
            return {
                "src_area": src,
                "dst_area": dst,
                "sample_limit": sample_limit,
                "mapping_exists": True,
            }

        monkeypatch.setattr(server.feagi, "get_mapping_plasticity_diagnostics", fake_diag)
        result = await server.diagnose_mapping_plasticity("S", "D", sample_limit=7)
        assert result["src_area"] == "S"
        assert result["dst_area"] == "D"
        assert result["sample_limit"] == 7


class TestMemoryNeuronTools:
    """Direct MCP coverage for runtime memory-neuron inspection."""

    @pytest.mark.asyncio
    async def test_server_list_memory_neurons_tool(self, monkeypatch):
        """Server tool should return the paginated memory-area payload."""
        from feagi_mcp import server

        list_memory_neurons = AsyncMock(
            return_value={"memory_neuron_ids": [50000001], "has_more": False}
        )
        monkeypatch.setattr(server.feagi, "list_memory_neurons", list_memory_neurons)

        result = await server.list_memory_neurons("memory_area", page=2, page_size=10)

        assert result["memory_neuron_ids"] == [50000001]
        list_memory_neurons.assert_awaited_once_with("memory_area", 2, 10)

    @pytest.mark.asyncio
    async def test_server_inspect_memory_neuron_tool(self, monkeypatch):
        """Server tool should expose lifecycle and synapse details for one memory neuron."""
        from feagi_mcp import server

        inspect_memory_neuron = AsyncMock(
            return_value={"neuron_id": 50000001, "is_longterm_memory": True}
        )
        monkeypatch.setattr(server.feagi, "inspect_memory_neuron", inspect_memory_neuron)

        result = await server.inspect_memory_neuron("memory_area", 7)

        assert result["is_longterm_memory"] is True
        inspect_memory_neuron.assert_awaited_once_with("memory_area", 7, 0)


class TestFilteredLists:
    """Test filtered list tools."""

    @pytest.mark.asyncio
    async def test_list_opu_areas(self, mock_client):
        """Test listing OPU areas."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = ["b3BzZQEAAAA=", "b3BzZQEAAAE="]
        mock_client._client.get.return_value = mock_response

        result = await mock_client.list_opu_areas()

        assert len(result) == 2
        mock_client._client.get.assert_called_once_with(
            "http://localhost:8000/v1/cortical_area/opu"
        )

    @pytest.mark.asyncio
    async def test_list_ipu_areas(self, mock_client):
        """Test listing IPU areas."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = ["Y2lpcHJvMF8="]
        mock_client._client.get.return_value = mock_response

        result = await mock_client.list_ipu_areas()

        assert len(result) == 1
        mock_client._client.get.assert_called_once_with(
            "http://localhost:8000/v1/cortical_area/ipu"
        )


class TestBrainVisualizerParity:
    """Endpoints aligned with Brain Visualizer (FEAGIHTTPAddressList / FEAGIRequests)."""

    @pytest.mark.asyncio
    async def test_get_cortical_area_geometry_uses_bv_path(self, mock_client):
        """Geometry must use /cortical_area/geometry (not cortical_area_geometry)."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"abc": {"position": [0, 0, 0]}}
        mock_client._client.get.return_value = mock_response

        await mock_client.get_cortical_area_geometry()

        mock_client._client.get.assert_called_once_with(
            "http://localhost:8000/v1/cortical_area/cortical_area/geometry"
        )

    @pytest.mark.asyncio
    async def test_resolve_cortical_display_name_exact(self, mock_client):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"Y2lk": "Area One", "Y2lkMg": "Area Two"}
        mock_client._client.get.return_value = mock_response

        result = await mock_client.resolve_cortical_display_name("Area One", "exact")

        assert result["resolved_cortical_id"] == "Y2lk"
        assert result["match_count"] == 1

    @pytest.mark.asyncio
    async def test_save_genome_to_filesystem(self, mock_client):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "message": "Genome saved successfully",
            "file_path": "/tmp/out.genome",
        }
        mock_client._client.post.return_value = mock_response

        result = await mock_client.save_genome_to_filesystem(file_path="/tmp/out.genome")

        assert result["file_path"] == "/tmp/out.genome"
        mock_client._client.post.assert_called_once_with(
            "http://localhost:8000/v1/genome/save",
            json={"file_path": "/tmp/out.genome"},
        )

    @pytest.mark.asyncio
    async def test_download_connectome(self, mock_client):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "file_path": "/tmp/connectome/saved_connectome_2026_09_02-17_45_37.connectome",
            "message": "Connectome saved successfully",
        }
        mock_client._client.get.return_value = mock_response

        result = await mock_client.download_connectome()

        assert result["file_path"].endswith(".connectome")
        assert "saved_connectome" in result["file_path"]
        mock_client._client.get.assert_called_once_with(
            "http://localhost:8000/v1/connectome/download"
        )

    @pytest.mark.asyncio
    async def test_upload_connectome(self, mock_client, tmp_path):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"message": "Connectome imported successfully"}
        mock_client._client.post.return_value = mock_response
        connectome_path = tmp_path / "saved_connectome_test.connectome"
        connectome_path.write_bytes(b"FEAGI")

        result = await mock_client.upload_connectome(str(connectome_path))

        assert "imported" in result["message"]
        mock_client._client.post.assert_called_once()
        call_kwargs = mock_client._client.post.call_args
        assert call_kwargs.args[0] == "http://localhost:8000/v1/connectome/upload"
        assert "file" in call_kwargs.kwargs["files"]


class TestGenomeCompleteness:
    def test_analyze_genome_completeness_flat_memory_plastic_regions(self):
        from feagi_mcp.feagi_client import analyze_genome_completeness

        genome = {
            "blueprint": {
                "_____10c-mmem01-cx-memory-b": True,
                "_____10c-csrc01-cx-dstmap-d": {
                    "mmem01": [{"morphology_id": "projector", "plasticity_flag": True}]
                },
            },
            "brain_regions": {"root": {"title": "Root"}},
            "neuron_morphologies": {"projector": {"type": "functions"}},
            "physiology": {"simulation_timestep": 0.025},
        }
        result = analyze_genome_completeness(genome)
        assert result["complete"] is True
        assert result["memory_area_count"] == 1
        assert result["plastic_mapping_count"] == 1
        assert result["brain_region_count"] == 1


class TestValidateBrainRegionHierarchyTool:
    """Hierarchy validation helper for BV root-region assumptions."""

    @pytest.mark.asyncio
    async def test_reports_valid_single_root_hierarchy(self, monkeypatch):
        from feagi_mcp import server

        async def fake_regions():
            return {
                "root-1": {
                    "title": "Root Brain Region",
                    "parent_region_id": None,
                    "regions": ["child-1"],
                },
                "child-1": {
                    "title": "Child",
                    "parent_region_id": "root-1",
                    "regions": [],
                },
            }

        async def fake_genome():
            return {"brain_regions_root": "root-1"}

        monkeypatch.setattr(server.feagi, "get_regions_members", fake_regions)
        monkeypatch.setattr(server.feagi, "download_genome", fake_genome)

        result = await server.validate_brain_region_hierarchy()

        assert result["valid"] is True
        assert result["root_region_id"] == "root-1"
        assert result["issues"] == []
        assert result["missing_parent_references"] == []
        assert result["cycles"] == []

    @pytest.mark.asyncio
    async def test_reports_missing_parent_and_cycle(self, monkeypatch):
        from feagi_mcp import server

        async def fake_regions():
            return {
                "A": {"title": "A", "parent_region_id": "B", "regions": []},
                "B": {"title": "B", "parent_region_id": "A", "regions": []},
                "C": {
                    "title": "C",
                    "parent_region_id": "missing-parent",
                    "regions": [],
                },
            }

        async def fake_genome():
            return {}

        monkeypatch.setattr(server.feagi, "get_regions_members", fake_regions)
        monkeypatch.setattr(server.feagi, "download_genome", fake_genome)

        result = await server.validate_brain_region_hierarchy()

        assert result["valid"] is False
        assert result["root_region_id"] is None
        assert result["missing_parent_references"] == [
            {"region_id": "C", "missing_parent_region_id": "missing-parent"}
        ]
        assert len(result["cycles"]) >= 1
        assert any("No root region detected" in issue for issue in result["issues"])


class TestStimulation:
    """Manual stimulation API."""

    @pytest.mark.asyncio
    async def test_stimulate_areas_posts_combined_payload(self, mock_client):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "success": True,
            "unique_neuron_ids": 2,
            "matched_coordinates": 2,
            "mode": "force_fire",
        }
        mock_client._client.post.return_value = mock_response

        result = await mock_client.stimulate_areas(
            {"areaA": [[0, 0, 0]], "areaB": [[0, 0, 0]]},
        )

        assert result["success"] is True
        mock_client._client.post.assert_called_once_with(
            "http://localhost:8000/v1/agent/manual_stimulation",
            json={
                "stimulation_payload": {
                    "areaA": [[0, 0, 0]],
                    "areaB": [[0, 0, 0]],
                },
                "mode": "force_fire",
            },
        )


class TestStimulationHold:
    """Holding a stimulus re-posts once per burst, gated by the burst counter."""

    @staticmethod
    def _wire(client, counters, interval=0.01):
        def ok(payload):
            r = MagicMock()
            r.status_code = 200
            r.json.return_value = payload
            return r

        seq = iter(counters)
        last = [counters[-1]]

        async def get(url):
            if url.endswith("/config"):
                return ok({"burst_interval_seconds": interval})
            last[0] = next(seq, last[0])
            return ok(last[0])

        client._client.get = AsyncMock(side_effect=get)
        client._client.post.return_value = ok({"success": True, "unique_neuron_ids": 1})

    @pytest.mark.asyncio
    async def test_default_is_one_post_without_config_reads(self, mock_client):
        self._wire(mock_client, [1])
        result = await mock_client.stimulate_area("YWJjZGVmZ2g=", [0, 0, 0])
        assert result["success"] is True
        assert "bursts_held" not in result
        assert mock_client._client.post.await_count == 1
        mock_client._client.get.assert_not_called()

    @pytest.mark.asyncio
    async def test_duration_posts_once_per_new_burst(self, mock_client):
        # repeated counter values (same burst) must not cause double posts
        self._wire(mock_client, [10, 10, 11, 11, 11, 12])
        result = await mock_client.stimulate_area("YWJjZGVmZ2g=", [0, 0, 0], None, duration_ms=30)
        assert mock_client._client.post.await_count == 3
        assert result["bursts_held"] == 3
        assert (result["first_burst"], result["last_burst"]) == (10, 12)

    @pytest.mark.asyncio
    async def test_duration_is_capped(self, mock_client):
        self._wire(mock_client, list(range(1, 5000)), interval=1.0)
        result = await mock_client.stimulate_area("YWJjZGVmZ2g=", [0, 0, 0], None, bursts=1000)
        assert result["bursts_held"] == 30
        assert result["capped_at_ms"] == 30_000

    @pytest.mark.asyncio
    async def test_batch_passes_hold_through(self, mock_client):
        self._wire(mock_client, [5, 6])
        result = await mock_client.stimulate_area_batch("YWJjZGVmZ2g=", [[0, 0, 0]], bursts=2)
        assert result["bursts_held"] == 2
        assert mock_client._client.post.await_count == 2


class TestStimulateAreaBatch:
    """Batch stimulation within one cortical area."""

    @pytest.mark.asyncio
    async def test_stimulate_area_batch_empty_returns_error(self, mock_client):
        result = await mock_client.stimulate_area_batch("areaX", [])
        assert result["success"] is False
        assert "non-empty" in result["error"]
        mock_client._client.post.assert_not_called()

    @pytest.mark.asyncio
    async def test_stimulate_area_batch_invalid_coord_length(self, mock_client):
        result = await mock_client.stimulate_area_batch(
            "areaX",
            [[0, 0, 0], [1, 2]],
        )
        assert result["success"] is False
        assert "coordinates_list[1]" in result["error"]
        mock_client._client.post.assert_not_called()

    @pytest.mark.asyncio
    async def test_stimulate_area_batch_posts_single_payload(self, mock_client):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "success": True,
            "unique_neuron_ids": 7,
            "matched_coordinates": 7,
            "mode": "force_fire",
        }
        mock_client._client.post.return_value = mock_response

        coords = [[i, 0, 4] for i in range(7)]
        result = await mock_client.stimulate_area_batch("opse_left", coords)

        assert result["success"] is True
        mock_client._client.post.assert_called_once_with(
            "http://localhost:8000/v1/agent/manual_stimulation",
            json={
                "stimulation_payload": {"opse_left": coords},
                "mode": "force_fire",
            },
        )


class TestCreateBrainRegion:
    """POST /v1/region/region via FeagiClient.create_brain_region."""

    @pytest.mark.asyncio
    async def test_create_brain_region_success(self, mock_client):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "region_id": "abc-uuid",
            "title": "Mohammad",
            "parent_region_id": None,
            "coordinate_2d": [10, 20],
            "coordinate_3d": [0, 0, 0],
            "areas": [],
            "regions": [],
        }
        mock_client._client.post.return_value = mock_response

        result = await mock_client.create_brain_region(
            "Mohammad",
            [10, 20],
            [0, 0, 0],
            parent_region_id=None,
        )

        assert result["title"] == "Mohammad"
        assert result["region_id"] == "abc-uuid"
        mock_client._client.post.assert_called_once()
        call_kw = mock_client._client.post.call_args
        assert call_kw[0][0].endswith("/v1/region/region")
        body = call_kw[1]["json"]
        assert body["title"] == "Mohammad"
        assert body["coordinates_2d"] == [10, 20]
        assert body["coordinates_3d"] == [0, 0, 0]

    @pytest.mark.asyncio
    async def test_create_brain_region_rejects_empty_title(self, mock_client):
        result = await mock_client.create_brain_region(
            "   ",
            [0, 0],
            [0, 0, 0],
        )
        assert "error" in result
        mock_client._client.post.assert_not_called()

    @pytest.mark.asyncio
    async def test_create_brain_region_rejects_autogen_title(self, mock_client):
        result = await mock_client.create_brain_region(
            "Autogen Circuit",
            [0, 0],
            [0, 0, 0],
        )
        assert "error" in result
        mock_client._client.post.assert_not_called()

    @pytest.mark.asyncio
    async def test_create_brain_region_rejects_bad_dimensions(self, mock_client):
        r1 = await mock_client.create_brain_region("Sit", [0], [0, 0, 0])
        assert "error" in r1
        r2 = await mock_client.create_brain_region("Sit", [0, 0], [0, 0])
        assert "error" in r2


class TestBrainVisualizerRouter:
    """Unified BV API router."""

    @pytest.mark.asyncio
    async def test_brain_visualizer_operation_unknown_id(self, mock_client):
        result = await mock_client.brain_visualizer_operation("not_a_real_op")
        assert result.get("error") == "unknown_operation_id"

    @pytest.mark.asyncio
    async def test_brain_visualizer_operation_get_health(self, mock_client):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.headers = {"content-type": "application/json"}
        mock_response.content = b'{"ok":true}'
        mock_response.json.return_value = {"ok": True}
        mock_client._client.get.return_value = mock_response

        result = await mock_client.brain_visualizer_operation("get_system_health_check")
        assert result == {"ok": True}
        mock_client._client.get.assert_called_once_with(
            "http://localhost:8000/v1/system/health_check",
        )


class TestAgentLiveness:
    """GET /v1/agent/liveness via FeagiClient.get_agent_liveness.

    Registration alone does not keep an agent connected: FEAGI reaps agents that stay
    quiet past the heartbeat timeout, closing their sockets. These fields are what let a
    caller tell inactivity pruning apart from a transport failure.
    """

    @pytest.mark.asyncio
    async def test_returns_ages_and_countdown(self, mock_client):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "heartbeat_timeout_s": 30.0,
            "stale_check_interval_s": 0.1,
            "count": 1,
            "agents": [
                {
                    "agent_id": "abc123",
                    "agent_name": "brain-visualizer",
                    "manufacturer": "neuraville",
                    "agent_version": 1,
                    "capabilities": ["receive_neuron_visualizations"],
                    "last_activity_age_s": 27.4,
                    "last_command_control_age_s": 27.4,
                    "prune_in_s": 2.6,
                }
            ],
        }
        mock_client._client.get.return_value = mock_response

        result = await mock_client.get_agent_liveness()

        assert result["heartbeat_timeout_s"] == 30.0
        agent = result["agents"][0]
        assert agent["agent_id"] == "abc123"
        assert agent["prune_in_s"] == 2.6
        # A command/control age tracking the activity age means the agent sends nothing
        # of its own and is about to be reaped.
        assert agent["last_command_control_age_s"] == agent["last_activity_age_s"]
        mock_client._client.get.assert_called_once_with(
            "http://localhost:8000/v1/agent/liveness",
        )

    @pytest.mark.asyncio
    async def test_reports_no_agents_without_error(self, mock_client):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "heartbeat_timeout_s": 30.0,
            "stale_check_interval_s": 0.1,
            "count": 0,
            "agents": [],
        }
        mock_client._client.get.return_value = mock_response

        result = await mock_client.get_agent_liveness()

        assert result["count"] == 0
        assert result["agents"] == []

    @pytest.mark.asyncio
    async def test_non_200_returns_error_payload(self, mock_client):
        mock_response = MagicMock()
        mock_response.status_code = 500
        mock_response.text = "boom"
        mock_client._client.get.return_value = mock_response

        result = await mock_client.get_agent_liveness()

        assert result["error"] == "HTTP 500"
        assert result["endpoint"] == "/v1/agent/liveness"

    @pytest.mark.asyncio
    async def test_404_does_not_invent_prune_ages(self, mock_client):
        mock_response = MagicMock()
        mock_response.status_code = 404
        mock_response.text = "Not Found"
        mock_client._client.get.return_value = mock_response

        result = await mock_client.get_agent_liveness()

        assert result["error"] == "HTTP 404"
        assert result["missing_on_this_feagi"] is True
        assert "get_registered_agents" in result["use_instead"]
        assert "agents" not in result
        assert "prune_in_s" not in result


def _desc(controller_id: str, control_url: str | None = "http://127.0.0.1:9100"):
    from feagi_mcp.introspection_discovery import IntrospectionEndpoint

    return IntrospectionEndpoint(
        controller_id=controller_id,
        host="127.0.0.1",
        port=9000,
        url="http://127.0.0.1:9000",
        control_url=control_url,
        schema_version="1.0",
        pid=1,
        controller_version="0",
        started_at="",
        descriptor_path="",
    )


def _patch_status_http(monkeypatch, responses):
    """Patch httpx.AsyncClient in feagi_client; responses maps URL -> payload or Exception."""
    import feagi_mcp.feagi_client as fc

    class _Client:
        def __init__(self, *a, **k):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def get(self, url):
            r = responses[url]
            if isinstance(r, Exception):
                raise r
            resp = MagicMock()
            resp.status_code = 200
            resp.json.return_value = r
            return resp

    monkeypatch.setattr(fc.httpx, "AsyncClient", _Client)


class TestEmbodimentStatusControllerStatus:
    """get_embodiment_status reports the controller's own /status."""

    @pytest.mark.asyncio
    async def test_reachable_controller(self, mock_client, monkeypatch):
        import feagi_mcp.feagi_client as fc

        monkeypatch.setattr(fc, "discover_all_endpoints", lambda: [_desc("mujoco")])
        _patch_status_http(monkeypatch, {"http://127.0.0.1:9100/status": {"running": True}})
        result = await mock_client.get_embodiment_status()
        assert result["status"] == "controller_status"
        assert result["controller_id"] == "mujoco"
        assert result["controller_url"] == "http://127.0.0.1:9100"
        assert result["controller_status"] == {"running": True}
        assert "feagi_registry_secondary" not in result

    @pytest.mark.asyncio
    async def test_unreachable_returns_no_running_controller(self, mock_client, monkeypatch):
        import feagi_mcp.feagi_client as fc

        monkeypatch.setattr(fc, "discover_all_endpoints", lambda: [_desc("mujoco")])
        _patch_status_http(
            monkeypatch, {"http://127.0.0.1:9100/status": ConnectionError("refused")}
        )
        mock_client.get_registered_agents = AsyncMock(return_value={"count": 1})
        mock_client.list_io_areas_compact = AsyncMock(return_value={"count": 2})
        result = await mock_client.get_embodiment_status()
        assert result["status"] == "no_running_controller"
        assert "controller_status" not in result
        assert result["unreachable"][0]["controller_id"] == "mujoco"
        assert result["feagi_registry_secondary"]["registered_agents"] == {"count": 1}
        assert "not the controller" in result["feagi_registry_secondary"]["note"]

    @pytest.mark.asyncio
    async def test_no_descriptors(self, mock_client, monkeypatch):
        import feagi_mcp.feagi_client as fc

        monkeypatch.setattr(fc, "discover_all_endpoints", lambda: [])
        mock_client.get_registered_agents = AsyncMock(return_value={})
        mock_client.list_io_areas_compact = AsyncMock(return_value={})
        result = await mock_client.get_embodiment_status()
        assert result["status"] == "no_running_controller"
        assert result["unreachable"] == []

    @pytest.mark.asyncio
    async def test_multiple_controllers_and_selection(self, mock_client, monkeypatch):
        import feagi_mcp.feagi_client as fc

        descs = {
            "mujoco": _desc("mujoco", "http://127.0.0.1:9100"),
            "xarm": _desc("xarm", "http://127.0.0.1:9200"),
        }
        monkeypatch.setattr(fc, "discover_all_endpoints", lambda: list(descs.values()))
        monkeypatch.setattr(fc, "discover_endpoint", lambda cid: descs.get(cid))
        _patch_status_http(
            monkeypatch,
            {
                "http://127.0.0.1:9100/status": {"a": 1},
                "http://127.0.0.1:9200/status": {"b": 2},
            },
        )
        result = await mock_client.get_embodiment_status()
        assert result["status"] == "multiple_controllers"
        assert {c["controller_id"] for c in result["controllers"]} == {"mujoco", "xarm"}
        one = await mock_client.get_embodiment_status(controller_id="xarm")
        assert one["status"] == "controller_status"
        assert one["controller_status"] == {"b": 2}


class TestLogTailDisabledHint:
    """A disabled log ring buffer must say how to enable it.

    Without the hint the payload reads as "no logs exist", which invites retries against
    an endpoint that can never return anything until FEAGI is restarted.
    """

    @pytest.mark.asyncio
    async def test_disabled_buffer_carries_actionable_hint(self, mock_client):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "enabled": False,
            "capacity": 0,
            "records": [],
            "returned": 0,
        }
        mock_client._client.get.return_value = mock_response

        result = await mock_client.get_log_tail()

        assert result["enabled"] is False
        assert "FEAGI_LOG_RING_BUFFER_CAPACITY" in result["hint"]
        assert "stdout" in result["hint"]

    @pytest.mark.asyncio
    async def test_enabled_buffer_has_no_hint(self, mock_client):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "enabled": True,
            "capacity": 2000,
            "records": [{"level": "INFO", "message": "burst"}],
            "returned": 1,
        }
        mock_client._client.get.return_value = mock_response

        result = await mock_client.get_log_tail()

        assert "hint" not in result
        assert result["returned"] == 1


class TestFireQueueDetailed:
    """Detailed fire-queue diagnostics endpoint + MCP tool delegation."""

    @pytest.mark.asyncio
    async def test_client_get_fire_queue_detailed_success(self, mock_client):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "timestep": 42,
            "total_fired": 2,
            "cortical_areas": {
                "bWFhYV9fX0M=": {
                    "cortical_idx": 10,
                    "fired_count": 1,
                    "neuron_ids": [16393],
                    "coordinates_x": [0],
                    "coordinates_y": [0],
                    "coordinates_z": [0],
                    "membrane_potentials": [100.0],
                }
            },
        }
        mock_client._client.get.return_value = mock_response

        result = await mock_client.get_fire_queue_detailed()

        assert result["timestep"] == 42
        assert result["total_fired"] == 2
        assert "bWFhYV9fX0M=" in result["cortical_areas"]
        mock_client._client.get.assert_called_once_with(
            "http://localhost:8000/v1/burst_engine/fire_queue/detailed"
        )

    @pytest.mark.asyncio
    async def test_client_get_fire_queue_detailed_http_error(self, mock_client):
        mock_response = MagicMock()
        mock_response.status_code = 404
        mock_response.text = "not found"
        mock_client._client.get.return_value = mock_response

        result = await mock_client.get_fire_queue_detailed()

        assert result["error"] == "HTTP 404"
        assert result["endpoint"] == "/v1/burst_engine/fire_queue/detailed"

    @pytest.mark.asyncio
    async def test_server_get_fire_queue_detailed_tool(self, monkeypatch):
        from feagi_mcp import server

        expected = {
            "timestep": 7,
            "total_fired": 1,
            "cortical_areas": {
                "bXNkZl9fX1I=": {
                    "cortical_idx": 8,
                    "fired_count": 1,
                    "neuron_ids": [8],
                    "coordinates_x": [0],
                    "coordinates_y": [0],
                    "coordinates_z": [0],
                    "membrane_potentials": [128.0],
                }
            },
        }

        async def fake_get_fire_queue_detailed():
            return expected

        monkeypatch.setattr(server.feagi, "get_fire_queue_detailed", fake_get_fire_queue_detailed)
        result = await server.get_fire_queue_detailed()
        assert result == expected


class TestNetworkConnectionInfo:
    """GET /v1/network/connection_info via FeagiClient.get_network_connection_info."""

    @pytest.mark.asyncio
    async def test_returns_parsed_payload(self, mock_client):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "zmq": {
                "enabled": True,
                "host": "127.0.0.1",
                "endpoints": {
                    "registration": "tcp://127.0.0.1:30001",
                    "sensory": "tcp://127.0.0.1:5558",
                    "motor": "tcp://127.0.0.1:5564",
                },
            },
            "stream_status": {"zmq_data_streams_started": True},
        }
        mock_client._client.get.return_value = mock_response

        result = await mock_client.get_network_connection_info()

        assert result["zmq"]["endpoints"]["registration"] == "tcp://127.0.0.1:30001"
        mock_client._client.get.assert_called_once_with(
            "http://localhost:8000/v1/network/connection_info",
        )

    @pytest.mark.asyncio
    async def test_non_200_returns_error_payload(self, mock_client):
        mock_response = MagicMock()
        mock_response.status_code = 500
        mock_response.text = "boom"
        mock_client._client.get.return_value = mock_response

        result = await mock_client.get_network_connection_info()

        assert result["error"] == "HTTP 500"
        assert result["endpoint"] == "/v1/network/connection_info"


class TestLoadGenomeFromFileTool:
    """MCP tool that provisions a genome from a local file path."""

    @pytest.mark.asyncio
    async def test_uploads_file_and_returns_summary(self, monkeypatch, tmp_path):
        from feagi_mcp import server

        genome = {
            "genome_title": "iris_classifier",
            "blueprint": {"iv00_C": {}, "o____C": {}},
        }
        genome_file = tmp_path / "iris.genome"
        genome_file.write_text(json.dumps(genome), encoding="utf-8")

        captured = {}

        async def fake_upload(data):
            captured["data"] = data
            return {"success": True, "cortical_area_count": 2}

        monkeypatch.setattr(server.feagi, "upload_genome", fake_upload)

        result = await server.load_genome_from_file(str(genome_file))

        assert result["success"] is True
        assert result["genome_title"] == "iris_classifier"
        assert result["cortical_area_count"] == 2
        assert result["upload_result"]["success"] is True
        # The full genome was uploaded, not just the summary.
        assert captured["data"] == genome

    @pytest.mark.asyncio
    async def test_missing_file_returns_error_without_uploading(self, monkeypatch, tmp_path):
        from feagi_mcp import server

        called = {"uploaded": False}

        async def fake_upload(_data):
            called["uploaded"] = True
            return {"success": True}

        monkeypatch.setattr(server.feagi, "upload_genome", fake_upload)

        result = await server.load_genome_from_file(str(tmp_path / "missing.genome"))

        assert result["success"] is False
        assert result["error"] == "file_not_found"
        assert called["uploaded"] is False

    @pytest.mark.asyncio
    async def test_json_extension_is_rejected(self, tmp_path):
        from feagi_mcp import server

        genome_file = tmp_path / "legacy.json"
        genome_file.write_text("{}", encoding="utf-8")

        result = await server.load_genome_from_file(str(genome_file))

        assert result["success"] is False
        assert result["error"] == "invalid_extension"

    @pytest.mark.asyncio
    async def test_invalid_json_returns_error_without_uploading(self, monkeypatch, tmp_path):
        from feagi_mcp import server

        called = {"uploaded": False}

        async def fake_upload(_data):
            called["uploaded"] = True
            return {"success": True}

        monkeypatch.setattr(server.feagi, "upload_genome", fake_upload)

        bad_file = tmp_path / "bad.genome"
        bad_file.write_text("{ not valid json", encoding="utf-8")

        result = await server.load_genome_from_file(str(bad_file))

        assert result["success"] is False
        assert result["error"] == "invalid_json"
        assert called["uploaded"] is False


class TestLoadGenomeTimeoutPostCheck:
    """Upload request times out client-side; success depends on the health post-check."""

    @staticmethod
    def _setup(monkeypatch, tmp_path, healths):
        from feagi_mcp import server

        genome_file = tmp_path / "g.genome"
        genome_file.write_text(json.dumps({"blueprint": {"a": {}}}), encoding="utf-8")

        async def fake_upload(_data):
            return {"error": "ReadTimeout", "success": False, "client_timeout": True}

        seq = iter(healths)

        async def fake_health():
            return next(seq)

        async def no_sleep(_s):
            return None

        monkeypatch.setattr(server.feagi, "upload_genome", fake_upload)
        monkeypatch.setattr(server.feagi, "health_check", fake_health)
        monkeypatch.setattr(server.asyncio, "sleep", no_sleep)
        monkeypatch.setattr(server.config, "genome_upload_confirm_timeout_seconds", 0.0)
        return server, genome_file

    @pytest.mark.asyncio
    async def test_timeout_then_ready_is_success(self, monkeypatch, tmp_path):
        ready = {
            "genome_num": 2,
            "status": "ok",
            "brain_readiness": True,
            "burst_engine": True,
            "cortical_area_count": 5,
            "genome_validity": True,
        }
        server, f = self._setup(monkeypatch, tmp_path, [{**ready, "genome_num": 1}, ready])
        result = await server.load_genome_from_file(str(f))
        assert result["success"] is True
        assert result["upload_timed_out"] is True
        assert result["confirmed_by_post_check"] is True
        assert result["post_check"]["burst_engine_running"] is True
        assert result["post_check"]["genome_num_before"] == 1
        assert result["post_check"]["genome_num_after"] == 2

    @pytest.mark.asyncio
    async def test_timeout_ready_but_genome_num_unchanged_is_failure(self, monkeypatch, tmp_path):
        ready = {
            "status": "ok",
            "brain_readiness": True,
            "burst_engine": True,
            "cortical_area_count": 5,
            "genome_validity": True,
            "genome_num": 1,
        }
        server, f = self._setup(monkeypatch, tmp_path, [ready, ready])
        result = await server.load_genome_from_file(str(f))
        assert result["success"] is False
        assert result["post_check"]["genome_change_verified"] is True

    @pytest.mark.asyncio
    async def test_timeout_never_ready_is_failure(self, monkeypatch, tmp_path):
        stopped = {
            "status": "ok",
            "brain_readiness": False,
            "burst_engine": False,
            "cortical_area_count": 5,
            "genome_validity": True,
        }
        server, f = self._setup(monkeypatch, tmp_path, [stopped, stopped])
        result = await server.load_genome_from_file(str(f))
        assert result["success"] is False
        assert result["confirmed_by_post_check"] is False
        assert "not_confirmed" in result["error"]
        assert result["post_check"]["burst_engine_running"] is False


class TestUploadConnectomeTimeoutPostCheck:
    """upload_connectome mirrors upload_genome's timeout confirmation."""

    READY = {
        "genome_num": 2,
        "status": "ok",
        "brain_readiness": True,
        "burst_engine": True,
        "cortical_area_count": 5,
        "genome_validity": True,
    }

    @staticmethod
    def _setup(monkeypatch, upload_result, healths):
        from feagi_mcp import server

        async def fake_upload(_path):
            return upload_result

        seq = iter(healths)
        calls = {"health": 0}

        async def fake_health():
            calls["health"] += 1
            return next(seq)

        async def no_sleep(_s):
            return None

        monkeypatch.setattr(server.feagi, "upload_connectome", fake_upload)
        monkeypatch.setattr(server.feagi, "health_check", fake_health)
        monkeypatch.setattr(server.asyncio, "sleep", no_sleep)
        monkeypatch.setattr(server.config, "genome_upload_confirm_timeout_seconds", 0.0)
        return server, calls

    TIMEOUT = {"error": "ReadTimeout", "success": False, "client_timeout": True}

    @pytest.mark.asyncio
    async def test_timeout_then_ready_is_success(self, monkeypatch):
        server, _ = self._setup(
            monkeypatch, self.TIMEOUT, [{**self.READY, "genome_num": 1}, self.READY]
        )
        result = await server.upload_connectome("/x.connectome")
        assert result["success"] is True
        assert result["upload_timed_out"] is True
        assert result["confirmed_by_post_check"] is True
        assert "error" not in result
        assert len(json.dumps(result)) < 2048

    @pytest.mark.asyncio
    async def test_timeout_genome_num_unchanged_is_failure(self, monkeypatch):
        ready = {**self.READY, "genome_num": 1}
        server, _ = self._setup(monkeypatch, self.TIMEOUT, [ready, ready])
        result = await server.upload_connectome("/x.connectome")
        assert result["success"] is False
        assert result["confirmed_by_post_check"] is False
        assert "not_confirmed" in result["error"]
        assert len(json.dumps(result)) < 2048

    @pytest.mark.asyncio
    async def test_ok_response_is_success_without_post_check(self, monkeypatch):
        server, calls = self._setup(
            monkeypatch, {"message": "Connectome imported successfully"}, [self.READY]
        )
        result = await server.upload_connectome("/x.connectome")
        assert result["success"] is True
        assert "post_check" not in result
        assert calls["health"] == 1  # pre-read only
        assert len(json.dumps(result)) < 2048

    @pytest.mark.asyncio
    async def test_http_500_is_failure(self, monkeypatch):
        server, _ = self._setup(
            monkeypatch,
            {"error": "HTTP 500", "message": "boom", "success": False},
            [self.READY],
        )
        result = await server.upload_connectome("/x.connectome")
        assert result["success"] is False
        assert "post_check" not in result


class TestGetAgentConnectionEndpointsTool:
    """MCP tool that surfaces ZMQ endpoints + burst rate for the remote runtime."""

    @pytest.mark.asyncio
    async def test_derives_remote_runtime_block(self, monkeypatch):
        from feagi_mcp import server

        async def fake_connection_info():
            return {
                "zmq": {
                    "enabled": True,
                    "endpoints": {
                        "registration": "tcp://127.0.0.1:30001",
                        "sensory": "tcp://127.0.0.1:5558",
                        "motor": "tcp://127.0.0.1:5564",
                    },
                },
                "stream_status": {"zmq_data_streams_started": True},
            }

        async def fake_burst_status():
            return {"active": True, "paused": False, "frequency_hz": 15.0}

        monkeypatch.setattr(server.feagi, "get_network_connection_info", fake_connection_info)
        monkeypatch.setattr(server.feagi, "get_burst_engine_status", fake_burst_status)

        result = await server.get_agent_connection_endpoints()

        remote = result["remote_runtime"]
        assert remote["registration_endpoint"] == "tcp://127.0.0.1:30001"
        assert remote["sensory_endpoint"] == "tcp://127.0.0.1:5558"
        assert remote["motor_endpoint"] == "tcp://127.0.0.1:5564"
        assert remote["burst_frequency_hz"] == 15.0
        assert remote["zmq_enabled"] is True
        assert remote["data_streams_started"] is True

    @pytest.mark.asyncio
    async def test_tolerates_connection_info_error(self, monkeypatch):
        from feagi_mcp import server

        async def fake_connection_info():
            return {"error": "HTTP 500", "endpoint": "/v1/network/connection_info"}

        async def fake_burst_status():
            return {"frequency_hz": 15.0}

        monkeypatch.setattr(server.feagi, "get_network_connection_info", fake_connection_info)
        monkeypatch.setattr(server.feagi, "get_burst_engine_status", fake_burst_status)

        result = await server.get_agent_connection_endpoints()

        assert result["connection_info"]["error"] == "HTTP 500"
        # Endpoints unknown, but burst rate still surfaced.
        assert result["remote_runtime"]["registration_endpoint"] is None
        assert result["remote_runtime"]["burst_frequency_hz"] == 15.0


class TestFireLedgerWindowConfigTool:
    """MCP tool for FireLedger per-area window diagnostics."""

    @pytest.mark.asyncio
    async def test_server_get_fire_ledger_areas_window_config(self, monkeypatch):
        from feagi_mcp import server

        expected = {
            "total_configured_areas": 2,
            "default_window_size": 20,
            "areas": {"bWFhYV9fX0M=": 3, "bXNkZl9fX1I=": 3},
        }

        async def fake_get_fire_ledger_areas_window_config():
            return expected

        monkeypatch.setattr(
            server.feagi,
            "get_fire_ledger_areas_window_config",
            fake_get_fire_ledger_areas_window_config,
        )

        result = await server.get_fire_ledger_areas_window_config()
        assert result == expected


class TestRenameMorphology:
    """Dedicated MCP tool for PUT /v1/morphology/rename."""

    @pytest.mark.asyncio
    async def test_rename_morphology_success(self, mock_client):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "status": "success",
            "old_morphology_id": "rule_a",
            "new_morphology_id": "rule_b",
        }
        mock_client._client.put.return_value = mock_response

        result = await mock_client.rename_morphology("rule_a", "rule_b")

        assert result["status"] == "success"
        assert result["new_morphology_id"] == "rule_b"
        mock_client._client.put.assert_awaited_once()
        call_kwargs = mock_client._client.put.await_args.kwargs
        assert call_kwargs["json"] == {
            "old_morphology_id": "rule_a",
            "new_morphology_id": "rule_b",
        }

    @pytest.mark.asyncio
    async def test_rename_morphology_strips_whitespace(self, mock_client):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"status": "success"}
        mock_client._client.put.return_value = mock_response

        await mock_client.rename_morphology("  old  ", "  new  ")

        call_kwargs = mock_client._client.put.await_args.kwargs
        assert call_kwargs["json"]["old_morphology_id"] == "old"
        assert call_kwargs["json"]["new_morphology_id"] == "new"

    @pytest.mark.asyncio
    async def test_rename_morphology_http_error(self, mock_client):
        mock_response = MagicMock()
        mock_response.status_code = 404
        mock_response.text = "not found"
        mock_client._client.put.return_value = mock_response

        result = await mock_client.rename_morphology("missing", "new_name")

        assert result["success"] is False
        assert "HTTP 404" in result["error"]

    @pytest.mark.asyncio
    async def test_server_rename_morphology_tool(self, monkeypatch):
        from feagi_mcp import server

        async def fake_rename(old_id: str, new_id: str):
            return {
                "status": "success",
                "old_morphology_id": old_id,
                "new_morphology_id": new_id,
            }

        monkeypatch.setattr(server.feagi, "rename_morphology", fake_rename)

        result = await server.rename_morphology("x", "y")

        assert result["new_morphology_id"] == "y"


class TestGetMorphology:
    """Single-morphology fetch via POST /v1/morphology/morphology_properties."""

    @pytest.mark.asyncio
    async def test_omits_parameters_by_default(self, mock_client):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "morphology_name": "babble_sit",
            "type": "patterns",
            "class": "custom",
            "parameters": {"patterns": [[[x, "*", "*"], ["?", "?", 0]] for x in range(10)]},
        }
        mock_client._client.post.return_value = mock_response

        result = await mock_client.get_morphology("babble_sit")

        assert result["success"] is True
        assert result["name"] == "babble_sit"
        assert result["pattern_count"] == 10
        assert "parameters" not in result
        assert result["judgment"]["reject"] is True
        assert result["judgment"]["compact_form"]["parameters"]["patterns"] == [
            [["0..9", "*", "*"], ["?", "?", 0]]
        ]
        mock_client._client.post.assert_awaited_once()
        assert mock_client._client.get.await_count == 0
        call_kwargs = mock_client._client.post.await_args.kwargs
        assert call_kwargs["json"] == {"morphology_name": "babble_sit"}

    @pytest.mark.asyncio
    async def test_include_parameters_returns_rows(self, mock_client):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "morphology_name": "babble_sit",
            "type": "patterns",
            "class": "custom",
            "parameters": {"patterns": [[[0, "*", "*"], ["?", "?", 0]]]},
        }
        mock_client._client.post.return_value = mock_response

        result = await mock_client.get_morphology("babble_sit", include_parameters=True)

        assert result["parameters"]["patterns"] == [[[0, "*", "*"], ["?", "?", 0]]]

    @pytest.mark.asyncio
    async def test_compact_rule_includes_parameters_by_default(self, mock_client):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "morphology_name": "Color Extractor",
            "type": "patterns",
            "class": "custom",
            "parameters": {
                "patterns": [
                    [["*", "*", 0], [0, 0, "*"]],
                    [["*", "*", 1], [1, 0, "*"]],
                    [["*", "*", 2], [2, 0, "*"]],
                ]
            },
        }
        mock_client._client.post.return_value = mock_response

        result = await mock_client.get_morphology("Color Extractor")

        assert result["success"] is True
        assert result["pattern_count"] == 3
        assert result["judgment"]["reject"] is False
        assert result["parameters"]["patterns"][0] == [["*", "*", 0], [0, 0, "*"]]

    @pytest.mark.asyncio
    async def test_empty_name_skips_http(self, mock_client):
        result = await mock_client.get_morphology("   ")
        assert result["error"] == "invalid_input"
        mock_client._client.post.assert_not_called()

    @pytest.mark.asyncio
    async def test_http_error(self, mock_client):
        mock_response = MagicMock()
        mock_response.status_code = 404
        mock_response.text = "not found"
        mock_client._client.post.return_value = mock_response

        result = await mock_client.get_morphology("missing")

        assert result["success"] is False
        assert "HTTP 404" in result["error"]

    @pytest.mark.asyncio
    async def test_server_get_morphology_tool(self, monkeypatch):
        from feagi_mcp import server

        async def fake_get(name: str, include_parameters: bool = False):
            return {"name": name, "include_parameters": include_parameters, "success": True}

        monkeypatch.setattr(server.feagi, "get_morphology", fake_get)

        result = await server.get_morphology("babble_sit", include_parameters=True)
        assert result["name"] == "babble_sit"
        assert result["include_parameters"] is True


class TestUpdateMorphology:
    """PUT /v1/morphology/morphology with the same compactness gate as create."""

    @pytest.mark.asyncio
    async def test_update_morphology_success(self, mock_client):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"status": "success"}
        mock_client._client.put.return_value = mock_response

        result = await mock_client.update_morphology(
            "babble_sit",
            "patterns",
            {"patterns": [[["0..7", "*", "*"], ["?", "?", 0]]]},
        )

        assert result["status"] == "success"
        mock_client._client.put.assert_awaited_once()
        call_kwargs = mock_client._client.put.await_args.kwargs
        assert call_kwargs["json"]["morphology_name"] == "babble_sit"
        assert call_kwargs["json"]["morphology_parameters"]["patterns"][0][0][0] == "0..7"

    @pytest.mark.asyncio
    async def test_update_morphology_rejects_enumerated_dump(self, mock_client):
        patterns = [[[x, "*", "*"], ["?", "?", 0]] for x in range(10)]
        result = await mock_client.update_morphology(
            "babble_sit",
            "patterns",
            {"patterns": patterns},
        )
        assert result["error"] == "invalid_connectivity_rule"
        mock_client._client.put.assert_not_called()
        assert result["judgment"]["compact_form"]["parameters"]["patterns"] == [
            [["0..9", "*", "*"], ["?", "?", 0]]
        ]

    @pytest.mark.asyncio
    async def test_update_morphology_strips_name(self, mock_client):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"status": "success"}
        mock_client._client.put.return_value = mock_response

        await mock_client.update_morphology(
            "  babble_sit  ",
            "patterns",
            {"patterns": [[[0, "*", "*"], ["?", "?", 0]]]},
        )
        assert mock_client._client.put.await_args.kwargs["json"]["morphology_name"] == "babble_sit"

    @pytest.mark.asyncio
    async def test_server_update_morphology_tool(self, monkeypatch):
        from feagi_mcp import server

        async def fake_update(name: str, morph_type: str, parameters: dict):
            return {"status": "success", "name": name, "type": morph_type, "parameters": parameters}

        monkeypatch.setattr(server.feagi, "update_morphology", fake_update)

        result = await server.update_morphology(
            "babble_sit",
            "patterns",
            {"patterns": [[["0..7", "*", "*"], ["?", "?", 0]]]},
        )
        assert result["status"] == "success"
        assert result["name"] == "babble_sit"


class TestBuildReflexMappingDelayValidation:
    """Gap 1: a zero axonal delay is rejected before any morphology is created."""

    @pytest.mark.asyncio
    async def test_zero_delay_rejected_without_creating_morphology(self, mock_client):
        mock_client.create_morphology = AsyncMock()
        mock_client.update_cortical_mapping = AsyncMock()

        result = await mock_client.build_reflex_mapping(
            src_area_id="aWNudAEAAAA=",
            dst_area_id="b2NudAEAAAA=",
            morphology_name="reflex",
            voxel_mappings=[{"src": [0, 0, 0], "dst": [0, 0, 0]}],
            postsynaptic_current_multiplier=50,
            synaptic_delay_bursts=0,
        )

        assert "error" in result
        assert "synaptic_delay_bursts must be >= 1" in result["error"]
        mock_client.create_morphology.assert_not_awaited()
        mock_client.update_cortical_mapping.assert_not_awaited()


class TestCreateCorticalAreaPlacement:
    """Gap 3: requested vs actual placement is surfaced, not silently discarded."""

    @pytest.mark.asyncio
    async def test_relocation_reported(self, mock_client):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "cortical_id": "aWNudAEAAAA=",
            "areas": [{"cortical_id": "aWNudAEAAAA=", "coordinates_3d": [160, 0, -30]}],
        }
        mock_client._client.post.return_value = mock_response

        result = await mock_client.create_cortical_area(
            name="Iris_Count_Input",
            cortical_type="IPU",
            dimensions=[3, 1, 10],
            position=[50, 0, 0],
            cortical_id="icnt",
            data_type_configs_by_subunit={"0": 1},
            per_device_dimensions=[3, 1, 10],
        )

        assert result["placement"]["requested"] == [50, 0, 0]
        assert result["placement"]["actual"] == [160, 0, -30]
        assert result["placement"]["relocated"] is True


class TestCreateIoAreaForUnit:
    """Gap 2: the unit area is created and its id is taken from FEAGI."""

    @pytest.mark.asyncio
    async def test_takes_the_count_input_id_from_the_reply(self, mock_client):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "cortical_id": "AfvvvwAQg_4=",
            "areas": [{"cortical_id": "AfvvvwAQg_4=", "subunit_id": 0, "extra": "x" * 30_000}],
        }
        mock_client._client.post.return_value = mock_response

        mock_client.update_cortical_area = AsyncMock(return_value={"success": True})
        result = await mock_client.create_io_area_for_unit(
            name="Iris_Count_Input",
            subtype="icnt",
            channels=3,
            depth=10,
        )

        assert result["cortical_id"] == "AfvvvwAQg_4="
        assert len(json.dumps(result)) < 20_000
        assert result["config_flag"] == 1
        assert result["cortical_type"] == "IPU"

    @pytest.mark.asyncio
    async def test_height_sets_per_device_y_extent(self, mock_client):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "cortical_id": "AfvvvwAQg_4=",
            "areas": [{"cortical_id": "AfvvvwAQg_4=", "subunit_id": 0}],
        }
        mock_client._client.post.return_value = mock_response

        await mock_client.create_io_area_for_unit(
            name="img",
            subtype="iimg",
            variant="cartesian_plane",
            channels=28,
            depth=3,
            height=28,
        )

        body = mock_client._client.post.call_args.kwargs["json"]
        assert body["per_device_dimensions"] == [28, 28, 3]

    @pytest.mark.asyncio
    async def test_invalid_subtype_does_not_create(self, mock_client):
        mock_client._client.post = AsyncMock()
        result = await mock_client.create_io_area_for_unit(
            name="bad",
            subtype="nope_too_long",
            channels=3,
            depth=10,
        )
        assert result["error"] == "invalid_io_unit"
        mock_client._client.post.assert_not_awaited()


class TestProbeAreaResponse:
    """Gap 4: stimulate-then-observe detects whether a connection drives the target."""

    @pytest.mark.asyncio
    async def test_detects_response_from_fire_count_increase(self, mock_client):
        mock_client.monitor_activity = AsyncMock(
            side_effect=[
                {
                    "lifetime_stats": {"max_consecutive_fire_count": 0},
                    "firing_statistics": {"total_spikes": 0},
                },
                {
                    "lifetime_stats": {"max_consecutive_fire_count": 4},
                    "firing_statistics": {"total_spikes": 3},
                },
            ]
        )
        mock_client.stimulate_area_batch = AsyncMock(return_value={"success": True})

        result = await mock_client.probe_area_response(
            stimulus_area="aWNudAEAAAA=",
            stimulus_voxels=[[0, 0, 9]],
            observe_area="b2NudAEAAAA=",
            settle_ms=1,
        )

        assert result["responded"] is True
        assert result["spikes_before"] == 0
        assert result["spikes_after"] == 3
        assert result["delta_max_consecutive_fire_count"] == 4

    @pytest.mark.asyncio
    async def test_busy_area_with_flat_counter_still_responds_on_spikes(self, mock_client):
        mock_client.monitor_activity = AsyncMock(
            side_effect=[
                {
                    "lifetime_stats": {"max_consecutive_fire_count": 900},
                    "firing_statistics": {"total_spikes": 5},
                },
                {
                    "lifetime_stats": {"max_consecutive_fire_count": 900},
                    "firing_statistics": {"total_spikes": 9},
                },
            ]
        )
        mock_client.stimulate_area_batch = AsyncMock(return_value={"success": True})
        result = await mock_client.probe_area_response(
            stimulus_area="a", stimulus_voxels=[[0, 0, 0]], observe_area="b", settle_ms=1
        )
        assert result["responded"] is True
        assert result["delta_max_consecutive_fire_count"] == 0

    @pytest.mark.asyncio
    async def test_no_response_when_counter_unchanged(self, mock_client):
        mock_client.monitor_activity = AsyncMock(
            side_effect=[
                {
                    "lifetime_stats": {"max_consecutive_fire_count": 2},
                    "firing_statistics": {"total_spikes": 4},
                },
                {
                    "lifetime_stats": {"max_consecutive_fire_count": 2},
                    "firing_statistics": {"total_spikes": 4},
                },
            ]
        )
        mock_client.stimulate_area_batch = AsyncMock(return_value={"success": True})

        result = await mock_client.probe_area_response(
            stimulus_area="aWNudAEAAAA=",
            stimulus_voxels=[[0, 0, 9]],
            observe_area="b2NudAEAAAA=",
            settle_ms=1,
        )

        assert result["responded"] is False
        assert result["delta_max_consecutive_fire_count"] == 0

    @pytest.mark.asyncio
    async def test_stimulation_failure_short_circuits(self, mock_client):
        mock_client.monitor_activity = AsyncMock(
            return_value={"lifetime_stats": {"max_consecutive_fire_count": 0}}
        )
        mock_client.stimulate_area_batch = AsyncMock(
            return_value={"success": False, "error": "HTTP 400"}
        )

        result = await mock_client.probe_area_response(
            stimulus_area="aWNudAEAAAA=",
            stimulus_voxels=[[0, 0, 9]],
            observe_area="b2NudAEAAAA=",
            settle_ms=1,
        )

        assert result["error"] == "stimulation_failed"


def _put_response(status: int, body: Any = None, text: str = "") -> MagicMock:
    response = MagicMock()
    response.status_code = status
    response.text = text
    response.json.return_value = body
    return response


class TestResetWeightsRoutes:
    """Native weight-reset routes (cortical_mapping and cortical_area reset_weights)."""

    @pytest.mark.asyncio
    async def test_mapping_native_success(self, mock_client):
        body = {
            "src_cortical_area": "A",
            "dst_cortical_area": "B",
            "synapses_reset": 12,
            "weight": 1.0,
        }
        mock_client._client.put.return_value = _put_response(200, body)
        result = await mock_client.reset_mapping_weights_native("A", "B")
        assert result["synapses_reset"] == 12
        call = mock_client._client.put.await_args
        assert call.args[0].endswith("/v1/cortical_mapping/reset_weights")
        assert call.kwargs["json"] == {"src_cortical_area": "A", "dst_cortical_area": "B"}

    @pytest.mark.asyncio
    async def test_mapping_route_missing_vs_missing_mapping(self, mock_client):
        mock_client._client.put.return_value = _put_response(405, text="")
        assert (await mock_client.reset_mapping_weights_native("A", "B"))["route_missing"] is True
        mock_client._client.put.return_value = _put_response(404, text="")
        assert (await mock_client.reset_mapping_weights_native("A", "B"))["route_missing"] is True
        mock_client._client.put.return_value = _put_response(
            404, text='{"message":"mapping A->B not found"}'
        )
        result = await mock_client.reset_mapping_weights_native("A", "B")
        assert "route_missing" not in result
        assert "HTTP 404" in result["error"]

    @pytest.mark.asyncio
    async def test_set_plasticity_frozen_puts_request_body(self, mock_client):
        body = {"src_cortical_area": "A", "dst_cortical_area": "B", "frozen": True}
        mock_client._client.put.return_value = _put_response(200, body)
        result = await mock_client.set_mapping_plasticity_frozen("A", "B", True)
        assert result["frozen"] is True
        call = mock_client._client.put.await_args
        assert call.args[0].endswith("/v1/cortical_mapping/plasticity_frozen")
        assert call.kwargs["json"] == {
            "src_cortical_area": "A",
            "dst_cortical_area": "B",
            "frozen": True,
        }

    @pytest.mark.asyncio
    async def test_set_plasticity_frozen_reports_http_error_without_fallback(self, mock_client):
        mock_client._client.put.return_value = _put_response(404, text="not found")
        result = await mock_client.set_mapping_plasticity_frozen("A", "B", True)
        assert result["error"] == "HTTP 404"
        mock_client._client.put.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_get_plasticity_frozen_reads_query(self, mock_client):
        body = {"src_cortical_area": "A", "dst_cortical_area": "B", "frozen": None}
        mock_client._client.get.return_value = _put_response(200, body)
        result = await mock_client.get_mapping_plasticity_frozen("A", "B")
        assert result["frozen"] is None
        call = mock_client._client.get.await_args
        assert call.args[0].endswith("/v1/cortical_mapping/plasticity_frozen")
        assert call.kwargs["params"] == {"src_cortical_area": "A", "dst_cortical_area": "B"}
        mock_client._client.get.return_value = _put_response(400, text="bad")
        assert (await mock_client.get_mapping_plasticity_frozen("A", "B"))["error"] == "HTTP 400"

    @pytest.mark.asyncio
    async def test_set_memory_area_learning_frozen_puts_body(self, mock_client):
        mock_client._client.put.return_value = _put_response(
            200, {"cortical_area": "m_a", "frozen": True}
        )
        result = await mock_client.set_memory_area_learning_frozen("m_a", True)
        assert result["frozen"] is True
        call = mock_client._client.put.await_args
        assert call.args[0].endswith("/v1/cortical_area/learning_frozen")
        assert call.kwargs["json"] == {"cortical_area": "m_a", "frozen": True}
        mock_client._client.put.return_value = _put_response(400, text="not memory")
        assert (await mock_client.set_memory_area_learning_frozen("c_a", True))["error"] == (
            "HTTP 400"
        )

    @pytest.mark.asyncio
    async def test_get_learning_frozen_reads_bulk_route(self, mock_client):
        body = {"memory_areas": ["m_a"], "mappings": [["A", "B"]]}
        mock_client._client.get.return_value = _put_response(200, body)
        result = await mock_client.get_learning_frozen()
        assert result == body
        assert mock_client._client.get.await_args.args[0].endswith("/v1/connectome/learning_frozen")

    @pytest.mark.asyncio
    async def test_area_incoming_weights(self, mock_client):
        body = {"results": [{"cortical_id": "A", "mappings_reset": 2, "synapses_reset": 40}]}
        mock_client._client.put.return_value = _put_response(200, body)
        result = await mock_client.reset_area_incoming_weights(["A"])
        assert result["results"][0]["synapses_reset"] == 40
        call = mock_client._client.put.await_args
        assert call.args[0].endswith("/v1/cortical_area/reset_weights")
        assert call.kwargs["json"] == {"area_list": ["A"]}

    @pytest.mark.asyncio
    async def test_area_incoming_weights_http_error(self, mock_client):
        mock_client._client.put.return_value = _put_response(404, text="no route")
        result = await mock_client.reset_area_incoming_weights(["A"])
        assert "HTTP 404" in result["error"]


class TestReflexMappingExistingMorphology:
    """replace_existing updates a morphology whose name is already taken instead of 409."""

    @staticmethod
    def _call(client, **kw):
        return client.build_reflex_mapping(
            src_area_id="aWNudAEAAAA=",
            dst_area_id="b2NudAEAAAA=",
            morphology_name="reflex",
            voxel_mappings=[{"src": [0, 0, 0], "dst": [0, 0, 0]}],
            postsynaptic_current_multiplier=1,
            **kw,
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize("mapped", [False, True])
    async def test_existing_name_is_updated_in_place(self, mock_client, mapped):
        mock_client.create_morphology = AsyncMock(
            return_value={"error": "HTTP 409", "message": "morphology already exists"}
        )
        mock_client.update_morphology = AsyncMock(return_value={"success": True})
        mock_client.get_cortical_mapping = AsyncMock(
            return_value={"rules": [{"morphology_id": "reflex"}] if mapped else []}
        )
        mock_client.update_cortical_mapping = AsyncMock(return_value={"message": "ok"})

        result = await self._call(mock_client, replace_existing=True)

        assert "error" not in result
        mock_client.update_morphology.assert_awaited_once()
        mock_client.update_cortical_mapping.assert_awaited_once()
        sent = mock_client.update_cortical_mapping.await_args.kwargs["mapping_rules"]
        assert [r["morphology_id"] for r in sent] == ["reflex"]

    @pytest.mark.asyncio
    async def test_conflict_without_replace_existing_still_errors(self, mock_client):
        mock_client.create_morphology = AsyncMock(
            return_value={"error": "HTTP 409", "message": "already exists"}
        )
        mock_client.update_morphology = AsyncMock()
        mock_client.update_cortical_mapping = AsyncMock()

        result = await self._call(mock_client)

        assert result["error"] == "create_morphology_failed"
        mock_client.update_morphology.assert_not_awaited()
        mock_client.update_cortical_mapping.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_bad_ltp_creates_no_orphan_morphology(self, mock_client):
        mock_client.create_morphology = AsyncMock()
        result = await self._call(mock_client, ltp_multiplier=500)
        assert "ltp_multiplier" in result["error"]
        mock_client.create_morphology.assert_not_awaited()


class TestMoveIoAreaGroups:
    """move_io_area_groups client method."""

    @pytest.mark.asyncio
    async def test_success_and_body(self, mock_client):
        resp = MagicMock(status_code=200)
        resp.json.return_value = {"moved": [{"old_id": "A", "new_id": "B"}]}
        mock_client._client.post.return_value = resp
        result = await mock_client.move_io_area_groups(
            [{"cortical_id": "A", "group_id": 2}], "agent1"
        )
        assert result["moved"][0]["new_id"] == "B"
        body = mock_client._client.post.call_args.kwargs["json"]
        assert body["requester_agent_id"] == "agent1"

    @pytest.mark.asyncio
    async def test_409(self, mock_client):
        mock_client._client.post.return_value = MagicMock(status_code=409, text="occupied")
        result = await mock_client.move_io_area_groups([{"cortical_id": "A", "group_id": 2}])
        assert result["error"] == "HTTP 409" and "nothing moved" in result["message"]

    @pytest.mark.asyncio
    async def test_404(self, mock_client):
        mock_client._client.post.return_value = MagicMock(status_code=404, text="")
        result = await mock_client.move_io_area_groups([{"cortical_id": "A", "group_id": 2}])
        assert "does not support move_groups yet" in result["message"]


@pytest.mark.asyncio
async def test_read_io_area_fields_fills_the_percentage_kind_from_the_template() -> None:
    client = FeagiClient()
    client.fetch_cortical_area_properties = AsyncMock(  # type: ignore[method-assign]
        return_value={
            "cortical_group": "OPU",
            "cortical_subtype": "omot",
            "unit_id": 1,
            "subunit_id": 0,
            "coding_signage": "Percentage Signed",
            "encoding_type": "Absolute",
            "encoding_format": "Linear",
        }
    )
    client.get_cortical_template = AsyncMock(  # type: ignore[method-assign]
        return_value={
            "omot": {"subunits": {"0": {"supported_data_types": [{"variant": "SignedPercentage"}]}}}
        }
    )
    out = await client.read_io_area_fields("AfvvvwAQg_4=")
    assert out["kind"] == "SignedPercentage" and out["cortical_unit_index"] == 1
    assert len(json.dumps(out)) < 20_000


@pytest.mark.asyncio
async def test_read_io_area_fields_passes_a_refusal_through() -> None:
    client = FeagiClient()
    client.fetch_cortical_area_properties = AsyncMock(  # type: ignore[method-assign]
        return_value={"error": "HTTP 400", "message": "CorticalAreaNotFound"}
    )
    out = await client.read_io_area_fields("AfvvvwAQg_4=")
    assert out["ok"] is False and out["message"] == "CorticalAreaNotFound"


@pytest.mark.asyncio
async def test_unit_create_sends_the_coding_without_subunit_bits() -> None:
    client = FeagiClient()
    client.create_cortical_area = AsyncMock(  # type: ignore[method-assign]
        return_value={"error": "stop here"}
    )
    out = await client.create_io_area_for_unit(
        name="servo",
        subtype="opse",
        channels=1,
        depth=20,
        framing="incremental",
        subunit_index=1,
    )
    sent = client.create_cortical_area.call_args.kwargs["data_type_configs_by_subunit"]
    assert sent == {"1": 1 | (1 << 8)} and out["error"] == "create_failed"


@pytest.mark.asyncio
async def test_unit_area_that_already_exists_is_found_by_its_unit_fields() -> None:
    client = FeagiClient()
    client.create_cortical_area = AsyncMock(  # type: ignore[method-assign]
        return_value={"cortical_id": "", "areas": []}
    )
    base = {"cortical_group": "IPU", "cortical_subtype": "icnt", "subunit_id": 0}
    client.list_cortical_areas = AsyncMock(  # type: ignore[method-assign]
        return_value=[
            {**base, "cortical_id": "AkKxqwAQg_4=", "unit_id": 0},
            {**base, "cortical_id": "AfvvvwAQg_4=", "unit_id": 2},
        ]
    )
    client.update_cortical_area = AsyncMock(return_value={})  # type: ignore[method-assign]
    out = await client.create_io_area_for_unit(
        name="count", subtype="icnt", channels=3, depth=1, unit_index=2
    )
    assert out["cortical_id"] == "AfvvvwAQg_4="


@pytest.mark.asyncio
async def test_delete_modulator_force_unsubscribes_every_user_first() -> None:
    client = FeagiClient()
    calls: list[tuple[Any, ...]] = []

    def step(name: str, reply: dict[str, Any]) -> AsyncMock:
        async def run(*args: Any, **kwargs: Any) -> dict[str, Any]:
            calls.append((name, *args, kwargs.get("params")))
            return reply

        return AsyncMock(side_effect=run)

    client.modulator_usage = step(  # type: ignore[method-assign]
        "usage",
        {"areas": ["a1"], "mappings": [{"src": "s", "dst": "d"}, {"src": "s", "dst": "d"}]},
    )
    client.unsubscribe_area_modulator = step("area", {})  # type: ignore[method-assign]
    client.unsubscribe_mapping_modulator = step("mapping", {})  # type: ignore[method-assign]
    client._modulator_request = step("delete", {"message": "deleted"})  # type: ignore[method-assign]

    out = await client.delete_modulator("m1", force=True)

    assert [c[0] for c in calls] == ["usage", "area", "mapping", "delete"]
    assert calls[-1][-1] == {"modulator_id": "m1"}
    assert out["unsubscribed"] == {"areas": 1, "mappings": 1}


@pytest.mark.asyncio
async def test_delete_modulator_stops_when_an_unsubscribe_fails() -> None:
    client = FeagiClient()
    client.modulator_usage = AsyncMock(  # type: ignore[method-assign]
        return_value={"areas": ["a1", "a2"], "mappings": []}
    )
    client.unsubscribe_area_modulator = AsyncMock(  # type: ignore[method-assign]
        side_effect=[{}, {"error": "HTTP 400"}]
    )
    client._modulator_request = AsyncMock()  # type: ignore[method-assign]
    out = await client.delete_modulator("m1", force=True)
    assert out["error"] == "modulator_not_deleted"
    assert out["already_unsubscribed"]["areas"] == ["a1"]
    client._modulator_request.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_refused_mapping_is_the_error_of_build_reflex_mapping() -> None:
    client = FeagiClient()
    client.fetch_cortical_area_properties = AsyncMock(return_value={})  # type: ignore[method-assign]
    client.create_morphology = AsyncMock(return_value={"success": True})  # type: ignore[method-assign]
    client.get_cortical_mapping = AsyncMock(return_value={"rules": []})  # type: ignore[method-assign]
    refusal = {"error": "HTTP 400", "message": "morphology_scalar must be [1, 1, 1]"}
    client.update_cortical_mapping = AsyncMock(return_value=refusal)  # type: ignore[method-assign]
    out = await client.build_reflex_mapping(
        src_area_id="src",
        dst_area_id="dst",
        morphology_name="reflex",
        voxel_mappings=[{"src": [0, 0, 0], "dst": [0, 0, 0]}],
        postsynaptic_current_multiplier=1,
        morphology_scalar=[2, 1, 1],
    )
    assert out["error"] == "HTTP 400" and out["message"] == refusal["message"]
    assert len(json.dumps(out)) < 20_000
