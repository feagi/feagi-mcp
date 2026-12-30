"""Tests for MCP deficiency gap-filler tools and on-disk snapshot manager.

Covers:
* Runtime tap clients (motor / sensor snapshot, log tail).
* Burst engine control wrappers (counter, frequency, control, hold/resume).
* Neuron / synapse runtime inspection clients.
* Capabilities and batched monitoring helpers.
* SnapshotManager save/load/list/delete and label validation.
"""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch
from urllib.parse import quote

import httpx
import pytest

from feagi_mcp.feagi_client import (
    FeagiClient,
    filter_log_tail_records,
    mapping_rules_from_area_record,
    summarize_encoded_potentials,
    summarize_neuron_state_rows,
    summarize_synapse_edges,
)
from feagi_mcp.snapshots import SnapshotInfo, SnapshotManager, validate_label


@pytest.fixture
def mock_client() -> FeagiClient:
    """FeagiClient with a mocked HTTPX client."""
    client = FeagiClient()
    client._client = AsyncMock()
    return client


def _ok(json_payload):
    """Build a MagicMock that mimics a 200 httpx response."""
    response = MagicMock()
    response.status_code = 200
    response.json.return_value = json_payload
    return response


_MOTOR_PAYLOAD = {
    "burst_num": 7,
    "timestamp_ms": 1,
    "has_data": True,
    "total_areas": 1,
    "total_neurons": 3,
    "areas": [
        {
            "cortical_id": "b3B1AAA=",
            "cortical_idx": 4,
            "neuron_count": 3,
            "samples": [
                {"x": 0, "y": 0, "z": 0, "potential": 0.5},
                {"x": 1, "y": 0, "z": 0, "potential": 0.25},
                {"x": 0, "y": 0, "z": 1, "potential": 1.0},
            ],
        }
    ],
    "agents": [],
}


class TestRuntimeTaps:
    @pytest.mark.asyncio
    async def test_get_motor_snapshot_last_passes_filter(self, mock_client):
        mock_client._client.get.return_value = _ok(
            {
                "burst_num": 42,
                "timestamp_ms": 123,
                "has_data": True,
                "total_areas": 1,
                "total_neurons": 3,
                "areas": [],
                "agents": [],
            }
        )
        result = await mock_client.get_motor_snapshot_last(agent_id="mujoco-1")
        assert result["burst_num"] == 42
        call = mock_client._client.get.call_args
        assert call.kwargs["params"] == {"agent_id": "mujoco-1"}
        assert call.args[0].endswith("/v1/output/motor_snapshot/last")

    @pytest.mark.asyncio
    async def test_get_motor_snapshot_last_no_filter(self, mock_client):
        mock_client._client.get.return_value = _ok({"has_data": False})
        result = await mock_client.get_motor_snapshot_last()
        assert result["has_data"] is False
        assert result["summary_only"] is False
        assert result["areas_summary"] == []
        assert mock_client._client.get.call_args.kwargs["params"] is None

    @pytest.mark.asyncio
    async def test_get_motor_snapshot_last_client_default_keeps_areas(self, mock_client):
        mock_client._client.get.return_value = _ok(deepcopy(_MOTOR_PAYLOAD))
        result = await mock_client.get_motor_snapshot_last()
        assert result["areas"][0]["samples"][0]["potential"] == 0.5
        assert result["areas_summary"][0]["sample_count"] == 3
        assert result["summary_only"] is False

    @pytest.mark.asyncio
    async def test_get_motor_snapshot_last_summary_only_drops_areas(self, mock_client):
        mock_client._client.get.return_value = _ok(deepcopy(_MOTOR_PAYLOAD))
        result = await mock_client.get_motor_snapshot_last(summary_only=True)
        assert "areas" not in result
        assert result["summary_only"] is True
        assert result["burst_num"] == 7
        assert result["agents"] == []
        summary = result["areas_summary"][0]
        assert summary["cortical_id"] == "b3B1AAA="
        by_z = {row["z"]: row for row in summary["by_z"]}
        assert by_z[0]["n"] == 2
        assert by_z[0]["max"] == 0.5
        assert by_z[1]["n"] == 1

    @pytest.mark.asyncio
    async def test_get_motor_snapshot_last_http_error_unchanged(self, mock_client):
        response = MagicMock()
        response.status_code = 500
        response.text = "boom"
        mock_client._client.get.return_value = response
        result = await mock_client.get_motor_snapshot_last(summary_only=True)
        assert result == {"error": "HTTP 500", "message": "boom"}

    @pytest.mark.asyncio
    async def test_server_motor_snapshot_tool_defaults_to_summary(self, mock_client, monkeypatch):
        from feagi_mcp import server

        mock_client._client.get.side_effect = lambda *_args, **_kwargs: _ok(
            deepcopy(_MOTOR_PAYLOAD)
        )
        monkeypatch.setattr(server, "feagi", mock_client)
        result = await server.get_motor_snapshot_last(agent_id="a1", cortical_id="b3B1AAA=")
        assert result["summary_only"] is True
        assert "areas" not in result
        assert result["areas_summary"][0]["sample_count"] == 3
        params = mock_client._client.get.call_args.kwargs["params"]
        assert params == {"agent_id": "a1", "cortical_id": "b3B1AAA="}
        raw = await server.get_motor_snapshot_last(summary_only=False)
        assert raw["areas"][0]["samples"][0]["z"] == 0
        assert raw["areas_summary"][0]["sample_count"] == 3

    @pytest.mark.asyncio
    async def test_get_sensor_snapshot_last_filter(self, mock_client):
        mock_client._client.get.return_value = _ok({"has_data": True, "areas": []})
        result = await mock_client.get_sensor_snapshot_last(cortical_id="aXN2bQEAAAM=")
        assert result["has_data"] is True
        assert result["encoded_potential_stats"]["sample_count"] == 0
        assert result["encoded_potential_stats"]["analog_values_available"] is False
        assert result["summary_only"] is True
        assert "areas" not in result
        assert result["areas_summary"] == []
        params = mock_client._client.get.call_args.kwargs["params"]
        assert params == {"cortical_id": "aXN2bQEAAAM="}

    @pytest.mark.asyncio
    async def test_get_sensor_snapshot_last_summary_by_z(self, mock_client):
        mock_client._client.get.return_value = _ok(
            {
                "has_data": True,
                "total_neurons": 3,
                "areas": [
                    {
                        "cortical_id": "aWltZwkAAAA=",
                        "neuron_count": 3,
                        "samples": [
                            {"x": 0, "y": 0, "z": 1, "potential": 162.0},
                            {"x": 1, "y": 0, "z": 1, "potential": 162.0},
                            {"x": 0, "y": 0, "z": 2, "potential": 255.0},
                        ],
                    }
                ],
            }
        )
        result = await mock_client.get_sensor_snapshot_last(threshold=200.0)
        assert "areas" not in result
        summary = result["areas_summary"][0]
        assert summary["sample_count"] == 3
        by_z = {row["z"]: row for row in summary["by_z"]}
        assert by_z[1]["n"] == 2
        assert by_z[1]["count_gte_threshold"] == 0
        assert by_z[2]["n"] == 1
        assert by_z[2]["count_gte_threshold"] == 1

    @pytest.mark.asyncio
    async def test_get_sensor_snapshot_last_raw_keeps_samples(self, mock_client):
        mock_client._client.get.return_value = _ok(
            {
                "has_data": True,
                "areas": [
                    {
                        "cortical_id": "aWltZwkAAAA=",
                        "samples": [{"x": 0, "y": 0, "z": 2, "potential": 255.0}],
                    }
                ],
            }
        )
        result = await mock_client.get_sensor_snapshot_last(summary_only=False)
        assert result["areas"][0]["samples"][0]["potential"] == 255.0
        assert result["areas_summary"][0]["by_z"][0]["z"] == 2

    @pytest.mark.asyncio
    async def test_get_last_failed_mutation(self, mock_client):
        mock_client._client.get.return_value = _ok(
            {
                "mutation": {
                    "method": "POST",
                    "path": "/v1/connectome/upload",
                    "status": 400,
                    "content_type": "multipart/form-data",
                    "content_length": 22160173,
                    "error_message": "Invalid multipart upload",
                    "timestamp_ms": 1,
                }
            }
        )
        result = await mock_client.get_last_failed_mutation()
        assert result["mutation"]["path"] == "/v1/connectome/upload"
        assert result["mutation"]["content_length"] == 22160173
        call = mock_client._client.get.call_args
        assert call.args[0].endswith("/v1/system/last_failed_mutation")

    @pytest.mark.asyncio
    async def test_get_log_tail_builds_query(self, mock_client):
        mock_client._client.get.return_value = _ok(
            {"enabled": True, "capacity": 2000, "records": [], "returned": 0}
        )
        result = await mock_client.get_log_tail(
            level="WARN",
            target_prefix="feagi_npu",
            since_ts_ms=100,
            limit=50,
        )
        assert result["enabled"] is True
        params = mock_client._client.get.call_args.kwargs["params"]
        assert params == {
            "level": "WARN",
            "target_prefix": "feagi_npu",
            "since_ts_ms": "100",
            "limit": "50",
        }

    @pytest.mark.asyncio
    async def test_get_log_tail_filters_message_contains(self, mock_client):
        mock_client._client.get.return_value = _ok(
            {
                "enabled": True,
                "capacity": 2000,
                "records": [
                    {"level": "INFO", "message": "Creating cortical areas"},
                    {"level": "INFO", "message": "Deleting cortical area isvi aXN2aQkAAAA="},
                    {"level": "WARN", "message": "unrelated"},
                ],
                "returned": 3,
            }
        )
        result = await mock_client.get_log_tail(message_contains="isvi")
        assert result["returned"] == 1
        assert result["records"][0]["message"].startswith("Deleting")
        params = mock_client._client.get.call_args.kwargs["params"]
        assert params["message_contains"] == "isvi"

    @pytest.mark.asyncio
    async def test_compare_device_registration_store_query(self, mock_client):
        mock_client._client.get.return_value = _ok(
            {
                "count": 1,
                "mismatch_count": 1,
                "segmented_vision_descriptor_stale_count": 1,
                "agents": [{"agent_name": "Lite6", "poll_source": "descriptor"}],
            }
        )
        result = await mock_client.compare_device_registration_store(agent_name="Lite6")
        assert result["segmented_vision_descriptor_stale_count"] == 1
        call = mock_client._client.get.call_args
        assert call.args[0].endswith("/v1/agent/device_registration_store")
        assert call.kwargs["params"] == {"agent_name": "Lite6"}

    @pytest.mark.asyncio
    async def test_get_log_tail_is_bounded_by_default(self, mock_client):
        records = [{"timestamp_ms": i, "level": "INFO", "message": "x" * 5000} for i in range(900)]
        mock_client._client.get.return_value = _ok(
            {"enabled": True, "capacity": 2000, "records": records, "returned": 900}
        )
        result = await mock_client.get_log_tail()
        assert mock_client._client.get.call_args.kwargs["params"]["limit"] == "200"
        assert result["limit_applied"] == 200
        assert result["truncated"] is True
        assert len(json.dumps(result)) < 80_000
        assert result["records"][-1]["timestamp_ms"] == 899
        assert result["records"][0]["message"].endswith("[clipped]")

    @pytest.mark.asyncio
    async def test_get_log_tail_caps_requested_limit(self, mock_client):
        mock_client._client.get.return_value = _ok(
            {"enabled": True, "capacity": 2000, "records": [], "returned": 0}
        )
        await mock_client.get_log_tail(limit=50000)
        assert mock_client._client.get.call_args.kwargs["params"]["limit"] == "1000"

    @pytest.mark.asyncio
    async def test_get_log_tail_handles_disabled(self, mock_client):
        mock_client._client.get.return_value = _ok(
            {"enabled": False, "capacity": 0, "records": [], "returned": 0}
        )
        result = await mock_client.get_log_tail()
        # The server payload is passed through untouched, plus a hint: a disabled buffer
        # cannot start returning records without a FEAGI restart, so the caller needs to
        # be told to stop retrying and read the process stdout instead.
        assert result["enabled"] is False
        assert result["capacity"] == 0
        assert result["records"] == []
        assert result["returned"] == 0
        assert "FEAGI_LOG_RING_BUFFER_CAPACITY" in result["hint"]


class TestLogTailFilter:
    def test_filter_log_tail_records_is_case_insensitive(self):
        records = [
            {"message": "Deleting cortical area isvi aXN2aQkAAAA="},
            {"message": "burst tick"},
        ]
        matched = filter_log_tail_records(records, "ISVI")
        assert len(matched) == 1
        assert "Deleting" in matched[0]["message"]


class TestBurstEngineControl:
    @pytest.mark.asyncio
    async def test_get_burst_counter_returns_int(self, mock_client):
        mock_client._client.get.return_value = _ok(12345)
        result = await mock_client.get_burst_counter()
        assert result == {"burst_counter": 12345}

    @pytest.mark.asyncio
    async def test_get_burst_counter_reads_the_object_of_the_new_core(self, mock_client):
        mock_client._client.get.return_value = _ok({"burst_count": 12345})
        assert await mock_client.get_burst_counter() == {"burst_counter": 12345}

    @pytest.mark.asyncio
    async def test_get_burst_counter_reports_an_unknown_reply(self, mock_client):
        mock_client._client.get.return_value = _ok({"something_else": 1})
        result = await mock_client.get_burst_counter()
        assert "burst_counter" not in result and "error" in result

    @pytest.mark.asyncio
    async def test_get_burst_engine_config(self, mock_client):
        mock_client._client.get.return_value = _ok(
            {
                "burst_frequency_hz": 40.0,
                "burst_interval_seconds": 0.025,
                "is_running": True,
                "is_paused": False,
            }
        )
        result = await mock_client.get_burst_engine_config()
        assert result["burst_frequency_hz"] == 40.0
        assert result["is_running"] is True

    @pytest.mark.asyncio
    async def test_set_burst_engine_frequency(self, mock_client):
        mock_client._client.put.return_value = _ok({"burst_frequency_hz": 5.0})
        result = await mock_client.set_burst_engine_frequency(5.0)
        assert result["burst_frequency_hz"] == 5.0
        body = mock_client._client.put.call_args.kwargs["json"]
        assert body == {"burst_frequency_hz": 5.0}

    @pytest.mark.asyncio
    async def test_set_burst_engine_frequency_rejects_non_positive(self, mock_client):
        result = await mock_client.set_burst_engine_frequency(0)
        assert result.get("error")
        mock_client._client.put.assert_not_called()

    @pytest.mark.asyncio
    async def test_get_fire_ledger_areas_window_config(self, mock_client):
        mock_client._client.get.return_value = _ok(
            {
                "total_configured_areas": 2,
                "default_window_size": 20,
                "areas": {"src": 3, "dst": 3},
            }
        )
        result = await mock_client.get_fire_ledger_areas_window_config()
        assert result["total_configured_areas"] == 2
        assert result["areas"]["src"] == 3
        assert mock_client._client.get.call_args.args[0].endswith(
            "/v1/burst_engine/fire_ledger/areas_window_config"
        )

    @pytest.mark.asyncio
    async def test_control_burst_engine_action(self, mock_client):
        mock_client._client.post.return_value = _ok({"message": "Burst engine paused"})
        result = await mock_client.control_burst_engine("PAUSE")
        assert result["message"] == "Burst engine paused"
        body = mock_client._client.post.call_args.kwargs["json"]
        assert body == {"action": "pause"}

    @pytest.mark.asyncio
    async def test_control_burst_engine_rejects_invalid(self, mock_client):
        result = await mock_client.control_burst_engine("oops")
        assert result["error"] == "invalid_action"
        mock_client._client.post.assert_not_called()

    @pytest.mark.asyncio
    async def test_pause_and_resume_burst_engine(self, mock_client):
        mock_client._client.post.return_value = _ok({"message": "Hold ack"})
        pause = await mock_client.pause_burst_engine()
        assert pause["message"] == "Hold ack"
        assert mock_client._client.post.call_args.args[0].endswith("/v1/burst_engine/hold")

        mock_client._client.post.return_value = _ok({"message": "Resumed"})
        resume = await mock_client.resume_burst_engine()
        assert resume["message"] == "Resumed"
        assert mock_client._client.post.call_args.args[0].endswith("/v1/burst_engine/resume")

    @pytest.mark.asyncio
    async def test_step_burst_engine_ok(self, mock_client):
        mock_client._client.post.return_value = _ok({"burst_count": 42, "x": 1})
        r = await mock_client.step_burst_engine(3)
        assert r == {"burst_count": 42}
        call = mock_client._client.post.call_args
        assert call.args[0].endswith("/v1/burst_engine/step")
        assert call.kwargs["json"] == {"n": 3}
        assert len(json.dumps(r)) < 1024

    @pytest.mark.asyncio
    async def test_step_burst_engine_409(self, mock_client):
        resp = MagicMock()
        resp.status_code = 409
        resp.text = "raw server body"
        mock_client._client.post.return_value = resp
        r = await mock_client.step_burst_engine(1)
        assert r["error"] == "not_held"
        assert "pause_burst_engine" in r["message"]
        assert "raw server body" not in str(r)

    @pytest.mark.asyncio
    async def test_step_burst_engine_rejects_zero(self, mock_client):
        r = await mock_client.step_burst_engine(0)
        assert r["error"] == "invalid_n"
        mock_client._client.post.assert_not_called()


def test_confirm_frequency_change_marks_the_return_as_final():
    from feagi_mcp.server import confirm_frequency_change

    confirmed = confirm_frequency_change({"burst_frequency_hz": 200.0})
    assert confirmed["burst_frequency_hz"] == 200.0
    assert "confirmation" in confirmed["note"]


def test_confirm_frequency_change_leaves_errors():
    from feagi_mcp.server import confirm_frequency_change

    err = {"error": "frequency_hz must be positive"}
    assert confirm_frequency_change(err) is err


class TestNeuronInspection:
    @pytest.mark.asyncio
    async def test_inspect_neuron_state_at(self, mock_client):
        mock_client._client.get.return_value = _ok(
            {"membrane_potential": 0.42, "fire_threshold": 1.0}
        )
        result = await mock_client.inspect_neuron_state_at("aXN2bQEAAAM=", 1, 2, 3)
        assert result["membrane_potential"] == 0.42
        params = mock_client._client.get.call_args.kwargs["params"]
        assert params == {"cortical_id": "aXN2bQEAAAM=", "x": "1", "y": "2", "z": "3"}

    @pytest.mark.asyncio
    async def test_get_neuron_state_by_id_validates(self, mock_client):
        result = await mock_client.get_neuron_state_by_id("   ")
        assert result["error"]
        mock_client._client.get.assert_not_called()

    @pytest.mark.asyncio
    async def test_list_memory_neurons_exposes_runtime_ids_and_counts(self, mock_client):
        mock_client._client.get.return_value = _ok(
            {
                "cortical_id": "bWVtb3J5",
                "cortical_idx": 16,
                "short_term_neuron_count": 1,
                "long_term_neuron_count": 2,
                "total_memory_neuron_ids": 3,
                "memory_neuron_ids": [],
                "memories": [{"number": n, "is_long_term": n > 1} for n in range(1, 4)],
                "page": 0,
                "page_size": 32,
                "has_more": False,
            }
        )

        result = await mock_client.list_memory_neurons("bWVtb3J5")

        assert result["long_term_neuron_count"] == 2
        assert "memory_neuron_ids" not in result
        call = mock_client._client.get.call_args
        assert call.args[0].endswith("/v1/cortical_area/memory")
        assert call.kwargs["params"] == {
            "cortical_id": "bWVtb3J5",
            "page": "0",
            "page_size": "32",
        }

    @pytest.mark.asyncio
    async def test_list_memory_neurons_full_page_stays_small(self, mock_client):
        memory = {
            "number": 10**12,
            "is_long_term": False,
            "times_recalled": 10**6,
            "bursts_since_last_recall": 10**6,
            "bursts_since_formed": 10**6,
            "bursts_left": 10**6,
        }
        mock_client._client.get.return_value = _ok({"memories": [memory] * 32})
        result = await mock_client.list_memory_neurons("bWVtb3J5")
        assert len(result["memories"]) == 32 and len(json.dumps(result)) < 20_000
        assert (await mock_client.list_memory_neurons("bWVtb3J5", page_size=33))["error"]

    @pytest.mark.asyncio
    async def test_delete_memory_neurons_sends_body_and_validates(self, mock_client):
        mock_client._client.request.return_value = _ok({"deleted": 2})
        result = await mock_client.delete_memory_neurons("bWVtb3J5", [50000001, 50000002])
        assert result == {"deleted": 2}
        call = mock_client._client.request.call_args
        assert call.args[0] == "DELETE"
        assert call.args[1].endswith("/v1/connectome/memory_neuron")
        assert call.kwargs["json"] == {
            "cortical_id": "bWVtb3J5",
            "neuron_ids": [50000001, 50000002],
        }
        for bad in ([], [0], [True], ["x"]):
            assert (await mock_client.delete_memory_neurons("bWVtb3J5", bad))["error"]
        assert (await mock_client.delete_memory_neurons(" ", [1]))["error"]

    @pytest.mark.asyncio
    async def test_list_memory_neurons_rejects_invalid_pagination(self, mock_client):
        result = await mock_client.list_memory_neurons("bWVtb3J5", page=-1)

        assert result["error"] == "page must be non-negative"
        mock_client._client.get.assert_not_called()

    @pytest.mark.asyncio
    async def test_inspect_memory_neuron_names_area_and_number(self, mock_client):
        mock_client._client.get.return_value = _ok(
            {
                "cortical_id": "bWVtb3J5",
                "memory": {"number": 7, "is_long_term": True},
                "outgoing": [{"link_count": 1, "links": [{"number": 2, "weight": 1.5}]}],
            }
        )

        result = await mock_client.inspect_memory_neuron("bWVtb3J5", 7, page=1)

        assert result["memory"]["number"] == 7
        call = mock_client._client.get.call_args
        assert call.args[0].endswith("/v1/connectome/memory_neuron")
        assert call.kwargs["params"] == {"cortical_id": "bWVtb3J5", "number": "7", "page": "1"}

    @pytest.mark.asyncio
    async def test_inspect_memory_neuron_rejects_invalid_arguments(self, mock_client):
        for args in (("bWVtb3J5", 0), (" ", 1), ("bWVtb3J5", 1, -1)):
            assert (await mock_client.inspect_memory_neuron(*args))["error"]
        mock_client._client.get.assert_not_called()

    @pytest.mark.asyncio
    async def test_get_voxel_neurons_with_pagination(self, mock_client):
        mock_client._client.get.return_value = _ok({"voxel_neurons": []})
        result = await mock_client.get_voxel_neurons("c", 0, 0, 0, synapse_page=2, view="edges")
        assert result == {"voxel_neurons": [], "view": "edges"}
        params = mock_client._client.get.call_args.kwargs["params"]
        assert params["synapse_page"] == "2"
        assert params["x"] == "0"

    @pytest.mark.asyncio
    async def test_get_voxel_neurons_summary_uses_source_z_histogram(self, mock_client):
        mock_client._client.get.return_value = _ok(
            {
                "cortical_id": "Y0NvbG9yX2U=",
                "neurons": [
                    {
                        "neuron_id": 12331,
                        "x": 2,
                        "y": 0,
                        "z": 0,
                        "membrane_potential": 0.0,
                        "threshold": 0.01,
                        "consecutive_fire_count": 962,
                        "incoming_synapse_count": 3,
                        "outgoing_synapse_count": 0,
                        "incoming_synapses": [
                            {
                                "source_cortical_id": "aWltZwkAAAA=",
                                "source_x": 0,
                                "source_y": 0,
                                "source_z": 2,
                                "weight": 100.0,
                            },
                            {
                                "source_cortical_id": "aWltZwkAAAA=",
                                "source_x": 0,
                                "source_y": 1,
                                "source_z": 2,
                                "weight": 100.0,
                            },
                            {
                                "source_cortical_id": "aWltZwkAAAA=",
                                "source_x": 1,
                                "source_y": 0,
                                "source_z": 2,
                                "weight": 100.0,
                            },
                        ],
                        "outgoing_synapses": [],
                    }
                ],
            }
        )
        result = await mock_client.get_voxel_neurons("Y0NvbG9yX2U=", 2, 0, 0)
        assert result["view"] == "summary"
        neuron = result["neurons"][0]
        assert "incoming_synapses" not in neuron
        assert neuron["incoming"]["z_counts"] == [{"z": 2, "count": 3}]
        assert neuron["incoming"]["unique_cortical_ids"] == ["aWltZwkAAAA="]
        assert neuron["incoming"]["unique_xy_count"] == 3
        assert neuron["incoming"]["all_weights_equal"] is True
        assert neuron["consecutive_fire_count"] == 962

    @pytest.mark.asyncio
    async def test_list_area_synapses_normalizes_list(self, mock_client):
        mock_client._client.get.return_value = _ok(
            [
                {"src_id": "a", "dst_id": "b", "weight": 0.1},
                {"src_id": "c", "dst_id": "d", "weight": 0.2},
            ]
        )
        result = await mock_client.list_area_synapses("aXN2bQEAAAM=")
        assert result["direction"] == "outgoing"
        assert result["synapse_count"] == 2
        assert isinstance(result["synapses"], list)
        first_url = mock_client._client.get.call_args[0][0]
        assert first_url.endswith("/aXN2bQEAAAM%3D/synapses")
        assert "/synapses/incoming" not in first_url

    @pytest.mark.asyncio
    async def test_list_area_synapses_both_merges_endpoints(self, mock_client):
        out = [
            {
                "source_neuron_id": 1,
                "target_neuron_id": 2,
                "weight": 0.1,
            }
        ]
        ins = [
            {
                "source_neuron_id": 10,
                "target_neuron_id": 20,
                "weight": 0.2,
            }
        ]

        mock_client._client.get = AsyncMock(
            side_effect=[_ok(out), _ok(ins)],
        )
        result = await mock_client.list_area_synapses("YWFhYQ==", direction="both")
        assert result["direction"] == "both"
        assert result["outgoing_synapse_count"] == 1
        assert result["incoming_synapse_count"] == 1
        # edges are paged by default (even a small list), so each side is a page, not a raw list
        assert result["outgoing"]["synapses"] == out
        assert result["incoming"]["synapses"] == ins
        assert result["outgoing"]["next_offset"] is None
        assert mock_client._client.get.call_count == 2
        urls = [c[0][0] for c in mock_client._client.get.call_args_list]
        assert any(str(u).endswith("/synapses") and "/incoming" not in str(u) for u in urls)
        assert any("/synapses/incoming" in str(u) for u in urls)

    @pytest.mark.asyncio
    async def test_list_area_synapses_summary_avoids_edge_dump(self, mock_client):
        edges = [
            {
                "source_neuron_id": 62,
                "target_neuron_id": 126 + i,
                "weight": 1.0,
                "postsynaptic_potential": 1.0,
                "synapse_type": 0,
            }
            for i in range(10)
        ]
        mock_client._client.get.return_value = _ok(edges)
        result = await mock_client.list_area_synapses(
            "Y0VDR19leAA=",
            direction="incoming",
            view="summary",
        )
        assert result["view"] == "summary"
        assert result["synapse_count"] == 10
        assert result["unique_source_count"] == 1
        assert result["unique_target_count"] == 10
        assert result["all_weights_equal"] is True
        assert result["fanout"]["max"] == 10.0
        assert "synapses" not in result

    @pytest.mark.asyncio
    async def test_list_area_neuron_states_reports_equal_magnitudes(self, mock_client):
        async def fake_get(url: str, **_kwargs: Any):
            if url.endswith("/neurons"):
                return _ok([62, 63])
            if url.endswith("/neuron/62/properties"):
                return _ok(
                    {
                        "neuron_id": 62,
                        "x": 0,
                        "y": 0,
                        "z": 0,
                        "membrane_potential": 0.0,
                        "consecutive_fire_count": 226,
                        "threshold": 0.01,
                    }
                )
            if url.endswith("/neuron/63/properties"):
                return _ok(
                    {
                        "neuron_id": 63,
                        "x": 1,
                        "y": 0,
                        "z": 0,
                        "membrane_potential": 0.0,
                        "consecutive_fire_count": 226,
                        "threshold": 0.01,
                    }
                )
            raise AssertionError(f"unexpected URL {url}")

        mock_client._client.get.side_effect = fake_get
        result = await mock_client.list_area_neuron_states("aW1pcwoAAAA=")
        assert result["returned"] == 2
        assert result["all_membrane_potentials_equal"] is True
        assert result["all_fire_counts_equal"] is True
        assert result["unique_consecutive_fire_counts"] == [226]


class TestInspectionHelpers:
    def test_mapping_rules_from_nested_properties(self):
        area = {
            "cortical_name": "ECG Window IPU",
            "properties": {
                "cortical_mapping_dst": {
                    "Y0VDR19leAA=": [{"morphology_id": "projector"}],
                }
            },
        }
        rules = mapping_rules_from_area_record(area, "Y0VDR19leAA=")
        assert rules == [{"morphology_id": "projector"}]
        assert mapping_rules_from_area_record(area, "missing") == []

    def test_summarize_synapse_edges_projector_fanout(self):
        edges = [
            {
                "source_neuron_id": 1,
                "target_neuron_id": i,
                "weight": 1.0,
                "postsynaptic_potential": 1.0,
            }
            for i in range(10)
        ]
        summary = summarize_synapse_edges(edges)
        assert summary["unique_source_count"] == 1
        assert summary["unique_target_count"] == 10
        assert summary["all_weights_equal"] is True
        assert summary["fanout"] == {"min": 10.0, "max": 10.0, "mean": 10.0}

    def test_summarize_encoded_potentials_all_one(self):
        stats = summarize_encoded_potentials(
            [
                {
                    "cortical_id": "aW1pcwoAAAA=",
                    "samples": [{"x": i, "y": 0, "z": 0, "potential": 1.0} for i in range(32)],
                }
            ]
        )
        assert stats["sample_count"] == 32
        assert stats["all_equal"] is True
        assert stats["unique_potentials"] == [1.0]
        assert stats["analog_values_available"] is False

    def test_summarize_neuron_state_rows(self):
        stats = summarize_neuron_state_rows(
            [
                {"membrane_potential": 0.0, "consecutive_fire_count": 155},
                {"membrane_potential": 0.0, "consecutive_fire_count": 155},
            ]
        )
        assert stats["all_membrane_potentials_equal"] is True
        assert stats["all_fire_counts_equal"] is True


class TestAreaParameters:
    @pytest.mark.asyncio
    async def test_get_area_parameters_projects_inspect_fields(self, mock_client):
        mock_client.fetch_cortical_area_properties = AsyncMock(
            return_value={
                "cortical_id": "Y0VDR19leAA=",
                "cortical_name": "ECG expander",
                "area_type": "CUSTOM",
                "cortical_dimensions": [32, 10, 1],
                "neuron_count": 32,
                "neuron_fire_threshold": 0.01,
                "neuron_leak_coefficient": 0.0,
                "incoming_synapse_count": 320,
                "properties": {
                    "cortical_mapping_dst": {},
                },
            }
        )
        result = await mock_client.get_area_parameters("Y0VDR19leAA=")
        assert result["cortical_name"] == "ECG expander"
        assert result["cortical_dimensions"] == [32, 10, 1]
        assert result["neuron_fire_threshold"] == 0.01
        assert result["incoming_synapse_count"] == 320
        assert "parameters" not in result or "i" not in result.get("parameters", {})


class TestAgentAndMonitoring:
    @pytest.mark.asyncio
    async def test_list_agent_capabilities_all_includes_registrations(self, mock_client):
        mock_client._client.get.return_value = _ok({"agent_a": {"capabilities": {}}})
        result = await mock_client.list_agent_capabilities_all()
        assert "agent_a" in result
        params = mock_client._client.get.call_args.kwargs["params"]
        assert params["include_device_registrations"] == "true"

    @pytest.mark.asyncio
    async def test_monitor_activity_batch_fans_out(self, mock_client):
        mock_client.monitor_activity = AsyncMock(
            side_effect=[
                {"firing_rate": 1.0},
                {"firing_rate": 2.0},
            ]
        )
        result = await mock_client.monitor_activity_batch(["area_a", "area_b"], duration_ms=200)
        assert result["area_count"] == 2
        assert result["results"]["area_a"] == {"firing_rate": 1.0}
        assert result["results"]["area_b"] == {"firing_rate": 2.0}
        assert mock_client.monitor_activity.await_count == 2
        for call in mock_client.monitor_activity.await_args_list:
            assert call.kwargs["summary_only"] is True

    @pytest.mark.asyncio
    async def test_monitor_activity_batch_empty(self, mock_client):
        result = await mock_client.monitor_activity_batch([])
        assert "error" in result


class TestConnectivityDiagnostics:
    @pytest.mark.asyncio
    async def test_get_registered_agents_classifies_connect_errors(self, mock_client):
        mock_client._client.get.side_effect = httpx.ConnectError("boom")
        result = await mock_client.get_registered_agents()
        assert result["error"] == "request_failed"
        assert result["error_type"] == "connect_error"
        assert result["endpoint"] == "/v1/agent/list"

    @pytest.mark.asyncio
    async def test_get_registered_agents_includes_capability_names(self, mock_client):
        mock_client._client.get.return_value = _ok(
            [
                "VdjYtJL3hmvhOZCjhKB+Tke+ZWV31+GMB+Uf7331jzLdiMI5Wsdm9vy5BMb4OmnV",
                "viz-id",
            ]
        )
        mock_client.list_agent_capabilities_all = AsyncMock(
            return_value={
                "VdjYtJL3hmvhOZCjhKB+Tke+ZWV31+GMB+Uf7331jzLdiMI5Wsdm9vy5BMb4OmnV": {
                    "agent_name": "myosuite_scene_muscl",
                    "capabilities": {"motor": True, "sensory": True},
                },
                "viz-id": {"agent_name": "brain-visualizer"},
            }
        )
        result = await mock_client.get_registered_agents()
        assert result["count"] == 2
        by_name = {row["agent_id"]: row["agent_name"] for row in result["agents"]}
        assert (
            by_name["VdjYtJL3hmvhOZCjhKB+Tke+ZWV31+GMB+Uf7331jzLdiMI5Wsdm9vy5BMb4OmnV"]
            == "myosuite_scene_muscl"
        )
        assert by_name["viz-id"] == "brain-visualizer"

    @pytest.mark.asyncio
    async def test_list_agent_capabilities_all_classifies_connect_errors(self, mock_client):
        mock_client._client.get.side_effect = httpx.ConnectError("boom")
        result = await mock_client.list_agent_capabilities_all()
        assert result["error"] == "request_failed"
        assert result["error_type"] == "connect_error"
        assert result["endpoint"] == "/v1/agent/capabilities/all"

    @pytest.mark.asyncio
    async def test_get_feagi_link_health_aggregates_controller_state(self, mock_client):
        mock_client.health_check = AsyncMock(return_value={"status": "ok"})
        mock_client.get_registered_agents = AsyncMock(
            return_value={"agent_ids": ["mujoco_agent"], "count": 1}
        )
        mock_client.list_agent_capabilities_all = AsyncMock(return_value={"mujoco_agent": {}})
        mock_client.get_burst_engine_config = AsyncMock(return_value={"is_running": True})
        mock_client.list_controller_bridges = AsyncMock(
            return_value={
                "controllers": [
                    {
                        "controller_id": "mujoco",
                        "agent_registered": True,
                        "matching_agent_ids": ["mujoco_agent"],
                    }
                ]
            }
        )

        result = await mock_client.get_feagi_link_health("mujoco")
        assert result["feagi_reachable"] is True
        assert result["agent_registry_ok"] is True
        assert result["controller_descriptor_found"] is True
        assert result["controller_agent_registered"] is True
        assert result["controller_matching_agent_ids"] == ["mujoco_agent"]
        assert result["errors"] == {}


class TestMonitorActivityLifetimeStats:
    """Verify lifetime fire-count enrichment that disambiguates 'silent now'
    from 'never fired' (the cartpole-detector misdiagnosis case)."""

    def _build_url_dispatcher(self, *, area_id: str, neuron_props: dict[int, dict[str, Any]]):
        """Return a side_effect callable that maps URL -> response by pattern."""

        async def fake_get(url: str, **_kwargs: Any):
            if "/v1/monitoring/cortical_activity" in url:
                return _ok(
                    {
                        "area_id": area_id,
                        "firing_statistics": {
                            "total_spikes": 0,
                            "firing_rate_hz": 0.0,
                            "active_neurons": [],
                        },
                        "spike_history": [],
                    }
                )
            if url.endswith(f"/v1/connectome/cortical_area/{quote(area_id, safe='')}/neurons"):
                return _ok(list(neuron_props.keys()))
            for nid, props in neuron_props.items():
                if url.endswith(f"/v1/connectome/neuron/{nid}/properties"):
                    return _ok(props)
            raise AssertionError(f"unexpected URL in test: {url}")

        return fake_get

    @pytest.mark.asyncio
    async def test_lifetime_stats_distinguishes_quiet_from_dead(self, mock_client):
        """A neuron that has fired 280x lifetime but is silent in this window
        must surface ``max_consecutive_fire_count=280`` so we don't misread
        the area as broken."""
        neuron_props = {
            295: {
                "neuron_id": 295,
                "x": 0,
                "y": 0,
                "z": 0,
                "consecutive_fire_count": 280,
                "membrane_potential": 0.0,
            }
        }
        mock_client._client.get.side_effect = self._build_url_dispatcher(
            area_id="Y3BsZWFzdTE=", neuron_props=neuron_props
        )
        result = await mock_client.monitor_activity("Y3BsZWFzdTE=", duration_ms=200)
        stats = result["lifetime_stats"]
        assert stats["total_neurons_in_area"] == 1
        assert stats["neurons_inspected"] == 1
        assert stats["lifetime_active_count"] == 1
        assert stats["max_consecutive_fire_count"] == 280
        assert stats["top_neurons"][0]["neuron_id"] == 295
        assert stats["top_neurons"][0]["consecutive_fire_count"] == 280

    @pytest.mark.asyncio
    async def test_lifetime_stats_truly_dead_area(self, mock_client):
        neuron_props = {
            1: {
                "neuron_id": 1,
                "x": 0,
                "y": 0,
                "z": 0,
                "consecutive_fire_count": 0,
                "membrane_potential": 0.0,
            }
        }
        mock_client._client.get.side_effect = self._build_url_dispatcher(
            area_id="dead_area", neuron_props=neuron_props
        )
        result = await mock_client.monitor_activity("dead_area")
        stats = result["lifetime_stats"]
        assert stats["lifetime_active_count"] == 0
        assert stats["max_consecutive_fire_count"] == 0
        assert stats["top_neurons"] == []

    @pytest.mark.asyncio
    async def test_lifetime_stats_disabled_skips_extra_calls(self, mock_client):
        """``include_lifetime_stats=False`` must not issue any neuron-list /
        per-neuron property calls."""
        urls_seen: list[str] = []

        async def fake_get(url: str, **_kwargs: Any):
            urls_seen.append(url)
            return _ok(
                {
                    "area_id": "x",
                    "firing_statistics": {"total_spikes": 0, "active_neurons": []},
                    "spike_history": [],
                }
            )

        mock_client._client.get.side_effect = fake_get
        result = await mock_client.monitor_activity(
            "x", duration_ms=100, include_lifetime_stats=False
        )
        assert "lifetime_stats" not in result
        assert len(urls_seen) == 1
        assert "/v1/monitoring/cortical_activity" in urls_seen[0]

    @pytest.mark.asyncio
    async def test_lifetime_stats_respects_neuron_cap(self, mock_client):
        """With many neurons, ``lifetime_neuron_cap`` must limit fan-out."""
        neuron_props = {
            i: {
                "neuron_id": i,
                "x": 0,
                "y": 0,
                "z": i,
                "consecutive_fire_count": i,
                "membrane_potential": 0.0,
            }
            for i in range(10)
        }
        mock_client._client.get.side_effect = self._build_url_dispatcher(
            area_id="big", neuron_props=neuron_props
        )
        result = await mock_client.monitor_activity("big", duration_ms=100, lifetime_neuron_cap=3)
        stats = result["lifetime_stats"]
        assert stats["total_neurons_in_area"] == 10
        assert stats["neurons_inspected"] == 3
        assert stats["max_consecutive_fire_count"] == 2

    @pytest.mark.asyncio
    async def test_lifetime_stats_failure_isolated_from_primary(self, mock_client):
        """If the lifetime-stats fan-out fails, the primary payload must still
        return cleanly with an ``error`` recorded under ``lifetime_stats``."""

        async def fake_get(url: str, **_kwargs: Any):
            if "/v1/monitoring/cortical_activity" in url:
                return _ok(
                    {
                        "area_id": "a",
                        "firing_statistics": {"total_spikes": 0, "active_neurons": []},
                        "spike_history": [],
                    }
                )
            response = MagicMock()
            response.status_code = 500
            response.text = "boom"
            return response

        mock_client._client.get.side_effect = fake_get
        result = await mock_client.monitor_activity("a")
        assert result["firing_statistics"]["total_spikes"] == 0
        assert "error" in result["lifetime_stats"]

    @pytest.mark.asyncio
    async def test_summary_only_drops_spike_lists(self, mock_client):
        mock_client._client.get.return_value = _ok(
            {
                "area_id": "babble",
                "firing_statistics": {
                    "total_spikes": 146,
                    "firing_rate_hz": 365.0,
                    "active_neuron_count": 144,
                    "active_neurons": list(range(144)),
                },
                "spike_history": [{"burst": 1, "neuron_id": n} for n in range(146)],
            }
        )
        result = await mock_client.monitor_activity(
            "babble", duration_ms=100, include_lifetime_stats=False
        )
        assert "spike_history" not in result
        assert "active_neurons" not in result["firing_statistics"]
        assert result["firing_statistics"]["active_neuron_count"] == 144
        assert result["firing_statistics"]["total_spikes"] == 146

    @pytest.mark.asyncio
    async def test_summary_only_false_keeps_spike_lists(self, mock_client):
        history = [{"burst": 1, "neuron_id": 9}]
        mock_client._client.get.return_value = _ok(
            {
                "area_id": "babble",
                "firing_statistics": {
                    "total_spikes": 1,
                    "active_neurons": [9],
                },
                "spike_history": history,
            }
        )
        result = await mock_client.monitor_activity(
            "babble",
            duration_ms=100,
            include_lifetime_stats=False,
            summary_only=False,
        )
        assert result["spike_history"] == history
        assert result["firing_statistics"]["active_neurons"] == [9]

    @pytest.mark.asyncio
    async def test_batch_forwards_summary_only_false(self, mock_client):
        mock_client.monitor_activity = AsyncMock(return_value={"firing_rate": 1.0})
        await mock_client.monitor_activity_batch(["area_a"], duration_ms=100, summary_only=False)
        assert mock_client.monitor_activity.await_args.kwargs["summary_only"] is False

    @pytest.mark.asyncio
    async def test_server_monitor_activity_batch_tool(self, monkeypatch):
        from feagi_mcp import server

        async def fake_batch(
            area_ids: list[str],
            duration_ms: int = 1000,
            include_lifetime_stats: bool = True,
            lifetime_neuron_cap: int = 64,
            summary_only: bool = True,
        ):
            _ = duration_ms
            _ = lifetime_neuron_cap
            return {
                "area_count": len(area_ids),
                "summary_only": summary_only,
                "include_lifetime_stats": include_lifetime_stats,
            }

        monkeypatch.setattr(server.feagi, "monitor_activity_batch", fake_batch)
        result = await server.monitor_activity_batch(["a"], summary_only=True)
        assert result["summary_only"] is True
        assert result["area_count"] == 1

    @pytest.mark.asyncio
    async def test_server_list_area_synapses_defaults_to_summary(self, monkeypatch):
        from feagi_mcp import server

        captured: dict[str, Any] = {}

        async def fake_list(
            cortical_area_id: str,
            direction: str = "outgoing",
            view: str = "edges",
            **_kwargs: Any,
        ):
            captured["view"] = view
            captured["direction"] = direction
            return {"cortical_area_id": cortical_area_id, "view": view}

        monkeypatch.setattr(server.feagi, "list_area_synapses", fake_list)
        result = await server.list_area_synapses("Y0VDR19leAA=")
        assert captured["view"] == "summary"
        assert result["view"] == "summary"


class TestSnapshotManager:
    def test_validate_label_accepts_valid(self):
        assert validate_label("baseline_v1") == "baseline_v1"
        assert validate_label("  trimmed.label-2  ") == "trimmed.label-2"

    @pytest.mark.parametrize(
        "label",
        ["", " ", "has space", "/etc/passwd", "../escape", "weird?char"],
    )
    def test_validate_label_rejects_invalid(self, label):
        with pytest.raises(ValueError):
            validate_label(label)

    def test_save_load_cycle(self, tmp_path: Path):
        manager = SnapshotManager(directory=tmp_path)
        info = manager.save(
            "alpha",
            {"genome_title": "demo", "blueprint": {"a": 1}},
            description="first",
        )
        assert isinstance(info, SnapshotInfo)
        assert info.label == "alpha"
        assert info.path.exists()
        assert info.path.suffix == ".genome"
        assert json.loads(info.path.read_text(encoding="utf-8")) == {
            "genome_title": "demo",
            "blueprint": {"a": 1},
        }
        assert (tmp_path / "alpha.snapshot.json").exists()

        loaded_info, loaded_genome = manager.load("alpha")
        assert loaded_info.description == "first"
        assert loaded_genome == {"genome_title": "demo", "blueprint": {"a": 1}}

    def test_save_refuses_overwrite_by_default(self, tmp_path: Path):
        manager = SnapshotManager(directory=tmp_path)
        manager.save("alpha", {"v": 1})
        with pytest.raises(FileExistsError):
            manager.save("alpha", {"v": 2})

    def test_save_overwrite_replaces_payload(self, tmp_path: Path):
        manager = SnapshotManager(directory=tmp_path)
        manager.save("alpha", {"v": 1})
        manager.save("alpha", {"v": 2}, overwrite=True)
        _, genome = manager.load("alpha")
        assert genome == {"v": 2}

    def test_list_snapshots_returns_metadata(self, tmp_path: Path):
        manager = SnapshotManager(directory=tmp_path)
        manager.save("first", {"k": 1}, description="one")
        manager.save("second", {"k": 2}, description="two")
        snapshots = manager.list_snapshots()
        labels = [s.label for s in snapshots]
        assert labels == ["first", "second"]
        descriptions = {s.label: s.description for s in snapshots}
        assert descriptions == {"first": "one", "second": "two"}

    def test_delete_returns_false_when_missing(self, tmp_path: Path):
        manager = SnapshotManager(directory=tmp_path)
        assert manager.delete("ghost") is False

    def test_delete_removes_existing(self, tmp_path: Path):
        manager = SnapshotManager(directory=tmp_path)
        manager.save("alpha", {"v": 1})
        assert manager.delete("alpha") is True
        assert not (tmp_path / "alpha.snapshot.json").exists()
        with pytest.raises(FileNotFoundError):
            manager.load("alpha")

    def test_load_rejects_malformed_artifact(self, tmp_path: Path):
        manager = SnapshotManager(directory=tmp_path)
        bad_path = tmp_path / "bad.genome"
        bad_path.write_text(json.dumps([1, 2, 3]), encoding="utf-8")
        (tmp_path / "bad.snapshot.json").write_text(
            json.dumps({"label": "bad", "description": "", "created_at_ms": 1}),
            encoding="utf-8",
        )
        with pytest.raises(ValueError):
            manager.load("bad")

    def test_load_requires_metadata_sidecar(self, tmp_path: Path):
        manager = SnapshotManager(directory=tmp_path)
        bad_path = tmp_path / "bad.genome"
        bad_path.write_text(json.dumps({"genome_title": "bad"}), encoding="utf-8")
        with pytest.raises(FileNotFoundError, match="metadata"):
            manager.load("bad")


class TestControllerLifecycleDiagnostics:
    @staticmethod
    def _write_runtime_logs(runtime_root: Path) -> None:
        session_dir = (
            runtime_root
            / "logs"
            / "neurorobotics-studio"
            / "fds_runtime_logs"
            / "session_20260607_024823"
        )
        desktop_dir = session_dir / "neurorobotics-studio"
        controller_dir = session_dir / "controllers"
        desktop_dir.mkdir(parents=True, exist_ok=True)
        controller_dir.mkdir(parents=True, exist_ok=True)

        desktop_lines = [
            "2026-06-07T17:06:57.351743Z INFO Stopping controller: mujoco",
            "2026-06-07T17:06:57.382534Z INFO Controller stopped",
            (
                "2026-06-07T17:06:57.442948Z DEBUG "
                "POST /v1/public/global/desktop/experiment/run/stop"
            ),
            ("2026-06-07T17:06:57.383186Z INFO MCP introspection: cleared descriptor for mujoco"),
        ]
        controller_lines = [
            ("2026-06-07 13:06:38,614 [INFO] [RECOVERY] Observed health event: feagi_unreachable"),
            (
                "2026-06-07 13:06:57,125 [INFO] [RECOVERY] "
                "Reconnect requested (reason=feagi back online)"
            ),
            "2026-06-07T17:06:57.125563Z INFO disconnect: start",
            "2026-06-07T17:06:57.145693Z INFO connect: complete",
        ]
        (desktop_dir / "neurorobotics-studio.log").write_text(
            "\n".join(desktop_lines),
            encoding="utf-8",
        )
        (controller_dir / "mujoco.log").write_text(
            "\n".join(controller_lines),
            encoding="utf-8",
        )

    @pytest.mark.asyncio
    async def test_get_controller_lifecycle_events(self, tmp_path: Path) -> None:
        self._write_runtime_logs(tmp_path)
        client = FeagiClient()
        with patch.dict("os.environ", {"FEAGI_RUNTIME_ROOT": str(tmp_path)}):
            result = await client.get_controller_lifecycle_events("mujoco", limit=20)
        assert result["controller_id"] == "mujoco"
        assert result["total_events"] >= 6
        kinds = {event["kind"] for event in result["events"]}
        assert "controller_stop_requested" in kinds
        assert "experiment_stop_posted" in kinds
        assert "recovery_feagi_unreachable" in kinds

    @pytest.mark.asyncio
    async def test_get_experiment_stop_cause_detects_recovery_transition(
        self,
        tmp_path: Path,
    ) -> None:
        self._write_runtime_logs(tmp_path)
        client = FeagiClient()
        with patch.dict("os.environ", {"FEAGI_RUNTIME_ROOT": str(tmp_path)}):
            result = await client.get_experiment_stop_cause("mujoco", limit=50)
        assert result["stop_detected"] is True
        assert result["likely_cause"] == "recovery_reconnect_transition_then_stop"
        assert result["stop_event"]["kind"] in {
            "controller_stop_requested",
            "experiment_stop_posted",
            "controller_stopped",
        }
