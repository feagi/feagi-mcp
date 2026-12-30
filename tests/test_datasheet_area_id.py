"""Port ``area_id``: validation, Composer's duplicate rule, contract check, reply size."""

from __future__ import annotations

import json
from typing import Any

from feagi_mcp.datasheet import check_port_contract, validate_author_fields

_MAX_REPLY_BYTES = 20_000


def _port(name: str, direction: str = "in", **extra: Any) -> dict[str, Any]:
    return {"name": name, "dir": direction, **extra}


def _problems(*ports: dict[str, Any]) -> list[str]:
    return [p for p in validate_author_fields({"ports": list(ports)}) if "listed twice" in p]


def test_duplicate_by_dir_and_area_id_is_refused() -> None:
    assert _problems(_port("a", area_id="x1"), _port("b", area_id="x1"))


def test_same_area_id_on_other_side_is_not_a_duplicate() -> None:
    assert not _problems(_port("a", "in", area_id="x1"), _port("a", "out", area_id="x1"))


def test_id_less_twin_by_name_is_refused() -> None:
    assert _problems(_port("a", area_id="x1"), _port("a"))
    assert _problems(_port("a"), _port("a"))


def test_same_name_different_ids_both_present_is_allowed() -> None:
    # Composer's rule: names only collide when either row lacks an id.
    assert not _problems(_port("a", area_id="x1"), _port("a", area_id="x2"))


def test_bad_area_id_is_refused() -> None:
    for bad in (5, "", None, "x" * 201):
        out = validate_author_fields({"ports": [_port("a", area_id=bad)]})
        assert any("area_id" in p for p in out), bad
    assert validate_author_fields({"ports": [_port("a", area_id="x" * 200)]}) == []


def test_contract_area_id_match_and_mismatch() -> None:
    row = {"name": "a", "dir": "in", "area_id": "x1"}
    same = check_port_contract(row, {"dir": "in", "area_id": "x1"})
    assert [c["status"] for c in same["checks"] if c["check"] == "area_id"] == ["pass"]
    other = check_port_contract(row, {"dir": "in", "area_id": "x2"})
    assert "area_id" in other["failed_checks"]
    assert other["passed"] is False
    row_out = next(c for c in other["checks"] if c["check"] == "area_id")
    assert (row_out["expected"], row_out["observed"]) == ("x1", "x2")


def test_contract_without_live_id_adds_no_area_id_check() -> None:
    r = check_port_contract({"name": "a", "dir": "in", "area_id": "x1"}, {"dir": "in"})
    assert all(c["check"] != "area_id" for c in r["checks"])
    assert set(r) == {"port", "dir", "passed", "failed_checks", "checks"}


def _dropped(n: int, name_len: int, id_len: int, text_len: int) -> list[dict[str, Any]]:
    return [
        {
            "dir": "in",
            "name": "p" * name_len,
            "area_id": "a" * id_len,
            "fields": dict.fromkeys(("function", "zero", "positive", "if_silent"), "t" * text_len),
        }
        for _ in range(n)
    ]


def test_representative_dropped_ports_reply_stays_under_budget() -> None:
    # No feagi-mcp tool returns dropped_ports (Composer-backed Studio tools do): this pins
    # a representative reply: 64 rows, 20-char names, 12-char ids, four 20-char fields.
    reply = {"problems": [], "dropped_ports": _dropped(64, 20, 12, 20)}
    assert len(json.dumps(reply).encode()) < _MAX_REPLY_BYTES


def test_max_dropped_ports_reply_exceeds_budget_so_it_needs_a_compact_default() -> None:
    reply = {"problems": [], "dropped_ports": _dropped(64, 2000, 200, 2000)}
    assert len(json.dumps(reply).encode()) > _MAX_REPLY_BYTES
