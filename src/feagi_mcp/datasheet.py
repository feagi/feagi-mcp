"""Brain Hub block datasheet (``feagi.datasheet/1``): author-field validation and port checks.

Pure functions, no I/O. The contract is shared with Composer, which owns every GENERATED field
(burst, port name/dir/shape/drive/latency, level). This module never derives those; it only

* validates the AUTHOR and MEASURED fields an agent writes to a datasheet draft, and
* compares one datasheet port row with a live area's inspected properties
  (:func:`check_port_contract`).

The datasheet is inert descriptive data; nothing in it is executed.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, TypeGuard

from feagi_mcp.cortical_id_decode import io_area_fields

DATASHEET_FORMAT = "feagi.datasheet/1"

MAX_DOC_BYTES = 128 * 1024
MAX_TEXT_CHARS = 2000
MAX_PORTS = 64
MAX_HOST_REQUIREMENTS = 20
MAX_MEASURED = 64
MAX_BENCH_TESTS = 32
MAX_MISTAKES = 20
MAX_NOTES = 10

#: The one shared vocabulary (the enums and the mandatory port keys). The same file is
#: copied into each repo that validates a datasheet; a unit test asserts the enums equal it.
VOCABULARY_PATH = Path(__file__).with_name("datasheet-vocabulary.json")
VOCABULARY: dict[str, tuple[str, ...]] = {
    key: tuple(values)
    for key, values in json.loads(VOCABULARY_PATH.read_text(encoding="utf-8")).items()
}
CODE_ENUM = VOCABULARY["code"]
CODE_SOURCE_ENUM = VOCABULARY["code_source"]
KIND_ENUM = VOCABULARY["kind"]
FRAME_ENUM = VOCABULARY["frame"]
POSITIONING_ENUM = VOCABULARY["positioning"]
PORT_DIR_ENUM = ("in", "out")
MAX_FITS = 8

#: Body vocabulary (``nrs.body_roles/1``). Single home: ``nrs-embodiments/schemas/body-roles.json``;
#: this is a vendored, byte-equal copy (a copy test in nrs-embodiments checks it).
BODY_ROLES_PATH = Path(__file__).with_name("body-roles.json")
_BODY_ROLES: dict[str, Any] = json.loads(BODY_ROLES_PATH.read_text(encoding="utf-8"))
BODY_FORMAT = "nrs.body/1"
BODY_FAMILIES = tuple(f["id"] for f in _BODY_ROLES["families"])
BODY_ROLES_MAJOR = int(_BODY_ROLES["roles_version"].split(".")[0])
#: Joint key -> families that drive it: every role id (``arm.elbow_bend``) and every sided channel
#: key (``arm_right.elbow_bend``).
BODY_JOINT_FAMILIES: dict[str, frozenset[str]] = {}
for _role in _BODY_ROLES["roles"]:
    _motion = _role["id"].split(".", 1)[1]
    BODY_JOINT_FAMILIES[_role["id"]] = frozenset(_role["families"])
    for _seg in _BODY_ROLES["segments"]:
        if _seg["limb"] == _role["limb"]:
            BODY_JOINT_FAMILIES[f"{_seg['id']}.{_motion}"] = frozenset(_role["families"])
#: Valid ``body_role`` values on a port: a role id or a role-set id.
BODY_PORT_ROLES = frozenset(r["id"] for r in _BODY_ROLES["roles"]) | frozenset(
    s["id"] for s in _BODY_ROLES.get("role_sets", [])
)
#: Sides a port may name: the vocabulary's own segment sides (``left``, ``right``). A port that fits
#: either side leaves ``side`` out.
BODY_SIDES = tuple(sorted({seg["side"] for seg in _BODY_ROLES["segments"] if seg["side"]}))
#: Standard port sets (``nrs.port_sets/1``). Single home:
#: ``nrs-embodiments/schemas/port-sets.json``; a vendored, byte-equal copy.
#: Set id -> version -> port name -> role (set) the port drives.
PORT_SETS_PATH = Path(__file__).with_name("port-sets.json")
PORT_SETS: dict[str, dict[int, dict[str, str]]] = {}
for _set in json.loads(PORT_SETS_PATH.read_text(encoding="utf-8"))["port_sets"]:
    PORT_SETS.setdefault(_set["id"], {})[_set["version"]] = {
        p["name"]: p["drives"] for p in _set["ports"]
    }
BODY_GRIPPER_ENUM = ("none", "optional", "required")
MAX_BODY_JOINTS = 64
MAX_BODY_USE_CASES = 8
MAX_BODY_SEEDS = 64
#: Adapter endpoint table (review 12): per IO endpoint the masked IO id, dimensions, the
#: channel-to-registered-joint-name table; one stamp for the table.
MAX_ADAPTER_ENDPOINTS = 16
MAX_ENDPOINT_CHANNELS = 64
ADAPTER_KEYS = frozenset({"endpoints", "stamp"})
ADAPTER_ENDPOINT_KEYS = frozenset({"io_id", "dims", "channels"})
ADAPTER_CHANNEL_KEYS = frozenset({"channel", "joint"})
ADAPTER_STAMP_KEYS = frozenset({"robot_model", "mode", "controller_pack_version"})
ADAPTER_MODES = ("sim", "physical")
#: A cortical id is 8 bytes; the masked form zeroes the unit-index bytes 6-7, so its standard
#: base64 (11 characters and one pad) always ends in "AAA=".
_MASKED_IO_ID_RE = re.compile(r"^[A-Za-z0-9+/]{8}AAA=$")
_VERSION_RE = re.compile(r"^(\d+)\.(\d+)$")

#: Top-level keys the author may send. Anything else is rejected unless generated.
AUTHOR_TOP_KEYS = frozenset(
    {
        "format",
        "block",
        "ports",
        "host_requirements",
        "characterised_on",
        "measured",
        "bench_tests",
        "acceptance",
        "mistakes",
        "notes",
        "body",
        "adapter",
    }
)
#: Top-level keys Composer computes; accepted and ignored (never an error).
GENERATED_TOP_KEYS = frozenset({"level", "burst", "dependencies"})
#: Mandatory author keys per port: the key must be present; ``None`` means unknown and may
#: publish; an absent key blocks publish (see :func:`missing_mandatory_keys`).
MANDATORY_PORT_KEYS = VOCABULARY["mandatory_port_keys"]
_OPTIONAL_PORT_KEYS = (
    "quantity",
    "unit",
    "range",
    "min_bins_that_pass",
    "fits",
    "port_set",
    "side",
    "required",
)
AUTHOR_PORT_KEYS = frozenset({"name", "dir", *MANDATORY_PORT_KEYS, *_OPTIONAL_PORT_KEYS})
#: Port fit fields: extracted at publish, never typed; accepted when present and
#: checked by ``_validate_port_fit``.
PORT_FIT_KEYS = ("body_role", "size_rule", "precision")
#: A datasheet with an out per-role port and no body. Composer uses the same sentence.
MOTOR_BODY_REQUIRED = "This brain block moves a robot. Add its body description before publishing."
SIZE_AXES = ("x", "y", "z")
SIZE_PER_ROLE_SETS = ("joints_used", "joints_required", "gripper")
PRECISION_SOURCES = ("measured", "default")
GENERATED_PORT_KEYS = frozenset(
    {"area_id", "dir", "shape", "drive", "latency_bursts", "bins", *PORT_FIT_KEYS}
)
MAX_AREA_ID_CHARS = 200
_PORT_TEXT_KEYS = ("function", "hold", "zero", "positive", "if_silent", "quantity", "unit", "range")
_FITS_KEYS = frozenset({"io_kind", "frame", "positioning", "min_bins", "note"})

_BLOCK_KEYS = frozenset({"name", "behavior"})
_CHARACTERISED_KEYS = frozenset(
    {"plant_class", "size", "mass", "time_constant", "dof", "control_rate_hz"}
)
_MEASURED_KEYS = frozenset(
    {
        "from",
        "to",
        "sign",
        "gain",
        "lag_bursts",
        "test",
        "bin_map",
        "latency_bursts",
        "suppression",
        "gate",
        "burst_hz",
    }
)
_BENCH_KEYS = frozenset({"description", "tool", "expect"})
_ACCEPTANCE_KEYS = frozenset({"tool", "expect", "result", "conditions"})
_NOTE_KEYS = frozenset({"body", "text"})


def _is_int(value: Any) -> TypeGuard[int]:
    """True for an int that is not a bool, so callers can compare and store the value."""
    return isinstance(value, int) and not isinstance(value, bool)


def _is_num(value: Any) -> TypeGuard[int | float]:
    """True for an int or float that is not a bool, so callers can compare the value."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _check_keys(obj: dict[str, Any], allowed: frozenset[str], where: str, out: list[str]) -> None:
    for key in sorted(set(obj) - allowed):
        out.append(f"{where}: unknown key {key!r}")


def _check_text(value: Any, where: str, out: list[str], *, nullable: bool = True) -> None:
    if value is None and nullable:
        return
    if not isinstance(value, str):
        out.append(f"{where}: must be a string")
    elif len(value) > MAX_TEXT_CHARS:
        out.append(f"{where}: {len(value)} chars exceeds the {MAX_TEXT_CHARS} limit")


def _check_list(value: Any, where: str, cap: int, out: list[str]) -> list[Any]:
    if not isinstance(value, list):
        out.append(f"{where}: must be a list")
        return []
    if len(value) > cap:
        out.append(f"{where}: {len(value)} entries exceeds the cap of {cap}")
    return value[:cap]


def _check_object(
    value: Any,
    allowed: frozenset[str],
    where: str,
    text_keys: tuple[str, ...],
    out: list[str],
) -> None:
    if not isinstance(value, dict):
        out.append(f"{where}: must be an object")
        return
    _check_keys(value, allowed, where, out)
    for key in text_keys:
        if key in value:
            _check_text(value[key], f"{where}.{key}", out)


def validate_author_fields(doc: Any) -> list[str]:
    """Return problems in the author and measured fields of a datasheet draft (empty = valid).

    Mirrors the ``feagi.datasheet/1`` contract: enums, text and list caps, document size, and
    unknown keys. Generated fields (``level``, ``burst`` and per port ``shape``, ``drive``,
    ``latency_bursts``) are ignored, not validated and not an error. A port ``area_id`` is
    optional and, when present, must be a non-empty string; it identifies the port before name.
    Every port ``dir`` is required and must be ``"in"`` or ``"out"``.
    Structural agreement with the release artifact is checked by Composer, not here.
    """
    out: list[str] = []
    if not isinstance(doc, dict):
        return ["datasheet: must be an object"]
    try:
        size = len(json.dumps(doc, ensure_ascii=False).encode("utf-8"))
    except (TypeError, ValueError):
        return ["datasheet: not JSON-serialisable"]
    if size > MAX_DOC_BYTES:
        out.append(f"datasheet: {size} bytes exceeds the {MAX_DOC_BYTES} byte limit")

    _check_keys(doc, AUTHOR_TOP_KEYS | GENERATED_TOP_KEYS, "datasheet", out)
    if "format" in doc and doc["format"] != DATASHEET_FORMAT:
        out.append(f"format: must be {DATASHEET_FORMAT!r}")

    if "block" in doc:
        _check_object(doc["block"], _BLOCK_KEYS, "block", ("name", "behavior"), out)

    if "ports" in doc:
        ports_in = _check_list(doc["ports"], "ports", MAX_PORTS, out)
        for i, port in enumerate(ports_in):
            _validate_port(port, f"ports[{i}]", out)
        _check_port_duplicates(ports_in, out)

    if "host_requirements" in doc:
        for i, item in enumerate(
            _check_list(doc["host_requirements"], "host_requirements", MAX_HOST_REQUIREMENTS, out)
        ):
            _check_text(item, f"host_requirements[{i}]", out, nullable=False)

    if doc.get("characterised_on") is not None:
        co = doc["characterised_on"]
        _check_object(
            co,
            _CHARACTERISED_KEYS,
            "characterised_on",
            ("plant_class", "size", "mass", "time_constant"),
            out,
        )
        if isinstance(co, dict):
            if co.get("dof") is not None and not _is_int(co["dof"]):
                out.append("characterised_on.dof: must be an integer or null")
            if co.get("control_rate_hz") is not None and not _is_num(co["control_rate_hz"]):
                out.append("characterised_on.control_rate_hz: must be a number or null")

    if "measured" in doc:
        for i, row in enumerate(_check_list(doc["measured"], "measured", MAX_MEASURED, out)):
            where = f"measured[{i}]"
            _check_object(
                row,
                _MEASURED_KEYS,
                where,
                ("from", "to", "sign", "test", "bin_map", "suppression"),
                out,
            )
            if isinstance(row, dict):
                if row.get("gain") is not None and not _is_num(row["gain"]):
                    out.append(f"{where}.gain: must be a number or null")
                if row.get("lag_bursts") is not None and not _is_int(row["lag_bursts"]):
                    out.append(f"{where}.lag_bursts: must be an integer or null")
                if row.get("latency_bursts") is not None and not _is_int(row["latency_bursts"]):
                    out.append(f"{where}.latency_bursts: must be an integer or null")
                if row.get("burst_hz") is not None and not _is_num(row["burst_hz"]):
                    out.append(f"{where}.burst_hz: must be a number or null")
                if row.get("gate") is not None and not isinstance(row["gate"], bool):
                    out.append(f"{where}.gate: must be a boolean or null")

    if "bench_tests" in doc:
        for i, row in enumerate(
            _check_list(doc["bench_tests"], "bench_tests", MAX_BENCH_TESTS, out)
        ):
            _check_object(
                row, _BENCH_KEYS, f"bench_tests[{i}]", ("description", "tool", "expect"), out
            )

    if doc.get("acceptance") is not None:
        _check_object(
            doc["acceptance"],
            _ACCEPTANCE_KEYS,
            "acceptance",
            ("tool", "expect", "result", "conditions"),
            out,
        )

    if "mistakes" in doc:
        for i, item in enumerate(_check_list(doc["mistakes"], "mistakes", MAX_MISTAKES, out)):
            _check_text(item, f"mistakes[{i}]", out, nullable=False)

    if "notes" in doc:
        for i, row in enumerate(_check_list(doc["notes"], "notes", MAX_NOTES, out)):
            _check_object(row, _NOTE_KEYS, f"notes[{i}]", ("body", "text"), out)

    if doc.get("body") is not None:
        _validate_body(doc["body"], out)
    if doc.get("adapter") is not None:
        _validate_adapter(doc["adapter"], out)
    if isinstance(doc.get("ports"), list):
        ports = doc["ports"][:MAX_PORTS]
        _check_per_role_sets(ports, doc.get("body"), out)
        _check_motor_body(ports, doc.get("body"), out)
    return out


def _out_per_role(port: Any) -> bool:
    """An output port whose size rule is per-role: the block that moves the robot."""
    if not isinstance(port, dict) or port.get("dir") != "out":
        return False
    rule = port.get("size_rule")
    if not isinstance(rule, dict):
        return False
    return any(isinstance(rule.get(axis), dict) and "per_role" in rule[axis] for axis in SIZE_AXES)


def _check_motor_body(ports: list[Any], body: Any, out: list[str]) -> None:
    """An out per-role port needs ``body``. Composer cannot see the author's tick.

    ``body`` present as an object is enough here; ``_validate_body`` checks its shape.
    """
    if isinstance(body, dict):
        return
    if any(_out_per_role(port) for port in ports):
        out.append(MOTOR_BODY_REQUIRED)


def _check_per_role_sets(ports: list[Any], body: Any, out: list[str]) -> None:
    """A per_role size rule over joints_used / joints_required needs that body
    set to hold a joint role.
    """
    for i, port in enumerate(ports):
        rule = port.get("size_rule") if isinstance(port, dict) else None
        if not isinstance(rule, dict):
            continue
        for axis in ("x", "y", "z"):
            item = rule.get(axis)
            name = item.get("per_role") if isinstance(item, dict) else None
            if name not in ("joints_used", "joints_required"):
                continue
            listed = body.get(name) if isinstance(body, dict) else None
            if not (isinstance(listed, list) and listed):
                out.append(
                    f"ports[{i}].size_rule.{axis}.per_role: {name} is empty: "
                    f"body.{name} must list at least one joint role"
                )


def _validate_body(body: Any, out: list[str]) -> None:
    """The optional ``body`` descriptor (``nrs.body/1``). Unknown keys inside it are ignored."""
    if not isinstance(body, dict):
        out.append("body: must be an object")
        return
    if body.get("format") != BODY_FORMAT:
        out.append(f"body.format: required, must be {BODY_FORMAT!r}")
    version = body.get("roles_version")
    match = _VERSION_RE.match(version) if isinstance(version, str) else None
    if not match:
        out.append("body.roles_version: required, a string like '1.0'")
    elif int(match.group(1)) != BODY_ROLES_MAJOR:
        out.append(f"body.roles_version: unsupported major version {version!r}")
    family = body.get("family")
    if not isinstance(family, str) or family not in BODY_FAMILIES:
        out.append(f"body.family: required, one of {list(BODY_FAMILIES)}")
        family = None
    if body.get("mount") is not None:
        _check_text(body["mount"], "body.mount", out)
    if body.get("use_cases") is not None:
        cases = _check_list(body["use_cases"], "body.use_cases", MAX_BODY_USE_CASES, out)
        for i, item in enumerate(cases):
            _check_text(item, f"body.use_cases[{i}]", out, nullable=False)
    if body.get("gripper") is not None and body["gripper"] not in BODY_GRIPPER_ENUM:
        out.append(f"body.gripper: must be one of {list(BODY_GRIPPER_ENUM)}")

    used: set[str] = set()
    if "joints_used" not in body:
        out.append("body.joints_used: required, a list of joint roles")
    else:
        joints = _check_list(body["joints_used"], "body.joints_used", MAX_BODY_JOINTS, out)
        if isinstance(body["joints_used"], list) and not joints:
            out.append("body.joints_used: must hold at least one joint role")
        for i, key in enumerate(joints):
            where = f"body.joints_used[{i}]"
            if not isinstance(key, str) or key not in BODY_JOINT_FAMILIES:
                out.append(f"{where}: unknown joint role {key!r}")
            elif family and family not in BODY_JOINT_FAMILIES[key]:
                out.append(f"{where}: role {key!r} is not in family {family!r}")
            elif key in used:
                out.append(f"{where}: {key!r} is listed twice")
            else:
                used.add(key)
    if body.get("joints_required") is not None:
        for i, key in enumerate(
            _check_list(body["joints_required"], "body.joints_required", MAX_BODY_JOINTS, out)
        ):
            if not isinstance(key, str) or key not in used:
                out.append(f"body.joints_required[{i}]: {key!r} is not in joints_used")
    if body.get("home_deg") is not None:
        _check_pose(body["home_deg"], "body.home_deg", used, out)
    if body.get("seeds") is not None:
        slots: set[int] = set()
        for i, seed in enumerate(_check_list(body["seeds"], "body.seeds", MAX_BODY_SEEDS, out)):
            where = f"body.seeds[{i}]"
            if not isinstance(seed, dict):
                out.append(f"{where}: must be an object")
                continue
            slot = seed.get("slot")
            if not _is_int(slot) or slot < 0:
                out.append(f"{where}.slot: required, an integer >= 0")
            elif slot in slots:
                out.append(f"{where}.slot: {slot} is used by an earlier seed")
            else:
                slots.add(slot)
            move = seed.get("move_id")
            if not isinstance(move, str) or not move.strip():
                out.append(f"{where}.move_id: required, a non-empty string")
            else:
                _check_text(move, f"{where}.move_id", out, nullable=False)
            if "pose_deg" not in seed:
                out.append(f"{where}.pose_deg: required, joint role -> degrees from the zero")
            else:
                _check_pose(seed["pose_deg"], f"{where}.pose_deg", used, out)


def _validate_adapter(adapter: Any, out: list[str]) -> None:
    """The optional ``adapter`` section: the endpoint table of a robot adapter that keeps its
    wiring.
    """
    if not isinstance(adapter, dict):
        out.append("adapter: must be an object")
        return
    _check_keys(adapter, ADAPTER_KEYS, "adapter", out)
    stamp = adapter.get("stamp")
    if not isinstance(stamp, dict):
        out.append("adapter.stamp: required, an object")
    else:
        _check_keys(stamp, ADAPTER_STAMP_KEYS, "adapter.stamp", out)
        for key in ("robot_model", "controller_pack_version"):
            value = stamp.get(key)
            if not isinstance(value, str) or not value.strip():
                out.append(f"adapter.stamp.{key}: required, a non-empty string")
            else:
                _check_text(value, f"adapter.stamp.{key}", out, nullable=False)
        if stamp.get("mode") not in ADAPTER_MODES:
            out.append(f"adapter.stamp.mode: required, one of {list(ADAPTER_MODES)}")
    if "endpoints" not in adapter:
        out.append("adapter.endpoints: required, a list of IO endpoints")
        return
    endpoints = _check_list(adapter["endpoints"], "adapter.endpoints", MAX_ADAPTER_ENDPOINTS, out)
    if isinstance(adapter["endpoints"], list) and not endpoints:
        out.append("adapter.endpoints: must hold at least one endpoint")
    for i, endpoint in enumerate(endpoints):
        where = f"adapter.endpoints[{i}]"
        if not isinstance(endpoint, dict):
            out.append(f"{where}: must be an object")
            continue
        _check_keys(endpoint, ADAPTER_ENDPOINT_KEYS, where, out)
        io_id = endpoint.get("io_id")
        if not isinstance(io_id, str) or not _MASKED_IO_ID_RE.match(io_id):
            out.append(f"{where}.io_id: required, a cortical id with the unit index masked")
        dims = endpoint.get("dims")
        if (
            not isinstance(dims, list)
            or len(dims) != 3
            or any(not _is_int(d) or d < 1 for d in dims)
        ):
            out.append(f"{where}.dims: required, three integers >= 1")
        if "channels" not in endpoint:
            out.append(f"{where}.channels: required, a list of channel and joint name rows")
            continue
        seen_channels: set[int] = set()
        seen_joints: set[str] = set()
        rows = _check_list(endpoint["channels"], f"{where}.channels", MAX_ENDPOINT_CHANNELS, out)
        for j, row in enumerate(rows):
            at = f"{where}.channels[{j}]"
            if not isinstance(row, dict):
                out.append(f"{at}: must be an object")
                continue
            _check_keys(row, ADAPTER_CHANNEL_KEYS, at, out)
            channel = row.get("channel")
            if not _is_int(channel) or channel < 0:
                out.append(f"{at}.channel: required, an integer >= 0")
            elif channel in seen_channels:
                out.append(f"{at}.channel: {channel} is listed twice")
            else:
                seen_channels.add(channel)
            joint = row.get("joint")
            if not isinstance(joint, str) or not joint.strip():
                out.append(f"{at}.joint: required, the registered joint name")
            elif joint in seen_joints:
                out.append(f"{at}.joint: {joint!r} is listed twice")
            else:
                _check_text(joint, f"{at}.joint", out, nullable=False)
                seen_joints.add(joint)


def _check_pose(pose: Any, where: str, used: set[str], out: list[str]) -> None:
    if not isinstance(pose, dict):
        out.append(f"{where}: must be an object of joint role -> degrees")
        return
    for key, angle in pose.items():
        if key not in used:
            out.append(f"{where}.{key}: not in joints_used")
        elif not _is_num(angle) or not math.isfinite(angle):
            out.append(f"{where}.{key}: must be a finite number of degrees")


def _port_id(port: Any) -> str | None:
    """The row's valid ``area_id`` (non-empty string within the cap), else None."""
    aid = port.get("area_id") if isinstance(port, dict) else None
    return aid if isinstance(aid, str) and 0 < len(aid) <= MAX_AREA_ID_CHARS else None


def _check_port_duplicates(ports: list[Any], out: list[str]) -> None:
    """Composer's duplicate rule: same (dir, area_id), or same (dir, name) when either lacks an id.

    Two rows with the same name but different ids (both present) are distinct ports.
    """
    rows: list[tuple[int, Any, str, str | None]] = []
    for i, port in enumerate(ports):
        if (
            isinstance(port, dict)
            and isinstance(port.get("name"), str)
            and port.get("dir") in PORT_DIR_ENUM
        ):
            rows.append((i, port["dir"], port["name"], _port_id(port)))
    for n, (i, direction, name, aid) in enumerate(rows):
        for j, other_dir, other_name, other_id in rows[:n]:
            if other_dir != direction:
                continue
            if aid is not None and aid == other_id:
                out.append(
                    f"ports[{i}].area_id: {aid!r} is listed twice under dir {direction!r} "
                    f"(also ports[{j}])"
                )
                break
            if (aid is None or other_id is None) and name == other_name:
                out.append(f"ports[{i}].name: {name!r} is listed twice under dir {direction!r}")
                break


def _validate_port(port: Any, where: str, out: list[str]) -> None:
    if not isinstance(port, dict):
        out.append(f"{where}: must be an object")
        return
    _check_keys(port, AUTHOR_PORT_KEYS | GENERATED_PORT_KEYS, where, out)
    name = port.get("name")
    if not isinstance(name, str) or not name.strip():
        out.append(f"{where}.name: required, the port's area name")
    elif len(name) > MAX_TEXT_CHARS:
        out.append(f"{where}.name: exceeds {MAX_TEXT_CHARS} chars")
    if "area_id" in port and _port_id(port) is None:
        out.append(
            f"{where}.area_id: must be a non-empty string of at most {MAX_AREA_ID_CHARS} chars"
        )
    if port.get("dir") not in PORT_DIR_ENUM:
        out.append(
            f'{where}.dir: is required and must be "in" or "out": '
            "it says which side of the block the port is"
        )
    for key in _PORT_TEXT_KEYS:
        if key in port:
            _check_text(port[key], f"{where}.{key}", out)
    for key, allowed in (
        ("code", CODE_ENUM),
        ("code_source", CODE_SOURCE_ENUM),
        ("kind", KIND_ENUM),
        ("frame", FRAME_ENUM),
        ("positioning", POSITIONING_ENUM),
    ):
        if port.get(key) is not None and port[key] not in allowed:
            out.append(f"{where}.{key}: must be one of {list(allowed)} or null")
    signed = port.get("signed")
    if signed is not None and not isinstance(signed, bool):
        out.append(f"{where}.signed: must be a boolean or null")
    kind = port.get("kind")
    if isinstance(signed, bool) and kind in KIND_ENUM:
        if kind.startswith("SignedPercentage") and not signed:
            out.append(f"{where}.signed: kind {kind} requires signed true")
        if kind.startswith("Percentage") and signed:
            out.append(f"{where}.signed: kind {kind} requires signed false")
    bins = port.get("min_bins_that_pass")
    if bins is not None and (not _is_int(bins) or bins < 1):
        out.append(f"{where}.min_bins_that_pass: must be an integer >= 1 or null")
    if port.get("fits") is not None:
        for i, fit in enumerate(_check_list(port["fits"], f"{where}.fits", MAX_FITS, out)):
            _validate_fit(fit, f"{where}.fits[{i}]", out)
    _validate_port_fit(port, where, out)


def _validate_port_fit(port: dict[str, Any], where: str, out: list[str]) -> None:
    """``body_role``, ``size_rule`` and ``precision`` on one port.

    Data only: a size rule is never evaluated.
    """
    if "body_role" in port:
        role = port["body_role"]
        if not isinstance(role, str) or role not in BODY_PORT_ROLES:
            out.append(
                f"{where}.body_role: must be a role id or role-set id from the body vocabulary"
            )
    if "size_rule" in port:
        rule, at = port["size_rule"], f"{where}.size_rule"
        if not isinstance(rule, dict):
            out.append(f"{at}: must be an object with x, y and z")
        else:
            for key in rule:
                if key not in SIZE_AXES:
                    out.append(f"{at}.{key}: is not a known field")
            for axis in SIZE_AXES:
                if axis not in rule:
                    out.append(f"{at}.{axis}: is required")
                    continue
                item = rule[axis]
                if _is_int(item) and item > 0:
                    continue
                if isinstance(item, dict):
                    for key in item:
                        if key not in ("per_role", "cells_each", "order"):
                            out.append(f"{at}.{axis}.{key}: is not a known field")
                    if "order" in item and not (
                        item["order"] == "joints_used"
                        and item.get("per_role") in ("joints_used", "joints_required")
                    ):
                        out.append(
                            f"{at}.{axis}.order: must be joints_used, and only with per_role "
                            "joints_used or joints_required"
                        )
                    if item.get("per_role") not in SIZE_PER_ROLE_SETS:
                        out.append(
                            f"{at}.{axis}.per_role: must be one of {', '.join(SIZE_PER_ROLE_SETS)}"
                        )
                    cells = item.get("cells_each")
                    if not (_is_int(cells) and cells > 0):
                        out.append(f"{at}.{axis}.cells_each: must be a positive whole number")
                    if "body_role" not in port:
                        out.append(f"{where}.body_role: is required when a size_rule uses per_role")
                else:
                    out.append(
                        f"{at}.{axis}: must be a positive whole number or {{per_role, cells_each}}"
                    )
    _validate_port_set_fields(port, where, out)
    if "precision" in port:
        prec, at = port["precision"], f"{where}.precision"
        if not isinstance(prec, dict):
            out.append(f"{at}: must be an object with deg_per_bin and source")
        else:
            for key in prec:
                if key not in ("deg_per_bin", "source"):
                    out.append(f"{at}.{key}: is not a known field")
            step = prec.get("deg_per_bin")
            if not (_is_num(step) and math.isfinite(step) and step > 0):
                out.append(f"{at}.deg_per_bin: must be a number above 0")
            if prec.get("source") not in PRECISION_SOURCES:
                out.append(f"{at}.source: must be one of {', '.join(PRECISION_SOURCES)}")


def _validate_port_set_fields(port: dict[str, Any], where: str, out: list[str]) -> None:
    """Author-entered ``port_set`` {id, version, port}, ``side`` and ``required`` on one port.

    ``port_set`` must name a set, version and port in the standard port-set file; when the port also
    has a ``body_role`` it must be the role (set) that port drives.
    """
    if port.get("side") is not None and port["side"] not in BODY_SIDES:
        out.append(
            f"{where}.side: must be one of {', '.join(BODY_SIDES)} (leave it out when either fits)"
        )
    if port.get("required") is not None and not isinstance(port["required"], bool):
        out.append(f"{where}.required: must be true or false")
    ref = port.get("port_set")
    if ref is None:
        return
    at = f"{where}.port_set"
    if not isinstance(ref, dict):
        out.append(f"{at}: must be an object with id, version and port")
        return
    for key in ref:
        if key not in ("id", "version", "port"):
            out.append(f"{at}.{key}: is not a known field")
    versions = PORT_SETS.get(ref["id"]) if isinstance(ref.get("id"), str) else None
    if versions is None:
        out.append(f"{at}.id: must be one of {', '.join(PORT_SETS)}")
        return
    ports = versions.get(ref["version"]) if _is_int(ref.get("version")) else None
    if ports is None:
        out.append(f"{at}.version: {ref['id']} has versions {', '.join(map(str, versions))}")
        return
    drives = ports.get(ref["port"]) if isinstance(ref.get("port"), str) else None
    if drives is None:
        out.append(f"{at}.port: {ref['id']} has ports {', '.join(ports)}")
    elif "body_role" in port and port["body_role"] != drives:
        out.append(f"{where}.body_role: port {ref['port']} of {ref['id']} drives {drives}")


def _validate_fit(fit: Any, where: str, out: list[str]) -> None:
    _check_object(fit, _FITS_KEYS, where, ("io_kind", "note"), out)
    if not isinstance(fit, dict):
        return
    for key, allowed in (("frame", FRAME_ENUM), ("positioning", POSITIONING_ENUM)):
        if fit.get(key) is not None and fit[key] not in allowed:
            out.append(f"{where}.{key}: must be one of {list(allowed)} or null")
    mb = fit.get("min_bins")
    if mb is not None and (not _is_int(mb) or mb < 1):
        out.append(f"{where}.min_bins: must be an integer >= 1 or null")


def missing_mandatory_keys(doc: Any) -> list[str]:
    """One problem per port per absent mandatory key (``None`` is unknown, not absent).

    Composer reports and enforces this at save and publish; this is the same rule for an agent
    checking a draft before handing it over. ``validate_author_fields`` does not require keys.
    """
    out: list[str] = []
    ports = doc.get("ports") if isinstance(doc, dict) else None
    for i, port in enumerate(ports if isinstance(ports, list) else []):
        if not isinstance(port, dict):
            continue
        label = port.get("name") or f"ports[{i}]"
        if port.get("dir") in PORT_DIR_ENUM:
            label = f"{label} ({port['dir']})"
        out.extend(
            f"{label}: mandatory key {key!r} is absent (use null for unknown)"
            for key in MANDATORY_PORT_KEYS
            if key not in port
        )
    return out


# --------------------------------------------------------------------------------------
# Port contract check
# --------------------------------------------------------------------------------------

PASS = "pass"
FAIL = "fail"
SKIPPED = "skipped"

#: Datasheet drive scalars compared with the live area, mapped to live_area keys.
_DRIVE_KEYS: tuple[tuple[str, str], ...] = (
    ("threshold", "threshold"),
    ("psp", "psp"),
    ("leak", "leak"),
    ("refractory", "refractory"),
    ("accumulate", "accumulate"),
)


def _triplet(value: Any) -> list[int] | None:
    if isinstance(value, dict) and all(k in value for k in ("x", "y", "z")):
        return [value["x"], value["y"], value["z"]]
    if isinstance(value, (list, tuple)) and len(value) == 3:
        return list(value)
    return None


def live_area_from_properties(props: dict[str, Any]) -> dict[str, Any]:
    """Project ``get_area_parameters`` / ``inspect_cortical_area`` output to the live-area keys.

    Reads only what FEAGI reports. ``code`` and ``bins`` are not in the genome for custom
    areas; the caller supplies them (``live_area['code']`` / ``live_area['bins']``). For an
    IPU or OPU the kind, signed, frame and positioning come from ``cortical_group``,
    ``coding_signage``, ``encoding_type`` (frame) and ``encoding_format`` (positioning). The
    kind of a percentage area is left None for the caller to fill from the cortical
    template. ``shape`` stays the
    total voxel size; ``per_device_shape`` is the per-device size (``dev_count`` multiplies X).
    """
    shape = _triplet(props.get("cortical_dimensions"))
    per_device = _triplet(props.get("cortical_dimensions_per_device"))
    dev_count = props.get("dev_count") if _is_int(props.get("dev_count")) else None
    if (
        per_device is None
        and shape is not None
        and dev_count
        and dev_count > 1
        and shape[0] % dev_count == 0
    ):
        per_device = [shape[0] // dev_count, shape[1], shape[2]]
    live: dict[str, Any] = {
        "shape": shape,
        "per_device_shape": per_device if per_device is not None else shape,
        "threshold": props.get("neuron_fire_threshold"),
        "psp": props.get("neuron_post_synaptic_potential"),
        "leak": props.get("neuron_leak_coefficient"),
        "refractory": props.get("neuron_refractory_period"),
        "accumulate": props.get("neuron_mp_charge_accumulation"),
        "encoding_type": props.get("encoding_type"),
        "encoding_format": props.get("encoding_format"),
    }
    fields = io_area_fields(props)
    if fields.get("io_kind") in ("sensory", "motor_output"):
        live.update(
            io_kind=fields["io_kind"],
            kind=fields["kind"],
            signed=fields["signed"],
            decoded_frame=fields["frame_change_handling"],
            decoded_positioning=fields["positioning"],
        )
    return live


def _row(
    check: str,
    status: str,
    expected: Any = None,
    observed: Any = None,
    tolerance: Any = None,
    detail: str = "",
) -> dict[str, Any]:
    return {
        "check": check,
        "status": status,
        "expected": expected,
        "observed": observed,
        "tolerance": tolerance,
        "detail": detail,
    }


def _within(expected: Any, observed: Any, rel_tol: float) -> bool:
    if isinstance(expected, bool) or isinstance(observed, bool):
        return bool(expected == observed)
    if _is_num(expected) and _is_num(observed):
        return math.isclose(float(expected), float(observed), rel_tol=rel_tol, abs_tol=0.0)
    return bool(expected == observed)


def check_port_contract(
    port_row: dict[str, Any],
    live_area: dict[str, Any],
    *,
    drive_rel_tolerance: float | None = None,
    latency_tolerance_bursts: int | None = None,
) -> dict[str, Any]:
    """Compare one datasheet port row with a live area; per-check pass/fail with numbers.

    ``port_row`` is a datasheet port (``shape``, ``code``, ``dir``, ``drive``,
    ``latency_bursts``, ``min_bins_that_pass``, ...). ``live_area`` may hold ``shape``,
    ``bins`` (value bins the integrator drives or reads), ``code``, ``dir``, the drive scalars
    from :func:`live_area_from_properties`, ``observed_latency_bursts`` and ``responded``
    (probe outputs). A check whose datasheet value is null, or whose live value is missing,
    is ``skipped`` (never a silent pass). Nothing is changed or fixed.

    Tolerances: the contract has no tolerance field. A port's ``drive.tolerance_rel`` or
    ``latency_tolerance_bursts`` on the row is honoured if present, else the keyword argument,
    else exact (0). The tolerance used is reported with each check.

    When both the row and ``live_area`` carry an ``area_id`` the two are compared as an
    ``area_id`` check; the id is artifact-local, so it only applies to the block's own artifact.

    Returns ``{"port", "passed", "checks": [...]}``; ``passed`` is True when no check failed
    and at least one passed, False when any failed, None when everything was skipped.
    """
    checks: list[dict[str, Any]] = []
    raw_drive = port_row.get("drive")
    drive: dict[str, Any] = raw_drive if isinstance(raw_drive, dict) else {}

    def compare(
        check: str, expected: Any, observed: Any, tol: Any = None, ok: bool | None = None
    ) -> None:
        if expected is None:
            checks.append(_row(check, SKIPPED, detail="datasheet states no value"))
        elif observed is None:
            checks.append(_row(check, SKIPPED, expected, detail="live value not available"))
        else:
            good = (expected == observed) if ok is None else ok
            checks.append(_row(check, PASS if good else FAIL, expected, observed, tol))

    is_io = live_area.get("io_kind") in ("sensory", "motor_output")
    row_id, live_id = port_row.get("area_id"), live_area.get("area_id")
    if isinstance(row_id, str) and isinstance(live_id, str):
        compare("area_id", row_id, live_id)
    compare("dir", port_row.get("dir"), live_area.get("dir"))
    if is_io:
        _io_checks(port_row, live_area, compare, checks)
    else:
        compare("shape", _as_list(port_row.get("shape")), _as_list(live_area.get("shape")))
    compare("code", port_row.get("code"), live_area.get("code"))

    min_bins = port_row.get("min_bins_that_pass")
    live_bins = live_area.get("bins")
    compare(
        "bins",
        min_bins,
        live_bins,
        ">= min_bins_that_pass",
        ok=(_is_num(min_bins) and _is_num(live_bins) and live_bins >= min_bins),
    )

    rel: Any = drive.get("tolerance_rel", drive_rel_tolerance)
    rel = float(rel) if _is_num(rel) else 0.0
    for sheet_key, live_key in _DRIVE_KEYS:
        expected = drive.get(sheet_key)
        observed = live_area.get(live_key)
        compare(
            f"drive.{sheet_key}",
            expected,
            observed,
            f"rel {rel}",
            ok=_within(expected, observed, rel) if expected is not None else None,
        )

    lat_tol: Any = port_row.get("latency_tolerance_bursts", latency_tolerance_bursts)
    lat_tol = int(lat_tol) if _is_int(lat_tol) else 0
    expected_lat = port_row.get("latency_bursts")
    observed_lat = live_area.get("observed_latency_bursts")
    compare(
        "latency_bursts",
        expected_lat,
        observed_lat,
        f"+/- {lat_tol} bursts",
        ok=(
            _is_num(expected_lat)
            and _is_num(observed_lat)
            and abs(observed_lat - expected_lat) <= lat_tol
        ),
    )
    if live_area.get("responded") is not None:
        checks.append(
            _row(
                "path_responds",
                PASS if live_area["responded"] is True else FAIL,
                True,
                live_area["responded"],
                detail="stimulus probe: the port's path responded within the datasheet latency",
            )
        )

    failed = [c for c in checks if c["status"] == FAIL]
    passed_any = any(c["status"] == PASS for c in checks)
    result = {
        "port": port_row.get("name"),
        "dir": port_row.get("dir"),
        "passed": False if failed else (True if passed_any else None),
        "failed_checks": [c["check"] for c in failed],
        "checks": checks,
    }
    if is_io:
        result["advisory"] = _advisory(port_row, live_area)
    return result


def _as_list(value: Any) -> Any:
    return list(value) if isinstance(value, (list, tuple)) else value


def _xy(shape: Any) -> Any:
    return list(shape[:2]) if isinstance(shape, (list, tuple)) and len(shape) == 3 else None


def _live_flag(live_area: dict[str, Any], live_key: str, decoded_key: str) -> tuple[Any, str]:
    """Live frame or positioning: FEAGI's reported value, else the decoded id's."""
    live = live_area.get(live_key)
    if isinstance(live, str) and live.strip():
        return live.strip(), ""
    return live_area.get(decoded_key), "live encoding not reported; read from the cortical id"


def _io_checks(
    port_row: dict[str, Any],
    live_area: dict[str, Any],
    compare: Any,
    checks: list[dict[str, Any]],
) -> None:
    """Checks for a live IPU or OPU area playing a port: kind, signed, frame, positioning, Z.

    A device area is not the port itself: block bins and device bins differ and the adapter
    converts. So X and Y use the per-device size (``dev_count`` multiplies X) and Z depth is
    judged against the port's ``fits`` and ``min_bins_that_pass``, never as equal to the
    port's bins.
    """
    compare("kind", port_row.get("kind"), live_area.get("kind"))
    compare("signed", port_row.get("signed"), live_area.get("signed"))
    for check, port_key, live_key, decoded_key in (
        ("frame", "frame", "encoding_type", "decoded_frame"),
        ("positioning", "positioning", "encoding_format", "decoded_positioning"),
    ):
        observed, note = _live_flag(live_area, live_key, decoded_key)
        compare(check, port_row.get(port_key), observed)
        if note and checks[-1]["status"] != SKIPPED:
            checks[-1]["detail"] = note
    per_device = live_area.get("per_device_shape")
    compare("shape_xy", _xy(port_row.get("shape")), _xy(per_device))
    z = per_device[2] if isinstance(per_device, (list, tuple)) and len(per_device) == 3 else None
    fits = [f for f in (port_row.get("fits") or []) if isinstance(f, dict)]
    matching = [f for f in fits if _fit_matches(f, live_area)]
    if fits:
        compare(
            "fits",
            [f.get("note") or {k: f.get(k) for k in ("frame", "positioning")} for f in fits],
            [live_area.get("kind"), live_area.get("decoded_frame")],
            "any fits entry matches the live kind, frame and positioning",
            ok=bool(matching),
        )
    need = [f["min_bins"] for f in matching if _is_int(f.get("min_bins"))]
    if not need and _is_int(port_row.get("min_bins_that_pass")):
        need = [port_row["min_bins_that_pass"]]
    floor = min(need) if need else None
    compare(
        "z_depth",
        floor,
        z,
        ">= fits min_bins (else min_bins_that_pass)",
        ok=_is_num(floor) and _is_num(z) and z >= floor,
    )


def _fit_matches(fit: dict[str, Any], live_area: dict[str, Any]) -> bool:
    """A ``fits`` entry matches when every state it makes agrees with the live area."""
    if fit.get("io_kind") is not None and fit["io_kind"] != live_area.get("kind"):
        return False
    for key, live_key, decoded_key in (
        ("frame", "encoding_type", "decoded_frame"),
        ("positioning", "encoding_format", "decoded_positioning"),
    ):
        if fit.get(key) is not None and fit[key] != _live_flag(live_area, live_key, decoded_key)[0]:
            return False
    return True


def _advisory(port_row: dict[str, Any], live_area: dict[str, Any]) -> list[str]:
    """Plain-text hints for the adapter. Advisory only: nothing is wired or changed."""
    notes = [
        "Block bins and device bins are different: the adapter converts between them "
        "(port Z is the block's bins, the device area has its own Z)."
    ]
    code = port_row.get("code")
    kind = live_area.get("kind")
    if isinstance(kind, str) and kind != port_row.get("kind") and port_row.get("kind"):
        notes.append(
            f"Device kind {kind} differs from port kind {port_row['kind']}: an adapter "
            "conversion is needed; none is applied here."
        )
    if code == "thermometer":
        notes.append(
            "A thermometer port can be fed by expanding a value into bins "
            "(expand_value_to_bins, thermometer only)."
        )
    elif code in ("binary", "one-hot", "value plane", "rate"):
        notes.append(
            f"No named conversion exists for a {code} port; measure the encoding the "
            "adapter must produce."
        )
    return notes
