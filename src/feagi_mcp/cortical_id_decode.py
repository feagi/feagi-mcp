"""What an IPU/OPU area carries: kind, unit, subunit and coding, read from its FEAGI record.

A sensor or motor cortical id says none of this (its bytes are random), so nothing here reads
an id. The fields come from the area record: ``cortical_group``, ``cortical_subtype``,
``unit_id`` / ``group_id``, ``subunit_id``, ``coding_signage``, ``encoding_type`` /
``coding_behavior`` and ``encoding_format`` / ``coding_type``.

The configuration flag numbers (``config_value`` in the cortical templates) pack:

    bits 0-3   — variant discriminant
    bit  8     — frame-change handling: absolute = 0, incremental = 1 (Boolean has none)
    bit  9     — percentage neuron positioning: linear = 0, fractional = 1
    bits 10-12 — pose schema (PoseEstimation only)
"""

from __future__ import annotations

from typing import Any

_VARIANT_MASK = 0x0F
_FRAME_CHANGE_SHIFT = 8
_POSITIONING_SHIFT = 9

#: Variant discriminant (flag bits 0-3) to ``IOCorticalAreaConfigurationFlag`` kind name, as in
#: ``io_cortical_area_configuration_flag.rs`` ``try_from_data_type_configuration_flag``.
_VARIANT_KINDS: dict[int, str] = {
    0: "Boolean",
    1: "Percentage",
    2: "Percentage2D",
    3: "Percentage3D",
    4: "Percentage4D",
    5: "SignedPercentage",
    6: "SignedPercentage2D",
    7: "SignedPercentage3D",
    8: "SignedPercentage4D",
    9: "CartesianPlane",
    10: "Misc",
    11: "PoseEstimation",
}
#: Variants whose flag carries the positioning bit (bit 9); the others have no positioning axis.
_POSITIONING_VARIANTS = frozenset(range(1, 9))


# Variant discriminants (bits 0-7), mirroring the Rust enum ordering.
_VARIANT_CODES: dict[str, int] = {
    "boolean": 0,
    "percentage": 1,
    "percentage_2d": 2,
    "percentage_3d": 3,
    "percentage_4d": 4,
    "signed_percentage": 5,
    "signed_percentage_2d": 6,
    "signed_percentage_3d": 7,
    "signed_percentage_4d": 8,
    "cartesian_plane": 9,
    "misc": 10,
}

# Variants whose flag carries a frame-change-handling bit.
_FRAMING_VARIANTS = set(_VARIANT_CODES) - {"boolean"}
# Variants whose flag carries a percentage-positioning bit.
_POSITIONING_VARIANT_NAMES = {
    "percentage",
    "percentage_2d",
    "percentage_3d",
    "percentage_4d",
    "signed_percentage",
    "signed_percentage_2d",
    "signed_percentage_3d",
    "signed_percentage_4d",
}

_FRAMING_BITS: dict[str, int] = {"absolute": 0, "incremental": 1}
_POSITIONING_BITS: dict[str, int] = {"linear": 0, "fractional": 1}


def configuration_number(
    variant: str,
    framing: str,
    positioning: str,
) -> tuple[int | None, str | None]:
    """The number the unit-create request takes for a coding. It has no subunit bits.

    Returns ``(flag, None)`` on success or ``(None, error_message)`` on an unsupported
    combination. Framing/positioning that a variant does not carry must be left at their
    neutral values (``absolute`` / ``linear``); passing a non-neutral value for an axis the
    variant ignores is an explicit error rather than a silent coercion.
    """
    variant_key = variant.strip().lower()
    if variant_key not in _VARIANT_CODES:
        return None, (f"unsupported variant '{variant}'; supported: {sorted(_VARIANT_CODES)}")

    framing_key = framing.strip().lower()
    if framing_key not in _FRAMING_BITS:
        return None, f"framing must be one of {sorted(_FRAMING_BITS)}; got '{framing}'"

    positioning_key = positioning.strip().lower()
    if positioning_key not in _POSITIONING_BITS:
        return None, (
            f"positioning must be one of {sorted(_POSITIONING_BITS)}; got '{positioning}'"
        )

    if variant_key not in _FRAMING_VARIANTS and framing_key != "absolute":
        return None, (
            f"variant '{variant_key}' has no frame-change axis; framing must be 'absolute'"
        )
    if variant_key not in _POSITIONING_VARIANT_NAMES and positioning_key != "linear":
        return None, (
            f"variant '{variant_key}' has no positioning axis; positioning must be 'linear'"
        )

    variant_code = _VARIANT_CODES[variant_key]
    frame_bits = _FRAMING_BITS[framing_key] if variant_key in _FRAMING_VARIANTS else 0
    pos_bits = (
        _POSITIONING_BITS[positioning_key] if variant_key in _POSITIONING_VARIANT_NAMES else 0
    )

    flag = variant_code | (frame_bits << _FRAME_CHANGE_SHIFT) | (pos_bits << _POSITIONING_SHIFT)
    return flag, None


def io_flag_datasheet_fields(flag: int) -> dict[str, Any] | None:
    """Datasheet port fields the IO configuration flag defines, or None where Rust refuses the flag.

    Mirrors ``IOCorticalAreaConfigurationFlag::try_from_data_type_configuration_flag``:
    Boolean has kind and signed (false) only; ``Percentage*`` and ``SignedPercentage*``
    also have frame and positioning; ``CartesianPlane``, ``Misc`` and ``PoseEstimation``
    have kind and frame (no datasheet rule defines their ``signed``).
    ``tests/io-flag-fixture.json`` is the table shared with Composer and feagi-core.
    """
    variant = flag & _VARIANT_MASK
    kind = _VARIANT_KINDS.get(variant)
    if kind is None:
        return None
    if variant == 0:
        return {"kind": kind, "signed": False}
    frame = "Incremental" if ((flag >> _FRAME_CHANGE_SHIFT) & 0x01) == 1 else "Absolute"
    fractional = ((flag >> _POSITIONING_SHIFT) & 0x01) == 1
    if variant in _POSITIONING_VARIANTS:
        return {
            "kind": kind,
            "signed": variant >= 5,
            "frame": frame,
            "positioning": "Fractional" if fractional else "Linear",
        }
    if fractional:
        return None
    return {"kind": kind, "frame": frame}


_IO_KIND_BY_GROUP = {"IPU": "sensory", "OPU": "motor_output"}
#: ``coding_signage`` values that name their kind. The two percentage ones do not say how many
#: values a channel has; the cortical template does (see :func:`percentage_kind`).
_KIND_BY_SIGNAGE = {
    "Boolean": "Boolean",
    "Cartesian Plane": "CartesianPlane",
    "Misc": "Misc",
    "Pose Estimation": "PoseEstimation",
}
_PERCENTAGE_SIGNED = {"Percentage Signed": True, "Percentage Unsigned": False}


def _first(area: dict[str, Any], keys: tuple[str, ...], allowed: tuple[str, ...]) -> str | None:
    return next((area[k] for k in keys if area.get(k) in allowed), None)


def _index(area: dict[str, Any], *keys: str) -> int | None:
    return next((area[k] for k in keys if type(area.get(k)) is int), None)


def io_area_fields(area: Any) -> dict[str, Any]:
    """IO fields of one FEAGI area record. ``ok`` is False when the record has no group.

    ``kind`` is None for a percentage area: fill it with :func:`percentage_kind`.
    """
    group = area.get("cortical_group") if isinstance(area, dict) else None
    if not isinstance(group, str) or not group.strip():
        return {"ok": False, "error": "no area record with a cortical_group"}
    io_kind = _IO_KIND_BY_GROUP.get(group.strip().upper(), "non_io")
    if io_kind == "non_io":
        return {"ok": True, "io_kind": io_kind}
    signage = str(area.get("coding_signage"))
    kind = _KIND_BY_SIGNAGE.get(signage)
    unit_index = _index(area, "unit_id", "group_id")
    subunit = _index(area, "subunit_id")
    return {
        "ok": True,
        "io_kind": io_kind,
        "subtype_4char": area.get("cortical_subtype"),
        "cortical_unit_index": unit_index,
        "cortical_subunit_index": subunit,
        "kind": kind,
        "signed": _PERCENTAGE_SIGNED.get(signage, False if kind else None),
        "frame_change_handling": _first(
            area, ("encoding_type", "coding_behavior"), ("Absolute", "Incremental")
        ),
        "positioning": _first(area, ("encoding_format", "coding_type"), ("Linear", "Fractional")),
        "mapping_hints": {
            "bv_unit_id": unit_index,
            "bv_subunit_id": subunit,
            "ros_connector_device_group_id": unit_index,
            "python_motor_group_from_xyzp_key": unit_index,
        },
    }


def percentage_kind(
    template: dict[str, Any], subtype: Any, subunit: Any, signed: bool
) -> str | None:
    """``Percentage*`` / ``SignedPercentage*`` of one unit area, from ``cortical_template``."""
    unit = template.get(str(subtype))
    subunits = unit.get("subunits") if isinstance(unit, dict) else None
    area = subunits.get(str(subunit)) if isinstance(subunits, dict) else None
    types = area.get("supported_data_types") if isinstance(area, dict) else None
    prefix = "SignedPercentage" if signed else "Percentage"
    for row in types if isinstance(types, list) else []:
        variant = row.get("variant") if isinstance(row, dict) else None
        if isinstance(variant, str) and variant.startswith(prefix):
            return variant
    return None
