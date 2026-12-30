"""Cortical area metadata for semantic information about area types and capabilities."""

from typing import Any

CORTICAL_TYPE_METADATA = {
    "opse": {
        "category": "motor_control",
        "type": "servo_motor",
        "purpose": "Controls servo motors with precise angular positioning",
        "capabilities": ["angular_control", "absolute_positioning", "incremental_control"],
        "supported_devices": ["servo", "actuator"],
        "data_format": "angle_commands",
        "typical_use": "Robot joint control, camera positioning, gripper control",
    },
    "omot": {
        "category": "motor_control",
        "type": "general_motor",
        "purpose": "Controls general motor outputs and movement actuators",
        "capabilities": ["velocity_control", "direction_control"],
        "supported_devices": ["dc_motor", "stepper_motor", "velocity_controller"],
        "data_format": "velocity_commands",
        "typical_use": "Wheel motors, linear actuators, continuous rotation motors",
    },
    "ogaz": {
        "category": "vision_control",
        "type": "gaze_control",
        "purpose": "Controls camera gaze direction and eye movement",
        "capabilities": ["pan_control", "tilt_control", "focus_control"],
        "supported_devices": ["camera_gimbal", "eye_actuator"],
        "data_format": "pan_tilt_coordinates",
        "typical_use": "Camera positioning, visual attention, eye tracking systems",
    },
    "oimg": {
        "category": "vision_output",
        "type": "image_output",
        "purpose": "Generates visual output and image data",
        "capabilities": ["image_generation", "visual_feedback"],
        "supported_devices": ["display", "image_processor"],
        "data_format": "image_data",
        "typical_use": "Visual imagination, image generation, visual feedback",
    },
    "oseg": {
        "category": "vision_processing",
        "type": "object_segmentation",
        "purpose": "Outputs segmented object detection and classification",
        "capabilities": ["object_detection", "image_segmentation", "classification"],
        "supported_devices": ["vision_processor", "object_detector"],
        "data_format": "single_layer_class_map_potential_is_(class_id+1)/class_count",
        "typical_use": "Object recognition, scene understanding, visual categorization",
    },
    "onet": {
        "category": "language",
        "type": "text_output",
        "purpose": "Generates natural language text output",
        "capabilities": ["text_generation", "language_output", "communication"],
        "supported_devices": ["text_interface", "speech_synthesizer"],
        "data_format": "text_strings",
        "typical_use": "Language generation, communication, text responses",
    },
    "ocnt": {
        "category": "control",
        "type": "counter_control",
        "purpose": "Generates counter or control signals",
        "capabilities": ["counting", "control_signals", "state_tracking"],
        "supported_devices": ["counter", "state_controller"],
        "data_format": "numeric_values",
        "typical_use": "Counting tasks, state management, control logic",
    },
    "isvi": {
        "category": "vision_input",
        "type": "visual_sensor",
        "purpose": "Processes visual input from cameras or image sensors",
        "capabilities": ["image_input", "visual_processing"],
        "supported_devices": ["camera", "image_sensor"],
        "data_format": "raw_image_data",
        "typical_use": "Camera input, visual perception, image capture",
    },
    "iimg": {
        "category": "vision_input",
        "type": "simple_vision",
        "purpose": "Receives RGB simple-vision frames as a 3-layer image IPU",
        "capabilities": ["image_input", "rgb_layers"],
        "supported_devices": ["camera", "video_controller"],
        "data_format": "rgb_voxel_potentials",
        "typical_use": "Simple vision, webcam, video-controller iimg areas",
    },
    "isig": {
        "category": "vision_input",
        "type": "image_sensor",
        "purpose": "Receives image-sensor frames as a vision IPU",
        "capabilities": ["image_input"],
        "supported_devices": ["camera", "image_sensor"],
        "data_format": "image_voxel_potentials",
        "typical_use": "Image-sensor input",
    },
    "isvm": {
        "category": "vision_input",
        "type": "vision_encoder",
        "purpose": "Vision encoder IPU used by some embodiment packs",
        "capabilities": ["image_input", "visual_processing"],
        "supported_devices": ["camera"],
        "data_format": "encoded_vision",
        "typical_use": "Encoded / pack-specific vision input",
    },
    "iten": {
        "category": "language_input",
        "type": "text_input",
        "purpose": "Processes natural language text input",
        "capabilities": ["text_input", "language_understanding"],
        "supported_devices": ["keyboard", "text_interface"],
        "data_format": "text_strings",
        "typical_use": "Text input, language understanding, command parsing",
    },
    "icnt": {
        "category": "control_input",
        "type": "counter_input",
        "purpose": "Receives counter or control input signals",
        "capabilities": ["counting_input", "state_input"],
        "supported_devices": ["counter_sensor", "state_monitor"],
        "data_format": "numeric_values",
        "typical_use": "State monitoring, counter input, control feedback",
    },
}


def get_semantic_info(subtype: Any) -> dict[str, Any]:
    """Semantic information about a cortical area from its ``cortical_subtype``.

    Args:
        subtype: ``cortical_subtype`` of the area record (e.g. ``omot``, ``isvi``)

    Returns:
        Dictionary with semantic information including type, purpose, capabilities
    """
    if not isinstance(subtype, str) or subtype not in CORTICAL_TYPE_METADATA:
        return {
            "area_type": "unknown",
            "category": "unknown",
            "purpose": "Unknown cortical area type",
            "capabilities": [],
            "supported_devices": [],
            "data_format": "unknown",
            "typical_use": "No metadata available",
        }

    metadata = CORTICAL_TYPE_METADATA[subtype].copy()
    metadata["area_type"] = subtype
    return metadata


def enrich_area_list(areas: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Semantic metadata for each area record, with its cortical id.

    Args:
        areas: Area records from FEAGI

    Returns:
        List of dictionaries with ID and semantic information
    """
    enriched = []
    for area in areas:
        info = get_semantic_info(area.get("cortical_subtype"))
        info["id"] = area.get("cortical_id")
        enriched.append(info)
    return enriched


# Spoken names that do not appear in IPU titles such as ``iimg Unit 0``.
_AREA_SEARCH_ALIASES: dict[str, tuple[str, ...]] = {
    "vision": ("iimg", "isvi", "isvm", "isig", "camera", "image"),
    "simple vision": ("iimg", "isig"),
    "simple_vision": ("iimg", "isig"),
    "segmented vision": ("isvi",),
    "segmented_vision": ("isvi",),
    "camera": ("iimg", "isvi", "isvm", "isig", "camera"),
    "image": ("iimg", "isig", "image"),
}


def expand_area_search_tokens(needle: str) -> tuple[str, ...]:
    """Return the lowercased needle plus alias tokens for IPU/OPU slang."""
    text = needle.strip().lower()
    if not text:
        return ()
    extras = _AREA_SEARCH_ALIASES.get(text, ())
    return (text, *extras)


def area_title_matches_search(name: str, needle: str) -> bool:
    """True when an area title contains the needle or a known alias token."""
    name_l = name.lower()
    return any(token in name_l for token in expand_area_search_tokens(needle) if token)


def area_record_matches_name_search(area: dict[str, Any], needle: str) -> bool:
    """Match a catalog row by title or subtype."""
    text = needle.strip()
    if not text:
        return True
    tokens = expand_area_search_tokens(text)
    if not tokens:
        return True

    for key in ("cortical_name", "name", "friendly_name"):
        raw = area.get(key)
        if isinstance(raw, str) and any(token in raw.lower() for token in tokens if token):
            return True

    subtype = str(area.get("cortical_subtype") or "").strip().lower()
    return bool(subtype and subtype in tokens)
