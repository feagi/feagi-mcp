"""Coding numbers of the unit-create request (no live FEAGI)."""

from feagi_mcp.cortical_id_decode import configuration_number


class TestConfigurationFlag:
    """Flag bitmask derivation mirrors the Rust source of truth."""

    def test_percentage_absolute_linear_is_one(self):
        flag, err = configuration_number("percentage", "absolute", "linear")
        assert err is None
        assert flag == 1

    def test_incremental_sets_bit_8(self):
        flag, err = configuration_number("percentage", "incremental", "linear")
        assert err is None
        assert flag == 1 | (1 << 8)

    def test_fractional_sets_bit_9(self):
        flag, err = configuration_number("percentage", "absolute", "fractional")
        assert err is None
        assert flag == 1 | (1 << 9)

    def test_boolean_variant_is_zero(self):
        flag, err = configuration_number("boolean", "absolute", "linear")
        assert err is None
        assert flag == 0

    def test_unsupported_variant_errors(self):
        flag, err = configuration_number("pose_estimation", "absolute", "linear")
        assert flag is None
        assert err is not None

    def test_boolean_rejects_non_neutral_framing(self):
        # Boolean has no frame-change axis; a non-neutral value is an explicit error.
        flag, err = configuration_number("boolean", "incremental", "linear")
        assert flag is None
        assert "frame-change" in err
