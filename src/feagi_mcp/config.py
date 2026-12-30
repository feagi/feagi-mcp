"""Configuration management for FEAGI MCP server."""

from pydantic_settings import BaseSettings, SettingsConfigDict


class FeagiMcpConfig(BaseSettings):
    """Configuration for FEAGI MCP server."""

    model_config = SettingsConfigDict(
        env_prefix="FEAGI_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    #: Composer public REST root (HTTPS), no trailing slash. Example:
    #: ``https://staging-api.brainsforrobots.com``. When empty,
    #: ``composer_*`` MCP tools return ``composer_base_url_not_configured``.
    composer_base_url: str = ""

    host: str = "localhost"
    port: int = 8000
    timeout_seconds: float = 30.0
    #: How long ``load_genome_from_file`` keeps polling FEAGI health after the upload
    #: request itself timed out. FEAGI keeps building server-side (its own build
    #: timeout is 300 s), so this matches it. Override with
    #: ``FEAGI_GENOME_UPLOAD_CONFIRM_TIMEOUT_SECONDS``.
    genome_upload_confirm_timeout_seconds: float = 300.0
    #: Poll interval for that post-check. ``FEAGI_GENOME_UPLOAD_CONFIRM_INTERVAL_SECONDS``.
    genome_upload_confirm_interval_seconds: float = 5.0
    #: Short probe used by ``diagnose_feagi_runtime`` so a dead FEAGI process
    #: does not consume ``timeout_seconds``. Override with
    #: ``FEAGI_PROBE_TIMEOUT_SECONDS``.
    probe_timeout_seconds: float = 5.0
    max_retries: int = 3
    connection_check_interval_seconds: float = 5.0


def load_config() -> FeagiMcpConfig:
    """Load configuration from environment variables."""
    return FeagiMcpConfig()
