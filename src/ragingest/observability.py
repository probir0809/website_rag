"""Logfire setup: one call wires tracing, structured logs and HTTP instrumentation.

Conventions used across the codebase:
- one span per pipeline stage (``stage.fetch``, ``stage.parse`` ...)
- one child span per page, carrying ``site_id`` / ``url`` / outcome attributes
- ``logfire.info/warn/error`` with ``{placeholders}`` → structured attributes,
  searchable in the Logfire UI (never f-strings for log messages)

Without a ``LOGFIRE_TOKEN`` everything still works and logs go to the console
only, so the project runs for anyone who clones it.
"""

from __future__ import annotations

import logging
from importlib.metadata import PackageNotFoundError, version

import logfire

from ragingest.config.settings import Settings

SERVICE_NAME = "ragingest"
_configured = False


def _service_version() -> str:
    try:
        return version("ragingest")
    except PackageNotFoundError:  # running from a source checkout
        return "0.0.0+local"


def setup_observability(settings: Settings, *, console: bool = True) -> None:
    """Configure Logfire once per process. Safe to call multiple times."""
    global _configured
    if _configured:
        return

    token = settings.logfire_token.get_secret_value() if settings.logfire_token else None
    logfire.configure(
        token=token,
        send_to_logfire="if-token-present",
        service_name=SERVICE_NAME,
        service_version=_service_version(),
        environment=settings.environment,
        min_level=settings.log_level,
        console=(
            logfire.ConsoleOptions(
                min_log_level=settings.log_level,
                span_style="show-parents",
                show_project_link=False,
            )
            if console
            else False
        ),
        # Logfire's default scrubbing already redacts values that look like
        # secrets (api_key, token, password ...). Keep it on.
    )

    # Every outgoing HTTP call (crawler, Gemini, Qdrant REST) becomes a span.
    logfire.instrument_httpx()

    # Route stdlib logging from third-party libraries into Logfire too.
    root = logging.getLogger()
    root.handlers[:] = [logfire.LogfireLoggingHandler()]
    root.setLevel(logging.WARNING)  # libraries are chatty; our own logs go via logfire.*

    _configured = True
