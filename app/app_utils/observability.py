# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Structured JSON logging, PII redaction, and OpenTelemetry helpers."""

from __future__ import annotations

import json
import logging
import os
import re
import sys
from datetime import UTC, datetime
from typing import Any

from opentelemetry import trace

_STANDARD_RECORD_FIELDS = frozenset(
    {
        "args",
        "asctime",
        "created",
        "exc_info",
        "exc_text",
        "filename",
        "funcName",
        "levelname",
        "levelno",
        "lineno",
        "module",
        "msecs",
        "message",
        "msg",
        "name",
        "pathname",
        "process",
        "processName",
        "relativeCreated",
        "stack_info",
        "thread",
        "threadName",
        "taskName",
    }
)

_SENSITIVE_FIELD_KEYS = frozenset(
    {
        "agent_email",
        "agent_phone",
        "api_key",
        "bank_cbu",
        "cbu",
        "dni",
        "email",
        "medical_private_notes",
        "password",
        "phone",
        "player_dni",
        "secret",
        "token",
    }
)


class PiiRedactor:
    """Scrubs sensitive PII and credentials before logging, tracing, or storage."""

    _EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
    _PHONE_RE = re.compile(
        r"(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{2,4}\)?[\s.-]?)\d{3,4}[\s.-]?\d{4}\b"
    )
    _DNI_RE = re.compile(
        r"\b(?:DNI|doc(?:umento)?)[:\s#-]*\d{2}\.?\d{3}\.?\d{3}\b",
        re.IGNORECASE,
    )
    _CBU_RE = re.compile(r"\b(?:CBU[:\s#-]*)?\d{22}\b", re.IGNORECASE)
    _TOKEN_RE = re.compile(
        r"\b(?:AIza[0-9A-Za-z_-]{20,}|sk-[0-9A-Za-z_-]{16,}|ghp_[0-9A-Za-z]{20,})\b"
    )

    def __init__(self, use_cloud_dlp: bool = False, project_id: str = "") -> None:
        self._use_cloud_dlp = use_cloud_dlp
        self._project_id = project_id
        self._dlp_client: object | None = None

    def _redact_with_cloud_dlp(self, text: str) -> str:
        """Optionally enrich redaction via Cloud DLP when explicitly enabled."""
        if not self._use_cloud_dlp or not self._project_id or not text:
            return text
        try:
            from google.cloud import dlp_v2

            if self._dlp_client is None:
                self._dlp_client = dlp_v2.DlpServiceClient()
            parent = f"projects/{self._project_id}/locations/global"
            inspect_config = {
                "info_types": [
                    {"name": "EMAIL_ADDRESS"},
                    {"name": "PHONE_NUMBER"},
                    {"name": "CREDIT_CARD_NUMBER"},
                ]
            }
            deidentify_config = {
                "info_type_transformations": {
                    "transformations": [
                        {
                            "primitive_transformation": {
                                "replace_with_info_type_config": {}
                            }
                        }
                    ]
                }
            }
            response = self._dlp_client.deidentify_content(
                request={
                    "parent": parent,
                    "deidentify_config": deidentify_config,
                    "inspect_config": inspect_config,
                    "item": {"value": text},
                }
            )
            return response.item.value
        except Exception:
            # Never fail open: deterministic regex scrubbing still runs.
            return text

    def redact_text(self, text: str) -> str:
        """Redact PII and secret tokens from a plain string."""
        if not text:
            return text
        scrubbed = self._redact_with_cloud_dlp(text)
        scrubbed = self._TOKEN_RE.sub("[REDACTED_TOKEN]", scrubbed)
        scrubbed = self._EMAIL_RE.sub("[REDACTED_EMAIL]", scrubbed)
        scrubbed = self._DNI_RE.sub("[REDACTED_DNI]", scrubbed)
        scrubbed = self._CBU_RE.sub("[REDACTED_CBU]", scrubbed)
        scrubbed = self._PHONE_RE.sub("[REDACTED_PHONE]", scrubbed)
        return scrubbed

    def redact_value(self, value: Any) -> Any:
        """Recursively redact PII across dicts, lists, and scalar values."""
        if isinstance(value, str):
            return self.redact_text(value)
        if isinstance(value, dict):
            redacted: dict[str, Any] = {}
            for key, item in value.items():
                key_str = str(key)
                if key_str.lower() in _SENSITIVE_FIELD_KEYS:
                    redacted[key_str] = "[REDACTED]"
                else:
                    redacted[key_str] = self.redact_value(item)
            return redacted
        if isinstance(value, (list, tuple)):
            return [self.redact_value(item) for item in value]
        return value


_DEFAULT_REDACTOR = PiiRedactor(
    use_cloud_dlp=os.environ.get("USE_CLOUD_DLP", "false").lower() == "true",
    project_id=os.environ.get("GOOGLE_CLOUD_PROJECT", ""),
)


def get_pii_redactor() -> PiiRedactor:
    """Return shared PII redactor instance."""
    return _DEFAULT_REDACTOR


class JsonLogFormatter(logging.Formatter):
    """Formats log records as single-line structured JSON with trace correlation."""

    def __init__(self, redactor: PiiRedactor | None = None) -> None:
        super().__init__()
        self._redactor = redactor or get_pii_redactor()

    def format(self, record: logging.LogRecord) -> str:
        span_ctx = trace.get_current_span().get_span_context()
        trace_id = (
            format(span_ctx.trace_id, "032x") if span_ctx.is_valid else None
        )
        span_id = (
            format(span_ctx.span_id, "016x") if span_ctx.is_valid else None
        )

        payload: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": self._redactor.redact_text(record.getMessage()),
        }
        if trace_id:
            payload["trace_id"] = trace_id
            payload["span_id"] = span_id

        extra = {
            k: self._redactor.redact_value(v)
            for k, v in record.__dict__.items()
            if k not in _STANDARD_RECORD_FIELDS and not k.startswith("_")
        }
        if extra:
            payload["metadata"] = extra

        if record.exc_info:
            payload["exception"] = self._redactor.redact_text(
                self.formatException(record.exc_info)
            )
        return json.dumps(payload, default=str, ensure_ascii=False)


def configure_structured_logging(level: str | None = None) -> None:
    """Configure root logger for structured JSON output (idempotent)."""
    resolved_level = (level or os.environ.get("LOG_LEVEL", "INFO")).upper()
    root = logging.getLogger()
    root.setLevel(resolved_level)

    if any(isinstance(h.formatter, JsonLogFormatter) for h in root.handlers):
        return

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonLogFormatter())
    root.handlers = [handler]


def get_structured_logger(name: str) -> logging.Logger:
    """Return a logger configured with structured JSON formatting."""
    configure_structured_logging()
    return logging.getLogger(name)


def get_tracer(name: str = "Ponzio") -> trace.Tracer:
    """Return OpenTelemetry tracer for distributed span instrumentation."""
    return trace.get_tracer(name)


def record_intent_vs_outcome(
    logger: logging.Logger,
    *,
    agent_name: str,
    tool_name: str,
    call_id: str,
    intended_args: dict[str, Any],
    outcome_status: str,
    outcome_summary: Any,
    duration_ms: float,
    redactor: PiiRedactor | None = None,
) -> None:
    """Emit structured intent-vs-outcome log and enrich active OTel span."""
    scrub = redactor or get_pii_redactor()
    safe_intent = scrub.redact_value(intended_args)
    safe_outcome = scrub.redact_value(outcome_summary)

    span = trace.get_current_span()
    if span and span.is_recording():
        span.set_attribute("river.agent_name", agent_name)
        span.set_attribute("river.tool_name", tool_name)
        span.set_attribute("river.outcome_status", outcome_status)
        span.set_attribute("river.duration_ms", round(duration_ms, 2))
        span.set_attribute(
            "river.intent_payload",
            json.dumps(safe_intent, default=str, ensure_ascii=False)[:512],
        )

    logger.info(
        "Tool intent vs outcome recorded",
        extra={
            "event_type": "intent_vs_outcome",
            "agent_name": agent_name,
            "tool_name": tool_name,
            "call_id": call_id,
            "intended_action": {
                "tool": tool_name,
                "arguments": safe_intent,
            },
            "actual_outcome": {
                "status": outcome_status,
                "duration_ms": round(duration_ms, 2),
                "summary": safe_outcome,
            },
        },
    )
