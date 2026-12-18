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

"""PII-safe tactical event compaction for long matchday planning conversations."""

from __future__ import annotations

from google.adk.apps.app import EventsCompactionConfig
from google.adk.apps.llm_event_summarizer import LlmEventSummarizer
from google.adk.events.event import Event
from google.adk.models import Gemini
from google.genai import types

from app.app_utils.observability import PiiRedactor, get_pii_redactor
from app.config import get_config

RIVER_COMPACTION_PROMPT = """\
[CONTEXT COMPACTION - REFERENCE ONLY]
Summarize the earlier River Plate matchday planning turns concisely so the
Sporting Director workflow stays sharp without losing constraints.

Include:
1. Primary conversation language.
2. Target opponent, competition, and Ponzio's tactical constraints (e.g., yellow-card protection, formation preference).
3. Exact tool names called and key squad availability/ineligibility findings.
4. Any pending or confirmed Starting XI decisions.

Rules:
- Never include private personal data (emails, phone numbers, DNIs).
- Preserve player names, formations, and card counts verbatim.

Conversation history:
{conversation_history}
"""


class RiverTacticalSummarizer(LlmEventSummarizer):
    """ADK LlmEventSummarizer that scrubs PII before summarizing event history."""

    def __init__(
        self,
        model_name: str | None = None,
        redactor: PiiRedactor | None = None,
    ) -> None:
        resolved_model = model_name or get_config().routing.model_for_role("summarizer")
        llm = Gemini(
            model=resolved_model,
            retry_options=types.HttpRetryOptions(attempts=3),
        )
        super().__init__(llm=llm, prompt_template=RIVER_COMPACTION_PROMPT)
        self._redactor = redactor or get_pii_redactor()

    def _format_events_for_prompt(self, events: list[Event]) -> str:
        raw_formatted = super()._format_events_for_prompt(events)
        return self._redactor.redact_text(raw_formatted)


def build_events_compaction_config(
    model_name: str | None = None,
) -> EventsCompactionConfig:
    """Create ADK sliding-window compaction configuration for long sessions."""
    return EventsCompactionConfig(
        summarizer=RiverTacticalSummarizer(model_name=model_name),
        token_threshold=24_000,
        event_retention_size=8,
        compaction_interval=6,
        overlap_size=2,
    )
