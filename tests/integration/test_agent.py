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

import pytest
from dotenv import load_dotenv
from google.adk.agents.run_config import RunConfig, StreamingMode
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from app.agent import app as adk_app
from app.memory.persistent_memory import (
    PersistentMemoryService,
    flush_pending_memory_tasks,
)

load_dotenv()


@pytest.mark.asyncio
async def test_agent_stream(tmp_path) -> None:
    """Integration test verifying end-to-end streaming response with plugins and memory."""
    session_service = InMemorySessionService()
    memory_service = PersistentMemoryService(db_path=tmp_path / "integration_memory.db")

    session = await session_service.create_session(user_id="ponzio_test", app_name="app")
    runner = Runner(
        app=adk_app,
        session_service=session_service,
        memory_service=memory_service,
    )

    message = types.Content(
        role="user",
        parts=[
            types.Part.from_text(
                text="Check our fixture details against Belgrano and our recent match lineups."
            )
        ],
    )

    events = []
    async for event in runner.run_async(
        new_message=message,
        user_id="ponzio_test",
        session_id=session.id,
        run_config=RunConfig(streaming_mode=StreamingMode.SSE),
    ):
        events.append(event)

    await flush_pending_memory_tasks()
    assert len(events) > 0, "Expected at least one message"

    has_text_content = any(
        event.content
        and event.content.parts
        and any(part.text for part in event.content.parts)
        for event in events
    )
    assert has_text_content, "Expected at least one message with text content"
