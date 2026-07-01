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

import contextlib
import json
import logging
import os
from collections.abc import AsyncIterator
from typing import Any

from a2a.server.tasks import InMemoryTaskStore
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from google.adk.cli.fast_api import get_fast_api_app
from google.adk.runners import Runner
from google.genai import types

from expense_agent.app_utils import services
from expense_agent.app_utils.a2a import attach_a2a_routes
from expense_agent.app_utils.telemetry import setup_telemetry
from expense_agent.app_utils.typing import Feedback

# Setup local console logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("expense_agent")

load_dotenv()
setup_telemetry()
allow_origins = (
    os.getenv("ALLOW_ORIGINS", "").split(",") if os.getenv("ALLOW_ORIGINS") else None
)

AGENT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@contextlib.asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    from expense_agent.agent import app as adk_app
    from expense_agent.agent import root_agent

    runner = Runner(
        app=adk_app,
        session_service=services.get_session_service(),
        artifact_service=services.get_artifact_service(),
        auto_create_session=True,
    )
    app.state.runner = runner
    app.state.agent_app_name = adk_app.name
    await attach_a2a_routes(
        app,
        agent=root_agent,
        runner=runner,
        task_store=InMemoryTaskStore(),
        rpc_path=f"/a2a/{adk_app.name}",
    )
    yield


app: FastAPI = get_fast_api_app(
    agents_dir=AGENT_DIR,
    web=True,
    artifact_service_uri=services.ARTIFACT_SERVICE_URI,
    allow_origins=allow_origins,
    session_service_uri=services.SESSION_SERVICE_URI,
    otel_to_cloud=False,
    lifespan=lifespan,
)
app.title = "ambient-expense-agent"
app.description = "API for interacting with the Agent ambient-expense-agent"


@app.post("/feedback")
def collect_feedback(feedback: Feedback) -> dict[str, str]:
    """Collect and log feedback."""
    logger.info(f"Feedback received: {feedback.model_dump()}")
    return {"status": "success"}


# ==============================================================================
# Pub/Sub Push Handler (Ambient Trigger Endpoint)
# ==============================================================================
@app.post("/")
@app.post("/apps/expense_agent/trigger/pubsub")
async def handle_pubsub_trigger(request: Request) -> dict[str, Any]:
    """HTTP POST endpoint to receive Pub/Sub messages.

    Normalizes the subscription path to keep session names clean and runs
    the graph workflow.
    """
    try:
        payload = await request.json()
    except Exception as e:
        logger.error(f"Failed to parse incoming request body as JSON: {e}")
        raise HTTPException(status_code=400, detail="Request body must be valid JSON")

    logger.info(f"Received event payload: {payload}")

    # Extract and normalize subscription to a short name
    sub_path = payload.get("subscription", "")
    if sub_path:
        subscription_name = sub_path.split("/")[-1]
    else:
        subscription_name = "default-subscription"

    # Extract message ID to ensure session uniqueness and readability
    msg_id = "unknown-msg"
    if "message" in payload and isinstance(payload["message"], dict):
        msg_id = (
            payload["message"].get("messageId")
            or payload["message"].get("message_id")
            or "unknown-msg"
        )

    # Combined session ID for tracking readability (e.g. "my-subscription-msg123")
    session_id = f"{subscription_name}-{msg_id}"
    user_id = subscription_name

    runner = request.app.state.runner
    new_message = types.Content(
        role="user",
        parts=[types.Part.from_text(text=json.dumps(payload))],
    )

    try:
        events = []
        async for event in runner.run_async(
            user_id=user_id,
            session_id=session_id,
            new_message=new_message,
        ):
            events.append(event)
            # Log any Human-in-the-Loop interrupts
            if hasattr(event, "interrupt_ids") and event.interrupt_ids:
                logger.info(
                    f"Workflow execution paused for session '{session_id}'. "
                    f"Waiting for human inputs: {event.interrupt_ids}"
                )

        is_paused = any(hasattr(e, "interrupt_ids") and e.interrupt_ids for e in events)

        return {
            "status": "success",
            "session_id": session_id,
            "subscription": subscription_name,
            "message_id": msg_id,
            "paused": is_paused,
        }
    except Exception as e:
        logger.error(f"Error executing graph workflow: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


# Main execution
if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", 8080))
    uvicorn.run(app, host="0.0.0.0", port=port)
