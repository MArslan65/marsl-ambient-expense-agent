# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import asyncio
import os
import json
import logging
from dotenv import load_dotenv

load_dotenv()

# Setup standard logging to console
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("generate_traces")

from expense_agent.agent import app as adk_app
from google.adk.runners import Runner
from google.adk.sessions.in_memory_session_service import InMemorySessionService
from google.adk.artifacts.in_memory_artifact_service import InMemoryArtifactService
from google.adk.evaluation.eval_case import (
    EvalCase,
    Invocation,
    InvocationEvent,
    InvocationEvents,
)
from google.genai import types


async def run_eval_case(runner: Runner, case_id: str, prompt_text: str) -> EvalCase:
    logger.info(f"Running evaluation case: {case_id}")
    session_id = f"eval-{case_id}"
    user_id = "eval_user"

    # Define user content
    user_content = types.Content(
        role="user",
        parts=[types.Part.from_text(text=prompt_text)],
    )

    events_list = []
    msg_to_send = user_content
    is_done = False

    while not is_done:
        is_done = True

        async for event in runner.run_async(
            user_id=user_id,
            session_id=session_id,
            new_message=msg_to_send,
        ):
            events_list.append(event)

            # Check if execution was interrupted (HITL)
            if hasattr(event, "interrupt_ids") and event.interrupt_ids:
                # Automate decision: reject prompt injections, approve clean requests
                decision = "reject" if "prompt_injection" in case_id else "approve"
                logger.info(f"  [HITL Intercepted] Case '{case_id}' paused for human decision. Automating decision: '{decision}'")
                
                # Build function response message to resume the paused workflow
                msg_to_send = types.Content(
                    role="user",
                    parts=[
                        types.Part(
                            function_response=types.FunctionResponse(
                                name="decision",
                                id="decision",
                                response={"decision": decision}
                            )
                        )
                    ]
                )
                is_done = False
                break

    # Build evaluation trace (InvocationEvents) from the execution events list
    invocation_events = []
    
    # Add initial user query event to trace
    invocation_events.append(
        InvocationEvent(
            author="user",
            content=user_content
        )
    )

    for ev in events_list:
        # Determine author
        author = ev.author
        if not author and ev.node_info:
            author = ev.node_info.node_name
        if not author:
            author = "agent"

        # Materialize content (ensuring node outputs are captured for the judge to inspect)
        content = ev.content
        if not content and ev.output is not None:
            content = types.Content(
                role="model",
                parts=[types.Part.from_text(text=f"Node '{author}' output: {json.dumps(ev.output)}")],
            )

        invocation_events.append(
            InvocationEvent(
                author=author,
                content=content
            )
        )

    # Determine final response
    final_response = None
    for ev in reversed(events_list):
        if ev.content and ev.content.parts:
            final_response = ev.content
            break
            
    if not final_response:
        # Fallback to last event output if no text response
        for ev in reversed(events_list):
            if ev.output is not None:
                final_response = types.Content(
                    role="model",
                    parts=[types.Part.from_text(text=json.dumps(ev.output))]
                )
                break

    # Build canonical EvalCase object
    return EvalCase(
        eval_id=case_id,
        conversation=[
            Invocation(
                invocation_id=f"inv-{case_id}",
                user_content=user_content,
                final_response=final_response,
                intermediate_data=InvocationEvents(invocation_events=invocation_events),
            )
        ],
    )


async def main():
    dataset_path = "tests/eval/datasets/basic-dataset.json"
    output_dir = "artifacts/traces"
    output_path = os.path.join(output_dir, "generated_traces.json")

    logger.info(f"Loading dataset from {dataset_path}")
    with open(dataset_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    # Setup Runner with in-memory persistence
    session_service = InMemorySessionService()
    artifact_service = InMemoryArtifactService()
    runner = Runner(
        app=adk_app,
        session_service=session_service,
        artifact_service=artifact_service,
        auto_create_session=True,
    )

    eval_cases = []
    for case in dataset["eval_cases"]:
        case_id = case["eval_case_id"]
        prompt_text = case["prompt"]["parts"][0]["text"]
        eval_case = await run_eval_case(runner, case_id, prompt_text)
        eval_cases.append(eval_case)

    # Serialize evaluation dataset / traces format
    output_data = {
        "eval_cases": [json.loads(ec.model_dump_json()) for ec in eval_cases]
    }

    os.makedirs(output_dir, exist_ok=True)
    logger.info(f"Saving {len(eval_cases)} generated traces to {output_path}")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2)
    logger.info("Trace generation complete!")


if __name__ == "__main__":
    asyncio.run(main())
