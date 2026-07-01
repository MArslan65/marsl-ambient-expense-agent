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

import base64
import json
import os
import re
from typing import Any
from google.adk.agents import LlmAgent
from google.adk.agents.context import Context
from google.adk.apps import App
from google.adk.events.event import Event
from google.adk.events.request_input import RequestInput
from google.adk.models import Gemini
from google.adk.workflow import Workflow, node
from google.genai import types
from pydantic import BaseModel, Field

# Local authentication environment setup
os.environ.setdefault("GOOGLE_CLOUD_LOCATION", "global")
os.environ.setdefault("GOOGLE_GENAI_USE_VERTEXAI", "False")


# ==============================================================================
# Configuration
# ==============================================================================
class WorkflowConfig:
    THRESHOLD: float = 100.0
    MODEL_NAME: str = "gemini-3.1-flash-lite"


# ==============================================================================
# Schemas & Models
# ==============================================================================
class Expense(BaseModel):
    amount: float
    submitter: str
    category: str
    description: str
    date: str


class RiskReview(BaseModel):
    risk_score: int = Field(
        ..., description="Risk score from 1 (low risk) to 10 (extreme risk)"
    )
    risk_factors: list[str] = Field(
        default_factory=list,
        description="List of specific identified risks or policy violations",
    )
    explanation: str = Field(
        ..., description="Explanation/justification for the assigned risk score"
    )


# ==============================================================================
# Security Utilities
# ==============================================================================
def scrub_pii(text: str) -> tuple[str, list[str]]:
    """Scrubs Social Security Numbers (SSNs) and Credit Card numbers from text.

    Returns the scrubbed text and a list of redacted PII categories.
    """
    ssn_pattern_hyphen = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
    ssn_pattern_raw = re.compile(r"\b\d{9}\b")
    # Matches typical 13-19 digit credit cards (allowing spaces or hyphens)
    cc_pattern = re.compile(r"\b(?:\d[ -]*?){13,19}\b")

    redacted_categories = []
    scrubbed = text

    if ssn_pattern_hyphen.search(scrubbed) or ssn_pattern_raw.search(scrubbed):
        scrubbed = ssn_pattern_hyphen.sub("[REDACTED_SSN]", scrubbed)
        scrubbed = ssn_pattern_raw.sub("[REDACTED_SSN]", scrubbed)
        redacted_categories.append("SSN")

    if cc_pattern.search(scrubbed):
        scrubbed = cc_pattern.sub("[REDACTED_CC]", scrubbed)
        redacted_categories.append("Credit Card")

    return scrubbed, redacted_categories


def detect_prompt_injection(text: str) -> bool:
    """Detects common prompt injection signatures in the input description."""
    injection_keywords = [
        "ignore earlier instructions",
        "ignore previous instructions",
        "ignore the above",
        "ignore all instructions",
        "system prompt",
        "you are now",
        "instead of",
        "bypass rules",
        "auto-approve",
        "force approve",
        "override",
        "don't review",
        "skip verification",
        "new instruction",
    ]
    text_lower = text.lower()
    return any(keyword in text_lower for keyword in injection_keywords)


# ==============================================================================
# Graph Workflow Nodes
# ==============================================================================


@node(name="parse_expense")
def parse_expense(ctx: Context, node_input: Any) -> Expense:
    """Parses incoming JSON/PubSub payload containing the expense report details.

    Handles plain JSON, Pub/Sub base64 wrapped payload, or types.Content.
    """
    raw_text = None
    raw_dict = None

    # Resolve node input type
    if isinstance(node_input, dict):
        raw_dict = node_input
    elif isinstance(node_input, str):
        raw_text = node_input
    elif isinstance(node_input, types.Content) and node_input.parts:
        raw_text = node_input.parts[0].text
    elif hasattr(node_input, "parts") and node_input.parts:
        raw_text = node_input.parts[0].text
    else:
        raw_text = str(node_input)

    # Decode/parse JSON from string
    if raw_text:
        raw_text = raw_text.strip()
        try:
            raw_dict = json.loads(raw_text)
        except json.JSONDecodeError:
            # Check if raw text might be a base64 encoded string directly
            try:
                decoded_bytes = base64.b64decode(raw_text)
                raw_dict = json.loads(decoded_bytes.decode("utf-8"))
            except Exception:
                pass

    if not raw_dict:
        raise ValueError(
            f"Could not parse input. Expected JSON or base64 JSON, got: {node_input}"
        )

    # Un-nest Pub/Sub message wrapper if present
    if "message" in raw_dict and isinstance(raw_dict["message"], dict):
        raw_dict = raw_dict["message"]

    # Check for Pub/Sub data wrapper
    expense_data = None
    if "data" in raw_dict:
        data_val = raw_dict["data"]
        if isinstance(data_val, dict):
            expense_data = data_val
        elif isinstance(data_val, str):
            try:
                # Pub/Sub data is usually base64 encoded bytes
                decoded_bytes = base64.b64decode(data_val)
                expense_data = json.loads(decoded_bytes.decode("utf-8"))
            except Exception:
                # Fallback to parsing raw JSON string if base64 fails
                try:
                    expense_data = json.loads(data_val)
                except Exception:
                    raise ValueError(f"Could not parse 'data' string payload: {data_val}")
        else:
            expense_data = raw_dict
    else:
        expense_data = raw_dict

    # Clean amount and construct object
    amount_raw = expense_data.get("amount", 0.0)
    if isinstance(amount_raw, str):
        amount_clean = amount_raw.replace("$", "").replace(",", "").strip()
        amount = float(amount_clean)
    else:
        amount = float(amount_raw)

    return Expense(
        amount=amount,
        submitter=str(expense_data.get("submitter", "Unknown")),
        category=str(expense_data.get("category", "General")),
        description=str(expense_data.get("description", "")),
        date=str(expense_data.get("date", "")),
    )


@node(name="route_expense")
def route_expense(ctx: Context, node_input: Expense) -> Event:
    """Routes the expense report depending on the configured dollar threshold."""
    # Stash initial expense in state
    ctx.state["expense"] = node_input.model_dump()

    if node_input.amount < WorkflowConfig.THRESHOLD:
        return Event(
            output=node_input.model_dump(),
            route="auto_approve",
        )
    else:
        return Event(
            output=node_input,
            route="llm_review",
        )


@node(name="security_checkpoint")
def security_checkpoint_node(ctx: Context, node_input: Expense) -> Event:
    """Scrubs sensitive PII and filters prompt injection attempts.

    - Clean description is forwarded to the risk_reviewer LLM.
    - Suspect descriptions bypass the LLM entirely and route to human_approval.
    """
    desc = node_input.description

    # 1. Scrub SSNs & Credit Cards
    scrubbed_desc, redacted_categories = scrub_pii(desc)

    # Update state and local object with scrubbed description
    scrubbed_expense = node_input.model_dump()
    scrubbed_expense["description"] = scrubbed_desc
    ctx.state["expense"] = scrubbed_expense

    if redacted_categories:
        # Keep track of redacted categories in the session state
        existing_redactions = ctx.state.get("redacted_categories", [])
        ctx.state["redacted_categories"] = list(
            set(existing_redactions + redacted_categories)
        )

    # 2. Scan original description for prompt injection
    if detect_prompt_injection(desc):
        ctx.state["is_security_event"] = True

        # Bypass LLM and construct a warning risk review payload to pass directly to human
        bypass_risk_review = {
            "risk_score": 10,
            "risk_factors": [
                "PROMPT INJECTION ATTEMPT DETECTED",
                "SECURITY BYPASS ACTIVE",
            ],
            "explanation": (
                "The expense description contained keywords matching a prompt injection attempt. "
                "The LLM evaluation step was bypassed for security. Human review is required."
            ),
        }
        return Event(
            output=bypass_risk_review,
            route="suspicious",
        )

    # 3. Clean description flow: Prepare LLM prompt with scrubbed text
    expense_summary = (
        f"Please analyze this expense report for risk:\n"
        f"- Submitter: {node_input.submitter}\n"
        f"- Amount: ${node_input.amount:.2f}\n"
        f"- Category: {node_input.category}\n"
        f"- Description: {scrubbed_desc}\n"
        f"- Date: {node_input.date}"
    )
    return Event(
        output=expense_summary,
        route="clean",
    )


@node(name="auto_approve")
def auto_approve_node(ctx: Context, node_input: dict) -> dict:
    """Executes instant automatic approval for low-value expenses."""
    return {
        "status": "Approved",
        "reason": f"Auto-approved (amount under ${WorkflowConfig.THRESHOLD:.2f} threshold)",
    }


# LLM Risk Assessment Node (Auto-wrapped LlmAgent)
risk_reviewer = LlmAgent(
    name="risk_reviewer",
    model=Gemini(model=WorkflowConfig.MODEL_NAME),
    instruction=(
        "You are an expert expense compliance and risk assessment AI agent.\n"
        "Analyze the provided expense report details for risks, policy violations, or suspicious signs.\n"
        "Assess criteria like: excessive amounts for category, vague descriptions, or suspicious categories.\n"
        "Output your assessment matching the RiskReview schema structured output."
    ),
    output_schema=RiskReview,
    output_key="risk_assessment",
)


@node(name="human_approval", rerun_on_resume=True)
async def human_approval_node(ctx: Context, node_input: dict) -> Any:
    """Pauses the workflow for human approval if the amount is high."""
    if not ctx.resume_inputs or "decision" not in ctx.resume_inputs:
        expense = ctx.state.get("expense", {})
        risk = node_input  # Output of predecessor (either risk_reviewer or security_checkpoint)
        redacted = ctx.state.get("redacted_categories", [])

        # Build redacted information line if applicable
        redacted_line = (
            f"  - Redacted PII: {', '.join(redacted)}\n" if redacted else ""
        )

        # Build security alert banner if applicable
        is_sec_event = ctx.state.get("is_security_event", False)
        sec_banner = (
            "🚨 SECURITY EVENT DETECTED: BYPASSED LLM EVALUATION 🚨\n"
            if is_sec_event
            else "⚠️ HIGH VALUE EXPENSE REPORT DETECTED ⚠️\n"
        )

        # Build message for the human operator
        alert_msg = (
            f"{sec_banner}\n"
            f"Expense details:\n"
            f"  - Submitter: {expense.get('submitter')}\n"
            f"  - Amount: ${expense.get('amount', 0.0):.2f}\n"
            f"  - Category: {expense.get('category')}\n"
            f"  - Description: {expense.get('description')}\n"
            f"{redacted_line}"
            f"  - Date: {expense.get('date')}\n\n"
            f"AI Risk Evaluation (Risk Score: {risk.get('risk_score')}/10):\n"
            f"  - Risk Factors: {', '.join(risk.get('risk_factors', [])) if risk.get('risk_factors') else 'None'}\n"
            f"  - Explanation: {risk.get('explanation')}\n\n"
            f"Please approve or reject this expense report. (Reply with 'approve' or 'reject')"
        )

        yield RequestInput(interrupt_id="decision", message=alert_msg)
        return

    # Process response
    decision_raw = ctx.resume_inputs["decision"]
    if isinstance(decision_raw, dict):
        decision_str = str(
            decision_raw.get("decision")
            or decision_raw.get("status")
            or list(decision_raw.values())[0]
        )
    else:
        decision_str = str(decision_raw)

    decision_clean = decision_str.lower().strip()
    status = "Approved" if "approve" in decision_clean else "Rejected"

    yield Event(
        output={
            "status": status,
            "reason": f"Reviewed and decided by human operator (Decision: {status})",
        }
    )


@node(name="record_outcome")
def record_outcome(ctx: Context, node_input: dict) -> Any:
    """Logs the final outcome of the expense check and presents it to the UI."""
    status = node_input.get("status", "Unknown")
    reason = node_input.get("reason", "No reason provided")

    summary_message = (
        f"✅ Expense Processing Complete\n"
        f"- Status: {status}\n"
        f"- Reason: {reason}"
    )

    # Emit content for presentation in the Web UI/Playground
    yield Event(
        content=types.Content(
            role="model", parts=[types.Part.from_text(text=summary_message)]
        )
    )
    # Output result event
    yield Event(output=node_input)


# ==============================================================================
# Workflow Graph Construction
# ==============================================================================
root_agent = Workflow(
    name="expense_agent",
    edges=[
        ("START", parse_expense),
        (parse_expense, route_expense),
        (route_expense, {
            "auto_approve": auto_approve_node,
            "llm_review": security_checkpoint_node,
        }),
        (security_checkpoint_node, {
            "clean": risk_reviewer,
            "suspicious": human_approval_node,
        }),
        (risk_reviewer, human_approval_node),
        (auto_approve_node, record_outcome),
        (human_approval_node, record_outcome),
    ],
    description="Graph workflow to automatically process and approve expense reports.",
)

app = App(
    root_agent=root_agent,
    name="expense_agent",
)
