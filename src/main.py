import os
from typing import List, Optional
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator
from src.agents_workflow import triage_app, SIMILARITY_THRESHOLD
from src.triage_levels import TriageLevel, coerce_level

app = FastAPI(
    title="Clinical Triage Multi-Agent Copilot API",
    version="1.0.0"
)

# CORS
from fastapi.middleware.cors import CORSMiddleware

app.add_middleware(
    CORSMiddleware,
    # A browser treats "localhost" and "127.0.0.1" as different origins even though they are the
    # same machine, so both Vite dev-server spellings must be listed or fetches from whichever one
    # is missing get blocked with an opaque "Failed to fetch".
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    # GET is needed for /health, POST for /api/v1/triage. OPTIONS is added automatically by the
    # middleware for preflight requests.
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

# Roughly 1000 tokens - a generous clinical note, but a finite ceiling on what one request can
# cost. Without it a single caller can send megabytes of text straight into 4 paid LLM calls.
MAX_NOTE_CHARS = 4000
MIN_NOTE_CHARS = 10

# Define what the incoming request data must look like.
#
# These constraints are enforced by FastAPI *before* the graph runs, so junk input is rejected
# with a 422 (and a message naming the offending field) without ever reaching DeepSeek, Gemini
# or Supabase. Validating at the boundary is what keeps bad input from becoming a paid mistake.
class TriageRequest(BaseModel):
    raw_clinical_notes: str = Field(
        ...,  # Ellipsis marks the field as required - no default, absent means 422
        min_length=MIN_NOTE_CHARS,
        max_length=MAX_NOTE_CHARS,
        description="Free-text clinical note describing the patient presentation.",
        examples=["72yo female, sudden crushing chest pain radiating down left arm, started 30 minutes ago"],
    )

    @field_validator("raw_clinical_notes")
    @classmethod
    def reject_blank_notes(cls, value: str) -> str:
        """min_length alone would accept 10 spaces - check there is actual content, then trim it.

        Returning the stripped value means every downstream node and the red-flag regexes see the
        cleaned string, not the caller's incidental whitespace.
        """
        cleaned = value.strip()
        if len(cleaned) < MIN_NOTE_CHARS:
            raise ValueError(
                f"Clinical notes must contain at least {MIN_NOTE_CHARS} non-whitespace characters."
            )
        return cleaned

def parse_condition_card(long_answer: str) -> dict:
    """Splits the "Label: value" lines scripts/fetch_merck_manual_data.py's format_card_payload()
    writes into long_answer back into a structured dict.

    Supabase's `category` column is NOT a medical category - it is a hardcoded constant,
    "merck_condition_card", the same for every row (see that script's embed_and_seed_cards()).
    The real per-condition detail (name, acuity, red flags, etc.) is baked into long_answer as
    one formatted multi-line string, so that is what gets parsed here instead.
    """
    fields = {}
    for line in (long_answer or "").splitlines():
        if ": " in line:
            label, _, value = line.partition(": ")
            fields[label.strip().lower()] = value.strip()

    red_flags_raw = fields.get("red flags", "")
    red_flags = [] if red_flags_raw.lower() == "none noted" else [
        f.strip() for f in red_flags_raw.split(",") if f.strip()
    ]

    return {
        "condition": fields.get("condition", "Unknown"),
        "acuity": fields.get("acuity", "Unknown"),
        "typical_onset": fields.get("typical onset", "Unknown"),
        "red_flags": red_flags,
        "key_treatment": fields.get("key treatment", "Not specified"),
    }


# A single Merck Manual condition card that was retrieved and fed to the classifier
class RetrievedPassage(BaseModel):
    condition: str
    acuity: str
    typical_onset: str
    red_flags: List[str] = Field(default_factory=list)
    key_treatment: str
    similarity: Optional[float] = None

# Define what the API will send back to the user
class TriageResponse(BaseModel):
    # Typed as the enum, so Pydantic *enforces* one of the three canonical levels on the way out
    # and the OpenAPI schema at /docs lists them - the exact contract a UI codes its colours against.
    assigned_triage_level: TriageLevel
    clinical_justification: str
    # Deterministic red-flag rules (src/red_flags.py) that matched the raw note
    triggered_red_flags: List[str] = Field(default_factory=list)
    # True only when a matched rule actually raised the level above the model's answer
    red_flag_override: bool = False
    # How many times the auditor rejected a classification and forced a re-run
    audit_revisions: int = 0
    # True if the correction loop hit its cap while the auditor was still rejecting the level
    audit_unresolved: bool = False
    # The auditor's specific objection when audit_unresolved is True. None when the audit passed
    # (the auditor's own prompt asks it to leave this blank on a pass).
    critic_feedback: Optional[str] = None
    # The reference passages the justification was grounded in, for citation display
    retrieved_passages: List[RetrievedPassage] = Field(default_factory=list)
    # False when nothing in the knowledge base was similar enough to use as grounding, so the
    # assessment came from the model's general clinical knowledge alone. Show this prominently.
    reference_match_found: bool = True
    # The similarity floor a passage had to clear to be retrieved, for context on the scores above
    similarity_threshold: float = SIMILARITY_THRESHOLD

@app.get("/health")
def health_check():
    """Simple load-balancer health verification endpoint."""
    return {"status": "healthy"}

@app.post("/api/v1/triage", response_model=TriageResponse)
async def process_triage(request: TriageRequest):
    """Processes raw clinical data through the LangGraph multi-agent network."""
    try:
        initial_state = {
            "raw_clinical_notes": request.raw_clinical_notes,
            "messages": []
        }
        
        # Invoke the compiled LangGraph workflow asynchronously
        output_state = await triage_app.ainvoke(initial_state)
        
        # Shape the raw pgvector RPC rows into the citation model the UI consumes
        passages = [
            RetrievedPassage(
                **parse_condition_card(match.get("long_answer", "")),
                similarity=match.get("similarity"),
            )
            for match in output_state.get("retrieved_context", []) or []
        ]

        return TriageResponse(
            # A graph that produced no level at all resolves to URGENT, not Non-Urgent: a broken
            # pipeline must not report the reassuring answer. (coerce_level handles the None case.)
            assigned_triage_level=coerce_level(output_state.get("assigned_triage_level")),
            clinical_justification=output_state.get("clinical_justification", "No justification generated."),
            triggered_red_flags=output_state.get("triggered_red_flags", []) or [],
            red_flag_override=bool(output_state.get("red_flag_override", False)),
            audit_revisions=output_state.get("audit_revisions", 0) or 0,
            audit_unresolved=bool(output_state.get("audit_unresolved", False)),
            critic_feedback=output_state.get("critic_feedback") or None,
            reference_match_found=bool(output_state.get("reference_match_found", True)),
            retrieved_passages=passages,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Graph Execution Error: {str(e)}")