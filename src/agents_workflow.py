import json
import operator
from typing import TypedDict, List, Dict, Any, Annotated
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
#from google import genai
from openai import OpenAI
from google.genai import types
from langgraph.graph import StateGraph, START, END

from src.config import Config
from src.db.vector_retrieval import similarity_search
from src.red_flags import check_red_flags
from src.triage_levels import ALLOWED_LEVELS_PROMPT, TriageLevel, coerce_level

#client = genai.Client(api_key=Config.GEMINI_KEY)
client = OpenAI(
    api_key=Config.DEEPSEEK_KEY,
    base_url="https://api.deepseek.com"
)

# How many times the auditor may send a case back to the classifier before the graph gives up.
# Each lap costs two LLM calls (classify + audit), so this caps a rejected case at 2 of each
MAX_AUDIT_REVISIONS = 2

# Minimum cosine similarity a Merck Manual passage must reach to be used as grounding (i.e., retrieved RAG chunk)
SIMILARITY_THRESHOLD = 0.7

# State definition
class TriageState(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages] # currently unused, but could be used for message passing between nodes
    raw_clinical_notes: str                              
    structured_vitals: Dict[str, Any]                    
    retrieved_context: List[Dict[str, Any]]              
    assigned_triage_level: TriageLevel                   # always canonical - coerced in Node 3
    clinical_justification: str
    critic_feedback: str
    review_passed: bool
    audit_revisions: int                                 # times the auditor sent the case back to Node 3
    triggered_red_flags: List[str]                       # deterministic rules that matched (see red_flags.py)
    red_flag_override: bool                              # True only if a matched rule actually raised the level
    audit_unresolved: bool                               # True if the loop hit its cap while still rejected
    reference_match_found: bool                          # False if nothing cleared SIMILARITY_THRESHOLD
    # The level string exactly as the model wrote it, one entry per classifier lap, BEFORE
    # coerce_level. operator.add makes each lap append rather than overwrite, so the history
    # survives the auditor loop. Read by the evaluation pipeline to see (a) when the model returned
    # a non-canonical level that was silently coerced and (b) what the classifier said before the
    # auditor / red-flag guard changed it. Not used by the API response.
    classifier_level_history: Annotated[List[str], operator.add]

# Node 1: Clinical Case Formulation
def clinical_case_formulation_node(state: TriageState) -> Dict[str, Any]:
    print("[Node 1] Extracting structured signs & symptoms...")
    
    prompt = f"""
    You are an expert clinical data extraction assistant. Analyze the incoming patient text and extract the medical signal.
    Isolate symptoms, anatomical locations, active medications, and the onset/duration of symptoms mentioned.

    Patient Note: "{state['raw_clinical_notes']}"

    Return a strict JSON object with exactly these keys:
    {{
        "symptoms": ["list", "of", "symptoms"],
        "anatomy": ["list", "of", "body", "parts"],
        "medications": ["list", "of", "meds"],
        "onset_duration": "how long ago symptoms started, as stated or implied (e.g. '30 minutes ago', '3 days ago'), or 'unknown' if not mentioned"
    }}
    """

    """
    response = client.models.generate_content(
        model="gemini-2.5-flash-lite",
        contents=prompt,
        config=types.GenerateContentConfig(response_mime_type="application/json")
    )
    return {"structured_vitals": json.loads(response.text)}
    """
    response = client.chat.completions.create(
        model="deepseek-v4-flash",
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"}
    )
    return {"structured_vitals": json.loads(response.choices[0].message.content)}

# Node 2: Similarity Matcher (3072-Dimension Search)
def similarity_matcher_node(state: TriageState) -> Dict[str, Any]:
    print("[Node 2] Querying 3072-dim Vector Database...")
    vitals = state['structured_vitals']
    search_query = (
        f"Symptoms: {', '.join(vitals.get('symptoms', []))}. "
        f"Anatomy: {', '.join(vitals.get('anatomy', []))}. "
        f"Onset: {vitals.get('onset_duration', 'unknown')}"
    )

    matches = similarity_search(query_text=search_query, limit=3, threshold=SIMILARITY_THRESHOLD) or []

    if not matches:
        # Not an error: a strict threshold is supposed to return nothing rather than feed the
        # classifier loosely-related passages it would then cite as grounding
        print(f"[Node 2] No passages cleared the {SIMILARITY_THRESHOLD:.2f} similarity threshold - "
              f"classifying without reference grounding.")
        return {"retrieved_context": [], "reference_match_found": False}

    scores = ", ".join(f"{m.get('similarity', 0.0):.3f}" for m in matches)
    print(f"[Node 2] Retrieved {len(matches)} passage(s) above {SIMILARITY_THRESHOLD:.2f}. Similarity: {scores}")
    return {"retrieved_context": matches, "reference_match_found": True}

# Node 3: Risk Classifier
def risk_classifier_node(state: TriageState) -> Dict[str, Any]:
    print("[Node 3] Categorizing Risk Level...")
    
    formatted_references = ""
    for i, profile in enumerate(state['retrieved_context'], 1):
        # Surfacing the score lets the classifier weight a 0.71 match less heavily than a 0.95 one
        formatted_references += (
            f"\nReference Profile #{i} (similarity: {profile.get('similarity', 0.0):.2f})\n"
            f"Clinical Insight: {profile['long_answer']}\n"
        )

    # Told explicitly, rather than left to infer from an empty section, so it reasons from general
    # clinical knowledge and flags the gap instead of inventing a citation
    no_reference_notice = (
        "\nNOTE: No reference passage in the knowledge base was similar enough to this presentation "
        "to be used as grounding. Reason from general clinical knowledge, lean conservative, and "
        "state in your justification that no supporting literature was retrieved."
    )

    # If looping back, check if the auditor left feedback instructions
    feedback_context = f"\nPREVIOUS AUDIT REJECTION FEEDBACK: {state.get('critic_feedback')}\nPlease adjust your logic based on this correction." if state.get('critic_feedback') else ""

    prompt = f"""
    You are a senior triage classifier. Assign exactly one of these triage designations: {ALLOWED_LEVELS_PROMPT}.
    Provide a thorough, professional clinical justification based on the patient parameters and reference profiles.
    Pay particular attention to symptom onset/duration: many conditions (e.g. stroke, MI, sepsis) have time-critical
    treatment windows, so the same symptoms can warrant a different urgency depending on how long ago they started.{no_reference_notice if not formatted_references else ""}{feedback_context}

    [Patient Data]
    Vitals/Symptoms: {state['structured_vitals']}

    [Medical Literature Reference Profiles]
    {formatted_references if formatted_references else "No records found."}

    Return a strict JSON object with exactly these keys:
    {{
        "assigned_triage_level": {ALLOWED_LEVELS_PROMPT},
        "clinical_justification": "Your professional clinical reasoning."
    }}
    """

    """
    response = client.models.generate_content(
        model="gemini-2.5-flash-lite",
        contents=prompt,
        config=types.GenerateContentConfig(response_mime_type="application/json")
    )
    """
    response = client.chat.completions.create(
        model="deepseek-v4-flash",
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"}
    )
    raw_content = response.choices[0].message.content


    # Diagnostic prints
    print("\n=================== RAW LLM OUTPUT INSPECTOR ===================")
    #print(f"Type: {type(response.text)}")
    print(f"Type: {type(raw_content)}")
    print("--- RAW STRING START ---")
    # print(response.text)
    print(raw_content)
    print("--- RAW STRING END ---")
    print("===================================================================\n")
    #res_json = json.loads(response.text)
    res_json = json.loads(raw_content)

    # A level already sitting in state means the auditor bounced this case back here - count it.
    is_revision = bool(state.get("assigned_triage_level"))
    revisions = state.get("audit_revisions", 0) + (1 if is_revision else 0)

    # The prompt asks for one of three exact strings; this is what enforces it. Everything
    # downstream (red-flag ranking, the API response) can now assume a canonical value.
    raw_level = res_json["assigned_triage_level"]
    level = coerce_level(raw_level)
    if level.value != raw_level:
        print(f"[Node 3] Non-canonical level {raw_level!r} from model, coerced to {level.value!r}.")

    return {
        "assigned_triage_level": level,
        "clinical_justification": res_json["clinical_justification"],
        "audit_revisions": revisions,
        # Appended (see the reducer on TriageState), not replaced - one raw entry per lap
        "classifier_level_history": [str(raw_level)],
    }

# Node 4: Auditor (Guardrail via Loop Control)
def auditor_node(state: TriageState) -> Dict[str, Any]:
    print("[Node 4] Reviewing Safety Boundaries...")
    
    prompt = f"""
    You are an automated medical auditor. Catch dangerous triage downgrades.
    Ensure red flags (sudden crushing chest pain, left arm pain, severe breathing deficits) are classified as "{TriageLevel.URGENT.value}".

    Raw Patient Notes: "{state['raw_clinical_notes']}"
    Proposed Assessment Level: {state['assigned_triage_level']}
    Proposed Justification: {state['clinical_justification']}

    Return a strict JSON object with exactly these keys:
    {{
        "review_passed": true or false,
        "critic_feedback": "If review_passed is false, explain exactly why the level must be upgraded. If true, leave blank."
    }}
    """

    """
    response = client.models.generate_content(
        model="gemini-2.5-flash-lite",
        contents=prompt,
        config=types.GenerateContentConfig(response_mime_type="application/json")
    )
    """

    response = client.chat.completions.create(
    model="deepseek-v4-flash",
    messages=[{"role": "user", "content": prompt}],
    response_format={"type": "json_object"}
    )

    res_json = json.loads(response.choices[0].message.content)
    # res_json = json.loads(response.text)
    return {
        "review_passed": res_json["review_passed"],
        "critic_feedback": res_json["critic_feedback"]
    }

# Node 5: Deterministic Red-Flag Guard (no LLM call - see src/red_flags.py)
def red_flag_guard_node(state: TriageState) -> Dict[str, Any]:
    print("[Node 5] Running deterministic red-flag safety floor...")

    vitals = state.get("structured_vitals", {}) or {}
    current_level = state.get("assigned_triage_level", "")
    # clinical_justification is left exactly as the classifier produced it - the three conditions
    # below are surfaced as their own structured fields instead of appended text, so the UI can
    # render them as distinct callouts and the raw justification stays uncontaminated for anything
    # (e.g. the Ragas eval script) that scores it as the model's own reasoning.
    upgraded_level, triggered = check_red_flags(
        raw_notes=state.get("raw_clinical_notes", ""),
        onset_duration=vitals.get("onset_duration"),
        current_level=current_level,
    )

    reference_match_found = state.get("reference_match_found", True)
    if not reference_match_found:
        print("[Red-Flag Guard] Note: classified without reference grounding.")

    # Reaching this node while still rejected means the correction loop hit its cap.
    audit_unresolved = state.get("review_passed") is False
    if audit_unresolved:
        print(f"[Red-Flag Guard] Note: unresolved audit. Last objection: "
              f"{state.get('critic_feedback') or 'not specified'}")

    base_fields = {
        "triggered_red_flags": triggered,
        "audit_unresolved": audit_unresolved,
        "reference_match_found": reference_match_found,
        # Only meaningful when audit_unresolved is True - the auditor's prompt asks it to leave
        # this blank on a pass, so a resolved case should have nothing here to show.
        "critic_feedback": state.get("critic_feedback") or None,
    }

    # Always surface what matched, even when no override was needed - the UI shows these either way.
    if not triggered:
        return {**base_fields, "red_flag_override": False}

    if upgraded_level == current_level:
        print(f"[Red-Flag Guard] Triggered but already at/above floor: {', '.join(triggered)}")
        return {**base_fields, "red_flag_override": False}

    print(f"[Red-Flag Guard] Overriding '{current_level}' -> '{upgraded_level}'. Triggered: {', '.join(triggered)}")
    return {
        **base_fields,
        "assigned_triage_level": upgraded_level,
        "red_flag_override": True,
    }

# STEP 6: Graph Compilation with Router Loop
def auditor_routing_logic(state: TriageState):
    # This function reads the state to determine where to go next
    if state.get("review_passed") is not False:
        print("[Audit Passed] Proceeding to deterministic red-flag guard.")
        return "red_flag_guard"

    # Bail out rather than loop forever: an auditor that keeps rejecting is not converging, and
    # every extra lap costs two more paid LLM calls. The deterministic guard still runs, so the
    # unresolved case exits through the safety floor rather than escaping unchecked
    revisions = state.get("audit_revisions", 0)
    if revisions >= MAX_AUDIT_REVISIONS:
        print(f"[Audit Unresolved] Still rejected after {revisions} revision(s) - "
              f"stopping the correction loop and deferring to the red-flag guard.")
        return "red_flag_guard"

    print(f"[Audit Triggered] Level rejected! Forcing self-correction loop back to Node 3 "
          f"(revision {revisions + 1} of {MAX_AUDIT_REVISIONS}).")
    return "classify_risk"

workflow = StateGraph(TriageState)

# Connect Nodes
workflow.add_node("formulate_case", clinical_case_formulation_node)
workflow.add_node("match_profiles", similarity_matcher_node)
workflow.add_node("classify_risk", risk_classifier_node)
workflow.add_node("audit_safety", auditor_node)
workflow.add_node("red_flag_guard", red_flag_guard_node)

# Map the routing paths
workflow.add_edge(START, "formulate_case")
workflow.add_edge("formulate_case", "match_profiles")
workflow.add_edge("match_profiles", "classify_risk")
workflow.add_edge("classify_risk", "audit_safety")

# Attach the Conditional Edge Loop to Node 4
workflow.add_conditional_edges(
    "audit_safety",
    auditor_routing_logic, # the decision function that determines the next node based on the state
                           # The returned string from this function represents the next node to transition to in the graph
    {
        "classify_risk": "classify_risk",
        "red_flag_guard": "red_flag_guard"
    }
)
workflow.add_edge("red_flag_guard", END)

triage_app = workflow.compile()