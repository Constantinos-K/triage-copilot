import json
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

#client = genai.Client(api_key=Config.GEMINI_KEY)
client = OpenAI(
    api_key=Config.DEEPSEEK_KEY,       
    base_url="https://api.deepseek.com" 
)

# State definition
class TriageState(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages] # currently unused, but could be used for message passing between nodes
    raw_clinical_notes: str                              
    structured_vitals: Dict[str, Any]                    
    retrieved_context: List[Dict[str, Any]]              
    assigned_triage_level: str                           
    clinical_justification: str                          
    critic_feedback: str                                 
    review_passed: bool                                  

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

    matches = similarity_search(query_text=search_query, limit=3, threshold=0.30) # ******************** INCREASE THRESHOLD? ***************************
    return {"retrieved_context": matches}

# Node 3: Risk Classifier
def risk_classifier_node(state: TriageState) -> Dict[str, Any]:
    print("[Node 3] Categorizing Risk Level...")
    
    formatted_references = ""
    for i, profile in enumerate(state['retrieved_context'], 1):
        formatted_references += f"\nReference Profile #{i}\nClinical Insight: {profile['long_answer']}\n"
        
    # If looping back, check if the auditor left feedback instructions
    feedback_context = f"\nPREVIOUS AUDIT REJECTION FEEDBACK: {state.get('critic_feedback')}\nPlease adjust your logic based on this correction." if state.get('critic_feedback') else ""

    prompt = f"""
    You are a senior triage classifier. Assign a target triage designation: Medium Urgency, Urgent, or Non-Urgent.
    Provide a thorough, professional clinical justification based on the patient parameters and reference profiles.
    Pay particular attention to symptom onset/duration: many conditions (e.g. stroke, MI, sepsis) have time-critical
    treatment windows, so the same symptoms can warrant a different urgency depending on how long ago they started.{feedback_context}

    [Patient Data]
    Vitals/Symptoms: {state['structured_vitals']}

    [Medical Literature Reference Profiles]
    {formatted_references if formatted_references else "No records found."}

    Return a strict JSON object with exactly these keys:
    {{
        "assigned_triage_level": "Medium Urgency (Medium Risk)" or "Urgent (High Risk)" or "Non-Urgent (Low Risk)",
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
    return {
        "assigned_triage_level": res_json["assigned_triage_level"],
        "clinical_justification": res_json["clinical_justification"]
    }

# Node 4: Auditor (Guardrail via Loop Control)
def auditor_node(state: TriageState) -> Dict[str, Any]:
    print("[Node 4] Reviewing Safety Boundaries...")
    
    prompt = f"""
    You are an automated medical auditor. Catch dangerous triage downgrades.
    Ensure red flags (sudden crushing chest pain, left arm pain, severe breathing deficits) are classified as Semi-Urgent.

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
    upgraded_level, triggered = check_red_flags(
        raw_notes=state.get("raw_clinical_notes", ""),
        onset_duration=vitals.get("onset_duration"),
        current_level=current_level,
    )

    if not triggered:
        return {}

    if upgraded_level == current_level:
        print(f"[Red-Flag Guard] Triggered but already at/above floor: {', '.join(triggered)}")
        return {}

    print(f"[Red-Flag Guard] Overriding '{current_level}' -> '{upgraded_level}'. Triggered: {', '.join(triggered)}")
    override_note = (
        f"\n\n[Deterministic Safety Override] Pattern-matched red flag(s): {', '.join(triggered)}. "
        f"Triage level enforced at minimum '{upgraded_level}' independent of model output."
    )
    return {
        "assigned_triage_level": upgraded_level,
        "clinical_justification": state.get("clinical_justification", "") + override_note,
    }

# STEP 6: Graph Compilation with Router Loop
def auditor_routing_logic(state: TriageState):
    # This function reads the state to determine where to go next
    if state["review_passed"] is False:
        print("[Audit Triggered] Level rejected! Forcing self-correction loop back to Node 3.")
        return "classify_risk"
    else:
        print("[Audit Passed] Proceeding to deterministic red-flag guard.")
        return "red_flag_guard"

workflow = StateGraph(TriageState)

# Connect Nodes
workflow.add_node("formulate_case", clinical_case_formulation_node)
workflow.add_node("match_profiles", similarity_matcher_node)
workflow.add_node("classify_risk", risk_classifier_node)
workflow.add_node("audit_safety", auditor_node)
workflow.add_node("red_flag_guard", red_flag_guard_node)

# Map Framework Routing Paths
workflow.add_edge(START, "formulate_case")
workflow.add_edge("formulate_case", "match_profiles")
workflow.add_edge("match_profiles", "classify_risk")
workflow.add_edge("classify_risk", "audit_safety")

# Attach the Conditional Edge Loop to Node 4
workflow.add_conditional_edges(
    "audit_safety",
    auditor_routing_logic,
    {
        "classify_risk": "classify_risk",
        "red_flag_guard": "red_flag_guard"
    }
)
workflow.add_edge("red_flag_guard", END)

triage_app = workflow.compile()