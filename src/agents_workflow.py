import json
from typing import TypedDict, List, Dict, Any, Annotated
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from google import genai
from google.genai import types
from langgraph.graph import StateGraph, START, END

from src.config import Config
from src.db.vector_retrieval import similarity_search

client = genai.Client(api_key=Config.GEMINI_KEY)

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
    print("🧠 [Node 1] Extracting structured signs & symptoms...")
    
    prompt = f"""
    You are an expert clinical data extraction assistant. Analyze the incoming patient text and extract the medical signal.
    Isolate symptoms, anatomical locations, and active medications mentioned.
    
    Patient Note: "{state['raw_clinical_notes']}"
    
    Return a strict JSON object with exactly these keys:
    {{
        "symptoms": ["list", "of", "symptoms"],
        "anatomy": ["list", "of", "body", "parts"],
        "medications": ["list", "of", "meds"]
    }}
    """
    response = client.models.generate_content(
        model="gemini-2.5-flash-lite",
        contents=prompt,
        config=types.GenerateContentConfig(response_mime_type="application/json")
    )
    return {"structured_vitals": json.loads(response.text)}

# Node 2: Similarity Matcher (3072-Dimension Search)
def similarity_matcher_node(state: TriageState) -> Dict[str, Any]:
    print("🔍 [Node 2] Querying 3072-dim Vector Database...")
    vitals = state['structured_vitals']
    search_query = f"Symptoms: {', '.join(vitals.get('symptoms', []))}. Anatomy: {', '.join(vitals.get('anatomy', []))}"
    
    matches = similarity_search(query_text=search_query, limit=3, threshold=0.30) # ******************** INCREASE THRESHOLD? ***************************
    return {"retrieved_context": matches}

# Node 3: Risk Classifier
def risk_classifier_node(state: TriageState) -> Dict[str, Any]:
    print("⚠️  [Node 3] Categorizing Risk Level...")
    
    formatted_references = ""
    for i, profile in enumerate(state['retrieved_context'], 1):
        formatted_references += f"\nReference Profile #{i}\nQuestion: {profile['question']}\nClinical Insight: {profile['long_answer']}\n"
        
    # If looping back, check if the auditor left feedback instructions
    feedback_context = f"\n⚠️ PREVIOUS AUDIT REJECTION FEEDBACK: {state.get('critic_feedback')}\nPlease adjust your logic based on this correction." if state.get('critic_feedback') else ""

    prompt = f"""
    You are a senior triage classifier. Assign a target triage designation: Medium Urgency, Urgent, or Non-Urgent.
    Provide a thorough, professional clinical justification based on the patient parameters and reference profiles.{feedback_context}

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
    response = client.models.generate_content(
        model="gemini-2.5-flash-lite",
        contents=prompt,
        config=types.GenerateContentConfig(response_mime_type="application/json")
    )
    res_json = json.loads(response.text)
    return {
        "assigned_triage_level": res_json["assigned_triage_level"],
        "clinical_justification": res_json["clinical_justification"]
    }

# Node 4: Auditor (Guardrail via Loop Control)
def auditor_node(state: TriageState) -> Dict[str, Any]:
    print("🛡️  [Node 4] Reviewing Safety Boundaries...")
    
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
    response = client.models.generate_content(
        model="gemini-2.5-flash-lite",
        contents=prompt,
        config=types.GenerateContentConfig(response_mime_type="application/json")
    )
    res_json = json.loads(response.text)
    return {
        "review_passed": res_json["review_passed"],
        "critic_feedback": res_json["critic_feedback"]
    }

# STEP 6: Graph Compilation with Router Loop
def auditor_routing_logic(state: TriageState):
    # This function reads the state to determine where to go next
    if state["review_passed"] is False:
        print("🚨 [Audit Triggered] Level rejected! Forcing self-correction loop back to Node 3.")
        return "classify_risk"
    else:
        print("✅ [Audit Passed] Safe validation achieved.")
        return END

workflow = StateGraph(TriageState)

# Connect Nodes
workflow.add_node("formulate_case", clinical_case_formulation_node)
workflow.add_node("match_profiles", similarity_matcher_node)
workflow.add_node("classify_risk", risk_classifier_node)
workflow.add_node("audit_safety", auditor_node)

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
        "__end__": END
    }
)

triage_app = workflow.compile()