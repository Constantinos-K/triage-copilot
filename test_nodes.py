import asyncio
from src.graph.agents_workflow import (
    clinical_case_formulation_node, 
    similarity_matcher_node, 
    risk_classifier_node, 
    auditor_node,
    auditor_routing_logic
)

# Setup a baseline mock state
mock_state = {
    "raw_clinical_notes": "72yo female complaining of sudden crushing substernal chest pain radiating down left arm.",
    "messages": [],
    "structured_vitals": {},
    "retrieved_context": [],
    "assigned_triage_level": "",
    "clinical_justification": "",
    "critic_feedback": "",
    "review_passed": True
}

print("🧪 STARTING NODE UNIT TESTS...\n")

# --- Test Node 1 ---
print("▶️  Testing Node 1 (Formulation)...")
node1_output = clinical_case_formulation_node(mock_state)
print("Result Node 1:", node1_output)
# Update our tracking state with Node 1's results
mock_state["structured_vitals"] = node1_output["structured_vitals"]

# --- Test Node 2 ---
print("\n▶️  Testing Node 2 (Vector Search)...")
# Note: This will execute your real similarity search against Supabase
node2_output = similarity_matcher_node(mock_state)
print("Result Node 2 (Items found):", len(node2_output["retrieved_context"]))
mock_state["retrieved_context"] = node2_output["retrieved_context"]

# --- Test Node 3 ---
print("\n▶️  Testing Node 3 (Classifier)...")
node3_output = risk_classifier_node(mock_state)
print("Result Node 3 Triage Level:", node3_output["assigned_triage_level"])
mock_state["assigned_triage_level"] = node3_output["assigned_triage_level"]
mock_state["clinical_justification"] = node3_output["clinical_justification"]

# --- Test Node 4 ---
print("\n▶️  Testing Node 4 (Auditor Guardrail)...")
node4_output = auditor_node(mock_state)
print("Result Node 4 Pass Check:", node4_output["review_passed"])
mock_state["review_passed"] = node4_output["review_passed"]
mock_state["critic_feedback"] = node4_output["critic_feedback"]

# --- Test the Router Condition ---
print("\n▶️  Testing Routing Logic Router...")
next_step = auditor_routing_logic(mock_state)
print(f"Result Router decision: Go to -> '{next_step}'")