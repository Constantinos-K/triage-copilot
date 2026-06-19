import json
from src.graph.workflow import triage_app

# Load the validation dataset we just extracted
with open("data/golden_validation_set.json", "r") as f:
    validation_data = json.load(f)

# Grab the very first validation item to test
test_case = validation_data[0] 

mock_patient_input = {
    "raw_clinical_notes": test_case["raw_clinical_notes"],
    "messages": []
}

print(f"🧪 Testing evaluation record against Target Ground Truth: {test_case['expected_triage_level']}")

print("⚡ Injecting live patient event state into multi-agent graph...\n")

# 2. This is the exact command that actually TRIGGERS the graph execution
final_state = triage_app.invoke(mock_patient_input)

print("\n============================================================")
print("🏁 FINAL SYSTEM TRIAGE OUTPUT")
print("============================================================")
# 3. Pull the exact keys from your official TriageState schema
print(f"Formulated Symptoms: {final_state.get('structured_vitals', {}).get('symptoms', 'None')}")
print(f"Matched Profiles Count: {len(final_state.get('retrieved_context', []))}")
print(f"Classifier Risk Vote: {final_state.get('assigned_triage_level', 'Not assigned')}")
print(f"Auditor Passed Check: {final_state.get('review_passed', 'Not reviewed')}")
print(f"Clinical Justification: {final_state.get('clinical_justification', 'No justification provided.')}")
print("============================================================")