import json
from src.agents_workflow import triage_app

# Load the validation dataset we just extracted
with open("val_data/validation_set.json", "r") as f:
    validation_data = json.load(f)

# Grab the very first validation item to test
test_case = validation_data[0] 

print("test_case:\n", test_case)
print("raw_clinical_notes:\n", test_case["question"])
exit()

mock_patient_input = {
    "raw_clinical_notes": test_case["question"],
    "messages": []
}

print(f"Testing evaluation record against Target Ground Truth: {test_case['expected_risk_level']}")

print("Injecting live patient event state into multi-agent graph...\n")

# Trigger graph execution
final_state = triage_app.invoke(mock_patient_input)

print("\n============================================================")
print("FINAL SYSTEM TRIAGE OUTPUT")
print("============================================================")
# Pull the exact keys from TriageState schema
print(f"Formulated Symptoms: {final_state.get('structured_vitals', {}).get('symptoms', 'None')}")
print(f"Matched Profiles Count: {len(final_state.get('retrieved_context', []))}")
print(f"Classifier Risk Vote: {final_state.get('assigned_triage_level', 'Not assigned')}")
print(f"Auditor Passed Check: {final_state.get('review_passed', 'Not reviewed')}")
print(f"Clinical Justification: {final_state.get('clinical_justification', 'No justification provided.')}")
print("============================================================")