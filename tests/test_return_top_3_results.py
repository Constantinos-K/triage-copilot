# Run with PYTHONPATH=. python tests/test_return_top_3_results.py
import json
from src.db.vector_retrieval import similarity_search
from src.agents_workflow import triage_app

VALIDATION_INDEX = 0  # change this to inspect a different validation case

with open("val_data/validation_set.json", "r") as f:
    validation_data = json.load(f)

sample = validation_data["cases"][VALIDATION_INDEX]

print(f"Validation Case #{VALIDATION_INDEX}")
print(f"Clinical notes: {sample['clinical_notes']}")
print(f"Expected Risk Level: {sample['expected_level']}")
print("-" * 60 + "\n")

results = similarity_search(sample["clinical_notes"])
if not results:
    print("Search successful, but database is empty. Seed data first.")
else:
    print(f"Successfully retrieved top {len(results)} matches:\n")
    for idx, match in enumerate(results, start=1):
        print(f"Match #{idx} (Similarity: {match['similarity']*100:.1f}%)")
        
        print(f"Category: {match['category']}")

        print(f"Answer: {match['long_answer']}")

        print("-" * 60 + "\n")

    # Run the full 4-node graph on the same question so the retrieval quality above can be
    # cross-checked against what the classifier actually did with it.
    print("Running full triage pipeline on the same question...\n")
    initial_state = {"raw_clinical_notes": sample["question"], "messages": []}
    final_state = triage_app.invoke(initial_state)

    # Pull the exact keys from TriageState schema
    print(f"Formulated Symptoms: {final_state.get('structured_vitals', {}).get('symptoms', 'None')}")
    print(f"Matched Profiles Count: {len(final_state.get('retrieved_context', []))}")
    print(f"Classifier Risk Vote: {final_state.get('assigned_triage_level', 'Not assigned')}")
    print(f"Auditor Passed Check: {final_state.get('review_passed', 'Not reviewed')}")
    print(f"Clinical Justification: {final_state.get('clinical_justification', 'No justification provided.')}")