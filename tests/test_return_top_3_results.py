# Run with PYTHONPATH=. python test_return_top_3_results.py
import json
from src.db.vector_retrieval import similarity_search

VALIDATION_INDEX = 0  # change this to inspect a different validation case

with open("val_data/validation_set.json", "r") as f:
    validation_data = json.load(f)

sample = validation_data[VALIDATION_INDEX]

print(f"Validation Case #{VALIDATION_INDEX}")
print(f"Question: {sample['question']}")
print(f"Expected Risk Level: {sample['expected_risk_level']}")
print("-" * 60 + "\n")

results = similarity_search(sample["question"])
if not results:
    print("Search successful, but database is empty. Seed data first.")
else:
    print(f"Successfully retrieved top {len(results)} matches:\n")
    for idx, match in enumerate(results, start=1):
        # 1. Print the match number and the similarity percentage
        print(f"Match #{idx} (Similarity: {match['similarity']*100:.1f}%)")
        
        # 2. Print the category the match belongs to
        print(f"Category: {match['category']}")

        # 3. Print a truncated snippet of the Answer so you can see why it's relevant
        print(f"Stored A: {match['long_answer'][:]}...")
        
        # 4. Add a separator line for visual breathing room
        print("-" * 60 + "\n")