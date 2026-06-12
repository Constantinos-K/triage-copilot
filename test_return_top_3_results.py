# Run with PYTHONPATH=. python test_return_top_3_results.py
from src.db.vector_retrieval import similarity_search

# results = similarity_search("What are the primary indicators of acute myocardial infarction?")
results = similarity_search("Is there a relationship between the hawkins sign neck fracture necroses?")
if not results:
    print("❌ Search successful, but database is empty. Seed data first.")
else:
    print(f"✅ Successfully retrieved top {len(results)} matches:\n")
    for idx, match in enumerate(results, start=1):
        # 1. Print the match number and the similarity percentage
        print(f"🔥 Match #{idx} (Similarity: {match['similarity']*100:.1f}%)")
        
        # 2. Print the Question retrieved from the database
        print(f"   ❓ Stored Q: {match['question']}")
        
        # 3. Print a truncated snippet of the Answer so you can see why it's relevant
        print(f"   💡 Stored A: {match['long_answer'][:150]}...")
        
        # 4. Add a separator line for visual breathing room
        print("-" * 60 + "\n")