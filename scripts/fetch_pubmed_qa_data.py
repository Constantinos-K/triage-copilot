import json
import os
import time  # Added to handle rate-limiting pauses
from datasets import load_dataset
from google import genai
from src.db.supabase_client import supabase
from src.config import Config

# Run with: PYTHONPATH=. python scripts/fetch_pubmed_qa_data.py

validation_records = 100      

print("📥 Fetching data...")
# Slice 0 to 99
validation_dataset = load_dataset("qiaojin/pubmed_qa", "pqa_labeled", split=f"train[:{validation_records}]")
# Slice 100 to 1000
# dataset = load_dataset("qiaojin/pubmed_qa", "pqa_labeled", split=f"train[{validation_records}:]") # Seeding data for RAG knowledge base
dataset = load_dataset("qiaojin/pubmed_qa", "pqa_labeled", split="train[865:]")

print(f"✅ Data fetched. Seeding: {len(dataset)} rows | Validation: {len(validation_dataset)} rows")

# Initialize Gemini Client for Seeding Embeddings
client = genai.Client(api_key=Config.GEMINI_KEY)

# Part 1: Seed the knowledge base 
print("\n🚀 Starting Supabase Knowledge Base seeding...")

# Set batch size to 45 items per batch call to stay comfortably under the 100 ceiling
batch_size = 45  

for i in range(0, len(dataset), batch_size):
    print(f"📦 Processing batch index {i} to {min(i + batch_size, len(dataset))}...")
    
    batch_items = [dataset[j] for j in range(i, min(i + batch_size, len(dataset)))]
    batch_contents = [item['question'] + " " + item['long_answer'] for item in batch_items]
    
    # Batch API Call
    embedding_response = client.models.embed_content(
        model="gemini-embedding-001", 
        contents=batch_contents
    )
    
    # Iterate through the generated embeddings alongside their matching data rows
    for item, embedding_obj in zip(batch_items, embedding_response.embeddings):
        vector = embedding_obj.values

        # Insert record into database
        supabase.table("knowledge_base").insert({
            "question": item['question'],
            "long_answer": item['long_answer'],     
            "category": item.get('category', 'general'), # to understand "item" look at "fetch_pubmed_qa_data.py" script. The .get() method accepts two inputs inside its parentheses: (target_key, fallback_value).
            "embedding": vector
        }).execute()
        print(f"  ↳ Database Seeded: {item['question'][:50]}...") # print only first 50 chars followed by ...

    # --- DEFENSIVE RATE LIMITING GUARD ---
    # After hitting 45 requests in a batch, we sleep for 30 seconds.
    # This guarantees we will never execute more than 90 requests in any rolling 60-second window.
    if i + batch_size < len(dataset):
        print("⏳ Rate limit guard: Sleeping for 30 seconds to refresh the Gemini free-tier quota window...")
        time.sleep(30)

print("✅ Supabase Knowledge Base successfully built.")

# Part 2: Isolate & store the validation dataset
print("\n📦 Processing validation subset...")
final_val_dataset = []

for item in validation_dataset:
    final_val_dataset.append({
        "question": item['question'],
        "expected_risk_level": "PLACEHOLDER",  
        "long_answer": item['long_answer']
    })

os.makedirs("val_data", exist_ok=True)
validation_file_path = "val_data/validation_set.json"

with open(validation_file_path, "w", encoding="utf-8") as f:
    json.dump(final_val_dataset, f, indent=4, ensure_ascii=False)

print(f"🎉 Validation subset securely compiled locally at: {validation_file_path}")