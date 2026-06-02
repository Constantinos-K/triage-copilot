from datasets import load_dataset
from google import genai
from src.db.supabase_client import supabase
from src.config import Config

# Seeding/Embeddings creation for PubMedQA dataset
# Run with PYTHONPATH=. python scripts/fetch_pubmed_qa_data.py
amount_of_records = 50
dataset = load_dataset("qiaojin/pubmed_qa", "pqa_labeled", split=f"train[:{amount_of_records}]")
print("dataset features:\n", dataset.features)

client = genai.Client(api_key=Config.GEMINI_KEY)

for item in dataset:
    # Create Embedding (one embedding for every question + answer pair--one embedding call per row)
    embedding_response = client.models.embed_content(
        model="gemini-embedding-001",
        contents=item['question'] + " " + item['long_answer'] # every embedding contains a question and its corresponding long answer
    )
    vector = embedding_response.embeddings[0].values

    # Insert fetched data to Supabase db
    supabase.table("knowledge_base").insert({
        "content": item['long_answer'],
        "category": "triage",
        "embedding": vector
    }).execute()
    print(f"Inserted record for: {item['question'][:30]}...") # print only first 30 chars followed by ...