from google import genai
from src.config import Config
from src.db.supabase_client import supabase

client = genai.Client(api_key=Config.GEMINI_KEY)

def similarity_search(query_text: str, limit: int = 3, threshold: float = 0.7):
    # 1. Generate embedding for the incoming user query
    response = client.models.embed_content(
        model="gemini-embedding-001",
        contents=query_text
    )
    query_vector = response.embeddings[0].values

    # 2. Call the Supabase RPC (Remote Procedure Call) function match_knowledge_base
    rpc_response = supabase.rpc(
        "match_knowledge_base",
        {
            "query_embedding": query_vector,
            "match_threshold": threshold,
            "match_count": limit
        }
    ).execute()

    return rpc_response.data