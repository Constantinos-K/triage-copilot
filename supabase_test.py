from src.db.supabase_client import supabase

try:
    data = supabase.table("knowledge_base").select("*").limit(1).execute()
    print("Connection successful!")
except Exception as e:
    print(f"Connection failed: {e}")