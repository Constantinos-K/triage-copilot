import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    GEMINI_KEY = os.getenv("GEMINI_API_KEY")
    SUPABASE_URL = os.getenv("SUPABASE_URL")
    SUPABASE_KEY = os.getenv("SUPABASE_SERVICE_KEY")
    DEEPSEEK_KEY = os.getenv("DEEPSEEK_API_KEY")