from supabase import create_client
from src.config import Config

# Initialize db client
supabase = create_client(Config.SUPABASE_URL, Config.SUPABASE_KEY)