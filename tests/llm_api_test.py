import os
from google import genai
from dotenv import load_dotenv

# Load your .env file
load_dotenv()

# Initialize genai client that searches automatically for the GEMINI_API_KEY 
client = genai.Client()

response = client.models.generate_content(
    model="gemini-2.5-flash",
    contents="Explain the concept of self-attention in transformers in one sentence."
)

print(response.text)