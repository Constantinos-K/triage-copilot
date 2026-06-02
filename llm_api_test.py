import os
from google import genai
from dotenv import load_dotenv

# Load your .env file
load_dotenv()

# Initialize genai client that searches automatically for GEMINI_API_KEY in your environment
client = genai.Client()

# Send a simple prompt
response = client.models.generate_content(
    model="gemini-2.5-flash",
    contents="Explain the concept of self-attention in transformers."
)

print(response.text)