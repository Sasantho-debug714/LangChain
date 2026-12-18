import os
from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI

# Load environment variables
load_dotenv()

# Select the available AI provider
if os.getenv("OPENAI_API_KEY"):
    model = ChatOpenAI(
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        temperature=0
    )
    provider = "OpenAI"

elif os.getenv("GOOGLE_API_KEY"):
    model = ChatGoogleGenerativeAI(
        model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
        temperature=0
    )
    provider = "Gemini"

else:
    raise ValueError("No supported API key found in .env")

# Send a prompt to the selected model
response = model.invoke(
    "Explain Generative AI to a beginner in two simple sentences."
)

print(f"\nConnected Provider: {provider}")
print("\nAI Response:\n")
print(response.content)