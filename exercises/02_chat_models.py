import os
from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

load_dotenv()

# Select AI provider
provider = os.getenv("AI_PROVIDER", "").lower()

if provider == "gemini":
    model = ChatGoogleGenerativeAI(
        model=os.getenv("GEMINI_MODEL"),
        google_api_key=os.getenv("GEMINI_API_KEY")
    )

elif provider == "openai":
    model = ChatOpenAI(
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        api_key=os.getenv("OPENAI_API_KEY")
    )

else:
    raise ValueError("Unsupported AI provider")

# Define conversation messages
messages = [
    SystemMessage(
        content="You are a friendly AI trainer. Explain technical concepts using simple real-world examples."
    ),
    HumanMessage(
        content="What is an API? Explain using a restaurant example."
    )
]

# Invoke the model
response = model.invoke(messages)

# Display readable output
print("\nAI Provider:", provider.upper())
print("\nAI Response:\n")

if isinstance(response.content, str):
    print(response.content)
else:
    for block in response.content:
        if isinstance(block, dict) and block.get("type") == "text":
            print(block["text"])