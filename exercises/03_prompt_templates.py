import os
from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI

from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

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

# Create a reusable prompt template
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a customer feedback analyst."),
    ("human", """
    Analyse the following customer review:

    Review: {review}

    Return:
    1. Sentiment
    2. Main complaint or appreciation
    3. Suggested business action
    """)
])

# Insert actual customer feedback
formatted_prompt = prompt.invoke({
    "review": "The customer support team was very helpful, but the refund process was extremely slow."
})

# Send the prompt to the model
response = model.invoke(formatted_prompt)

print("\nCustomer Feedback Analysis:\n")
print(response.content)