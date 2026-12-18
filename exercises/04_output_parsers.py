import os
from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser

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

# Define the expected output structure
parser = JsonOutputParser()

# Create prompt template
prompt = ChatPromptTemplate.from_messages([
    ("system", """
    You are a customer feedback analyst.
    Return your answer as valid JSON only.

    Required fields:
    - sentiment
    - reason
    - suggested_action

    {format_instructions}
    """),
    ("human", "Analyse this review: {review}")
])

# Insert formatting instructions
formatted_prompt = prompt.invoke({
    "review": "The product is excellent, but delivery was very late.",
    "format_instructions": parser.get_format_instructions()
})

# Generate and parse response
response = model.invoke(formatted_prompt)
result = parser.parse(
    response.content if isinstance(response.content, str)
    else "\n".join(
        block["text"] for block in response.content
        if isinstance(block, dict) and block.get("type") == "text"
    )
)

print("\nStructured Feedback Analysis:\n")
print(result)

print("\nIndividual Fields:")
print("Sentiment:", result["sentiment"])
print("Reason:", result["reason"])
print("Action:", result["suggested_action"])