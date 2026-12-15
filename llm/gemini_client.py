
import os

from dotenv import load_dotenv
from google import genai


# Load environment variables from the project's .env file
load_dotenv()


def get_gemini_client():
    """Create and return an authenticated Gemini client."""

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY not found. "
            "Check your .env file."
        )

    return genai.Client(api_key=api_key)


def generate_response(prompt):
    """Send a text prompt to Gemini and return its response."""

    if not prompt or not prompt.strip():
        raise ValueError("Prompt cannot be empty.")

    client = get_gemini_client()

    try:
        response = client.interactions.create(
            model="gemini-3.8-flash",
            input=prompt
        )

        return response.output_text

    except Exception as error:
        raise RuntimeError(
            f"Gemini API request failed: {error}"
        ) from error


def main():

    print("\nConnecting to Gemini...")
    
    prompt = (
        "Explain what an AI-powered meeting assistant does "
        "in three simple sentences."
    )

    try:
        result = generate_response(prompt)

        print("\nGemini API connection successful!")
        print("-" * 50)
        print("\nGemini Response:\n")
        print(result)

    except Exception as error:
        print("\nError:")
        print(error)


if __name__ == "__main__":
    main()

