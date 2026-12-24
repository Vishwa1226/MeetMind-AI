
import os
import re
import time

from dotenv import load_dotenv
from google import genai


# Load environment variables from the project's .env file
load_dotenv()


# Retry settings
MAX_RETRIES = 3
INITIAL_RETRY_DELAY = 2

# Temporary HTTP errors for which another attempt may succeed
RETRYABLE_STATUS_CODES = {408, 429, 500, 502, 503, 504}


def get_gemini_client():
    """Create and return an authenticated Gemini client."""

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY not found. "
            "Check your .env file."
        )

    return genai.Client(api_key=api_key)


def is_retryable_error(error):
    """Check whether a Gemini error is temporary."""

    # Check HTTP status code
    status_code = (
        getattr(error, "code", None)
        or getattr(error, "status_code", None)
    )

    try:
        if int(status_code) in RETRYABLE_STATUS_CODES:
            return True
    except (TypeError, ValueError):
        pass

    # Check the exception class name for network errors
    error_name = type(error).__name__.lower()

    retryable_error_names = (
        "apiconnectionerror",
        "connecterror",
        "readerror",
        "writeerror",
        "timeouterror",
        "remoteprotocolerror",
        "networkerror"
    )

    if any(name in error_name for name in retryable_error_names):
        return True

    # Check the error message for temporary connection problems
    error_message = str(error).lower()

    retryable_messages = (
        "server disconnected",
        "connection reset",
        "connection refused",
        "connection timed out",
        "temporarily unavailable",
        "service unavailable",
        "timed out"
    )

    if any(message in error_message for message in retryable_messages):
        return True

    # Final fallback: check whether the status code appears in the message
    match = re.search(
        r"\b(408|429|500|502|503|504)\b",
        error_message
    )

    return match is not None


def generate_response(prompt):
    """Send a text prompt to Gemini with automatic retries."""

    if not prompt or not prompt.strip():
        raise ValueError("Prompt cannot be empty.")

    client = get_gemini_client()

    for attempt in range(1, MAX_RETRIES + 1):

        try:
            response = client.interactions.create(
                model="gemini-3.8-flash",
                input=prompt
            )

            return response.output_text

        except Exception as error:

            # Stop immediately if the error is not temporary
            if not is_retryable_error(error):
                raise RuntimeError(
                    f"Gemini API request failed: {error}"
                ) from error

            # Stop after the final attempt
            if attempt == MAX_RETRIES:
                raise RuntimeError(
                    f"Gemini API request failed after "
                    f"{MAX_RETRIES} attempts: {error}"
                ) from error

            # Wait 2 seconds, then 4 seconds before retrying
            wait_time = INITIAL_RETRY_DELAY * (2 ** (attempt - 1))

            print(
                f"\nGemini temporarily unavailable "
                f"(attempt {attempt}/{MAX_RETRIES})."
            )

            print(f"Retrying in {wait_time} seconds...")

            time.sleep(wait_time)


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

