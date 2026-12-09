
import json
from pathlib import Path

import spacy


# Load the English NLP model
nlp = spacy.load("en_core_web_sm")


def preprocess_text(text):
    """
    Process raw meeting transcript using spaCy.
    """

    if not text or not text.strip():
        raise ValueError("Transcript cannot be empty.")

    # Normalize unnecessary whitespace
    normalized_text = " ".join(text.split())

    # Process text using spaCy
    doc = nlp(normalized_text)

    # Extract sentences
    sentences = [
        sentence.text.strip()
        for sentence in doc.sents
    ]

    # Extract tokens
    tokens = [
        token.text
        for token in doc
        if not token.is_space
    ]

    # Extract meaningful words.
    # Preserve negations such as not, no, and never.
    processed_tokens = [
        token.lemma_.lower()
        for token in doc
        if (
            token.is_alpha
            and not token.is_stop
            or token.lower_ in {"not", "no", "never"}
        )
    ]

    cleaned_text = " ".join(processed_tokens)

    return {
        "sentences": sentences,
        "tokens": tokens,
        "processed_tokens": processed_tokens,
        "cleaned_text": cleaned_text
    }


def main():

    transcript_path = Path(
        "outputs/transcripts/meeting_sample_transcript.txt"
    )

    if not transcript_path.exists():
        print("Transcript file not found!")
        print(f"Expected location: {transcript_path}")
        return

    # Read original transcript
    with open(transcript_path, "r", encoding="utf-8") as file:
        raw_text = file.read()

    # Preprocess transcript
    result = preprocess_text(raw_text)

    # Display results
    print("\nNLP PREPROCESSING SUCCESSFUL!")
    print("-" * 50)

    print("\nOriginal Transcript:")
    print(raw_text)

    print("\nSentences:")
    for sentence in result["sentences"]:
        print("-", sentence)

    print("\nTokens:")
    print(result["tokens"])

    print("\nProcessed Tokens:")
    print(result["processed_tokens"])

    print("\nCleaned Text:")
    print(result["cleaned_text"])

    # Save structured output
    output_dir = Path("outputs/transcripts")
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "meeting_sample_preprocessed.json"

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(result, file, indent=4, ensure_ascii=False)

    print("\nPreprocessed JSON saved at:")
    print(output_path)


if __name__ == "__main__":
    main()
