
import json
from pathlib import Path
from collections import Counter

import spacy


# Load English NLP model
nlp = spacy.load("en_core_web_sm")


def extract_keywords(text, top_n=15):
    """
    Extract important keywords and noun phrases
    from a meeting transcript.
    """

    if not text or not text.strip():
        raise ValueError("Transcript cannot be empty.")

    doc = nlp(text)

    # Extract meaningful individual words
    words = [
        token.lemma_.lower()
        for token in doc
        if (
            token.is_alpha
            and not token.is_stop
            and not token.is_punct
            and len(token.text) > 2
        )
    ]

    # Calculate word frequencies
    word_frequency = Counter(words)

    # Extract frequently occurring keywords
    frequent_keywords = [
        {
            "keyword": word,
            "frequency": count
        }
        for word, count in word_frequency.most_common(top_n)
    ]

    # Extract noun phrases
    noun_phrases = [
        chunk.text.lower()
        for chunk in doc.noun_chunks
    ]

    # Remove duplicate noun phrases while preserving order
    unique_phrases = list(dict.fromkeys(noun_phrases))

    return {
        "frequent_keywords": frequent_keywords,
        "noun_phrases": unique_phrases[:top_n]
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
        text = file.read()

    # Extract keywords
    result = extract_keywords(text)

    print("\nKEYWORD EXTRACTION SUCCESSFUL!")
    print("-" * 50)

    print("\nFrequent Keywords:")
    for item in result["frequent_keywords"]:
        print(
            f"{item['keyword']} : {item['frequency']}"
        )

    print("\nExtracted Noun Phrases:")
    for phrase in result["noun_phrases"]:
        print("-", phrase)

    # Save results
    output_path = Path(
        "outputs/transcripts/meeting_sample_keywords.json"
    )

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(result, file, indent=4, ensure_ascii=False)

    print("\nKeyword results saved at:")
    print(output_path)


if __name__ == "__main__":
    main()
