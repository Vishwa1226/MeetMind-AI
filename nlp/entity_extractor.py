
import json
from pathlib import Path

import spacy


# Load English NLP model
nlp = spacy.load("en_core_web_sm")


def extract_entities(text):

    if not text or not text.strip():
        raise ValueError("Transcript cannot be empty.")

    doc = nlp(text)

    entities = []

    for entity in doc.ents:

        entities.append({
            "text": entity.text,
            "label": entity.label_,
            "description": spacy.explain(entity.label_)
        })

    return entities


def main():

    transcript_path = Path(
        "outputs/transcripts/meeting_sample_transcript.txt"
    )

    if not transcript_path.exists():
        print("Transcript file not found!")
        print(f"Expected location: {transcript_path}")
        return

    with open(transcript_path, "r", encoding="utf-8") as file:
        text = file.read()

    # Extract named entities
    entities = extract_entities(text)

    print("\nNAMED ENTITY RECOGNITION SUCCESSFUL!")
    print("-" * 50)

    if not entities:
        print("No named entities identified in this transcript.")

    for entity in entities:
        print(
            f"{entity['text']} | "
            f"{entity['label']} | "
            f"{entity['description']}"
        )

    # Save results
    output_path = Path(
        "outputs/transcripts/meeting_sample_entities.json"
    )

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(entities, file, indent=4, ensure_ascii=False)

    print("\nEntity results saved at:")
    print(output_path)


if __name__ == "__main__":
    main()

