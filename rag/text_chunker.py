
import re


def split_into_sentences(text):
    """Split transcript text into sentences."""

    text = re.sub(r"\s+", " ", text).strip()

    if not text:
        return []

    sentences = re.split(r"(?<=[.!?])\s+", text)

    return [sentence.strip() for sentence in sentences if sentence.strip()]


def chunk_text(text, chunk_size=120, overlap=30):
    """
    Divide transcript into smaller text chunks.

    chunk_size: maximum approximate number of words per chunk.
    overlap: number of words repeated between consecutive chunks.
    """

    if not text or not text.strip():
        raise ValueError("Transcript text cannot be empty.")

    if chunk_size <= 0:
        raise ValueError("Chunk size must be greater than zero.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "Overlap must be non-negative and smaller than chunk size."
        )

    sentences = split_into_sentences(text)

    chunks = []
    current_words = []

    def save_chunk(words):
        if words:
            chunk_number = len(chunks) + 1

            chunks.append({
                "chunk_id": chunk_number,
                "text": " ".join(words),
                "word_count": len(words)
            })

    for sentence in sentences:
        sentence_words = sentence.split()

        # Split unusually long sentences into smaller pieces.
        if len(sentence_words) > chunk_size:
            if current_words:
                save_chunk(current_words)
                current_words = []

            step = chunk_size - overlap

            for start in range(0, len(sentence_words), step):
                part = sentence_words[start:start + chunk_size]

                save_chunk(part)

                if start + chunk_size >= len(sentence_words):
                    break

            continue

        # Add sentence to the current chunk if it fits.
        if len(current_words) + len(sentence_words) <= chunk_size:
            current_words.extend(sentence_words)

        else:
            save_chunk(current_words)

            # Preserve some context between chunks.
            current_words = current_words[-overlap:] if overlap else []
            current_words.extend(sentence_words)

    save_chunk(current_words)

    return chunks


if __name__ == "__main__":

    transcript_path = "outputs/meeting_reports/meeting_sample/transcript.txt"

    with open(transcript_path, "r", encoding="utf-8") as file:
        transcript = file.read()

    chunks = chunk_text(transcript)

    print("\nTEXT CHUNKING COMPLETED!")
    print("-" * 40)
    print(f"Total chunks generated: {len(chunks)}")

    for chunk in chunks:
        print(f"\nChunk {chunk['chunk_id']}")
        print(f"Word count: {chunk['word_count']}")
        print(f"Text: {chunk['text']}")

