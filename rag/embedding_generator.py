
import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from rag.text_chunker import chunk_text


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def save_json(data, file_path):
    """Save data in JSON format."""

    with open(file_path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, ensure_ascii=False)


def generate_embeddings(chunks, output_dir="outputs/rag/meeting_sample"):
    """
    Generate numerical embeddings for transcript chunks
    using Sentence Transformers.
    """

    if not chunks:
        raise ValueError("No text chunks provided.")

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    texts = [chunk["text"] for chunk in chunks]

    print("\nLoading Sentence Transformer model...")
    model = SentenceTransformer(MODEL_NAME, device="cpu")

    print("Generating embeddings...")
    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    # Save numerical vectors.
    embeddings_file = output_path / "embeddings.npy"
    np.save(embeddings_file, embeddings)

    # Save the corresponding chunk information.
    chunks_file = output_path / "chunks.json"
    save_json(chunks, chunks_file)

    print("\nEMBEDDINGS GENERATED SUCCESSFULLY!")
    print("-" * 45)
    print(f"Model: {MODEL_NAME}")
    print(f"Total chunks: {len(chunks)}")
    print(f"Embedding dimensions: {embeddings.shape[1]}")
    print(f"Embedding shape: {embeddings.shape}")
    print(f"Embeddings saved: {embeddings_file}")
    print(f"Chunks saved: {chunks_file}")

    return embeddings


def main():
    transcript_path = Path(
        "outputs/meeting_reports/meeting_sample/transcript.txt"
    )

    if not transcript_path.is_file():
        raise FileNotFoundError(
            f"Transcript not found: {transcript_path}"
        )

    transcript = transcript_path.read_text(encoding="utf-8")

    print("\nSplitting transcript into chunks...")
    chunks = chunk_text(
        transcript,
        chunk_size=120,
        overlap=30
    )

    print(f"Total chunks created: {len(chunks)}")

    generate_embeddings(chunks)


if __name__ == "__main__":
    main()

