
import json
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

DATA_DIR = Path("outputs/rag/meeting_sample")

EMBEDDINGS_FILE = DATA_DIR / "embeddings.npy"
CHUNKS_FILE = DATA_DIR / "chunks.json"
INDEX_FILE = DATA_DIR / "meeting_index.faiss"


def load_embedding_data():
    """Load transcript embeddings and their corresponding text chunks."""

    if not EMBEDDINGS_FILE.is_file():
        raise FileNotFoundError(
            f"Embeddings not found: {EMBEDDINGS_FILE}. "
            "Run the embedding generator first."
        )

    if not CHUNKS_FILE.is_file():
        raise FileNotFoundError(
            f"Chunks not found: {CHUNKS_FILE}. "
            "Run the text chunker and embedding generator first."
        )

    embeddings = np.load(EMBEDDINGS_FILE)

    with open(CHUNKS_FILE, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    if len(embeddings) != len(chunks):
        raise ValueError(
            "The number of embeddings does not match "
            "the number of text chunks."
        )

    return embeddings, chunks


def create_vector_index():
    """Create and save a FAISS similarity-search index."""

    print("\nLoading meeting embeddings...")

    embeddings, chunks = load_embedding_data()

    # FAISS expects a contiguous float32 NumPy array.
    embeddings = np.ascontiguousarray(
        embeddings,
        dtype=np.float32
    )

    if embeddings.ndim != 2 or embeddings.shape[0] == 0:
        raise ValueError("Embeddings must be a non-empty 2D array.")

    # IndexFlatIP performs exact inner-product similarity search.
    # Since our embeddings are normalized, this is cosine similarity.
    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(dimension)

    print("Adding embeddings to FAISS index...")

    index.add(embeddings)

    # Save the index for future use.
    faiss.write_index(index, str(INDEX_FILE))

    print("\nFAISS INDEX CREATED SUCCESSFULLY!")
    print("-" * 45)
    print(f"Total vectors stored: {index.ntotal}")
    print(f"Vector dimensions: {dimension}")
    print(f"Index saved at: {INDEX_FILE}")

    return index


def search_similar_chunks(query, top_k=3):
    """Find the most relevant meeting transcript chunks."""

    if not query or not query.strip():
        raise ValueError("Search query cannot be empty.")

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")

    if not INDEX_FILE.is_file():
        raise FileNotFoundError(
            "FAISS index not found. Create the index first."
        )

    # Load the saved FAISS index and original chunk data.
    index = faiss.read_index(str(INDEX_FILE))
    _, chunks = load_embedding_data()

    # Load the same embedding model used during Day 14.
    model = SentenceTransformer(MODEL_NAME, device="cpu")

    print("\nConverting search query into an embedding...")

    query_embedding = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    query_embedding = np.ascontiguousarray(
        query_embedding,
        dtype=np.float32
    )

    # Do not request more results than available vectors.
    result_count = min(top_k, index.ntotal)

    if result_count == 0:
        return []

    # Search for the closest vectors.
    scores, indices = index.search(
        query_embedding,
        result_count
    )

    results = []

    for score, chunk_index in zip(scores[0], indices[0]):

        if chunk_index == -1:
            continue

        results.append({
            "chunk_id": chunks[chunk_index]["chunk_id"],
            "text": chunks[chunk_index]["text"],
            "similarity_score": float(score)
        })

    return results


def main():

    # Create the index if it does not already exist.
    if not INDEX_FILE.is_file():
        create_vector_index()

    print("\n" + "=" * 50)
    print("       MEETMIND AI - SEMANTIC SEARCH")
    print("=" * 50)

    query = input("\nEnter your meeting search query: ").strip()

    try:
        results = search_similar_chunks(query, top_k=3)

        print("\nMOST RELEVANT MEETING SECTIONS")
        print("-" * 50)

        if not results:
            print("No transcript chunks are available.")
            return

        for result in results:
            print(f"\nChunk ID: {result['chunk_id']}")
            print(
                f"Similarity score: "
                f"{result['similarity_score']:.4f}"
            )
            print(f"Text: {result['text']}")

    except Exception as error:
        print(f"\nSearch failed: {error}")


if __name__ == "__main__":
    main()

