
import faiss
import numpy as np


def create_vector_index(embeddings):

    # FAISS expects float32 vectors
    embeddings = np.asarray(
        embeddings,
        dtype=np.float32
    )

    # Create index using inner product
    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(dimension)

    # Add all document embeddings
    index.add(embeddings)

    return index


def search_similar_chunks(index, query_embedding, chunks, top_k=3):

    query_embedding = np.asarray(
        query_embedding,
        dtype=np.float32
    ).reshape(1, -1)

    # Search for the most similar vectors
    scores, indices = index.search(query_embedding, top_k)

    results = []

    for score, idx in zip(scores[0], indices[0]):

        if idx == -1:
            continue

        results.append({
            "text": chunks[idx]["text"],
            "page_number": chunks[idx]["page_number"],
            "similarity": float(score)
        })

    return results
