
import faiss
import numpy as np
import os
import pickle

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


def search_similar_chunks(
    index,
    query_embedding,
    chunks,
    top_k=5,
    threshold=0.4
):

    query_embedding = np.asarray(
        query_embedding,
        dtype=np.float32
    ).reshape(1, -1)

    scores, indices = index.search(
        query_embedding,
        top_k
    )

    results = []

    for score, idx in zip(scores[0], indices[0]):

        if idx == -1:
            continue

        if score < threshold:
            continue

        results.append({
            "chunk_id": chunks[idx]["chunk_id"],
            "text": chunks[idx]["text"],
            "page_number": chunks[idx]["page_number"],
            "similarity": float(score)
        })

    return results
def save_vector_store(index, chunks, folder_path):

    os.makedirs(folder_path, exist_ok=True)

    # Save FAISS index
    faiss.write_index(
        index,
        os.path.join(folder_path, "index.faiss")
    )

    # Save chunk metadata and text
    with open(
        os.path.join(folder_path, "chunks.pkl"),
        "wb"
    ) as f:

        pickle.dump(chunks, f)


def load_vector_store(folder_path):

    # Load FAISS index
    index = faiss.read_index(
        os.path.join(folder_path, "index.faiss")
    )

    # Load chunks
    with open(
        os.path.join(folder_path, "chunks.pkl"),
        "rb"
    ) as f:

        chunks = pickle.load(f)

    return index, chunks