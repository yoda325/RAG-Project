from torch.nn.functional import threshold

from src.generator import generate_answer
from src.vector_store import load_vector_store
from src.document_loader import load_pdf
from src.chunking import create_chunks
from src.embeddings import generate_embeddings
from src.vector_store import (
    create_vector_index,
    search_similar_chunks
)


import os

from src.document_loader import load_pdf
from src.chunking import create_chunks
from src.embeddings import generate_embeddings

from src.vector_store import (
    create_vector_index,
    search_similar_chunks,
    save_vector_store,
    load_vector_store
)


VECTOR_STORE_PATH = "data/vector_store"

# Check whether saved vector store exists
if (
    os.path.exists(f"{VECTOR_STORE_PATH}/index.faiss")
    and os.path.exists(f"{VECTOR_STORE_PATH}/chunks.pkl")
):

    print("Loading existing vector store...")

    index, chunks = load_vector_store(VECTOR_STORE_PATH)

else:

    print("Creating new vector store...")

    # Load PDF
    pages = load_pdf("data/documents/sample.pdf")

    # Create chunks
    chunks = create_chunks(
        pages,
        chunk_size=500,
        overlap=100
    )

    # Generate embeddings
    texts = [chunk["text"] for chunk in chunks]

    embeddings = generate_embeddings(texts)

    # Create FAISS index
    index = create_vector_index(embeddings)

    # Save everything
    save_vector_store(
        index,
        chunks,
        VECTOR_STORE_PATH
    )

#     print("Vector store created and saved!")
#
# print("Total chunks:", len(chunks))
# print("Vectors stored:", index.ntotal)

# from src.vector_store import save_vector_store
#
# save_vector_store(
#     index,
#     chunks,
#     "data/vector_store"
# )
#
# print("Vector store saved successfully!")

# test_queries = [
#     "What happens when the man offers salted circus cashews?",
#     "What does the fake snake represent?",
#     "Who wrote the book?"
# ]
#
# for query in test_queries:
#
#     print("\n" + "=" * 60)
#     print("QUERY:", query)
#
#     query_embedding = generate_embeddings([query])
#
#     results = search_similar_chunks(
#         index,
#         query_embedding,
#         chunks,
#         top_k=5,
#         threshold=0.4
#     )
#
#     for i, result in enumerate(results):
#
#         print(f"\nResult {i+1}")
#         print("Page:", result["page_number"])
#         print("Similarity:", round(result["similarity"], 4))
#         print("Text:", result["text"][:300])

# print("\nFAISS index created!")
# print("Vectors stored:", index.ntotal)
#
# query = "What happens when someone offers salted circus cashews?"
#
# # Convert query into embedding
# query_embedding = generate_embeddings([query])
#
# # Search FAISS
# results = search_similar_chunks(
#     index,
#     query_embedding,
#     chunks,
#     top_k=5
# )
#
# # Display retrieved chunks
# for i, result in enumerate(results):
#
#     print(f"\n===== RESULT {i+1} =====")
#
#     print("Page:", result["page_number"])
#     print("Similarity:", round(result["similarity"], 4))
#     print("Text:", result["text"])
#
#
# STEP 5: Ask a question
query = "what the fuck is the name of author of this book?"


# STEP 6: Convert question into embedding
query_embedding = generate_embeddings([query])


# STEP 7: Retrieve relevant chunks
results = search_similar_chunks(
    index,
    query_embedding,
    chunks,
    top_k=3,
    threshold=0.4
)

#
# # STEP 8: Display results
# print("\nRetrieved chunks:")
#
# for i, result in enumerate(results):
#
#     print(f"\n--- Result {i+1} ---")
#
#     print("Page:", result["page_number"])
#
#     print("Similarity:", round(result["similarity"], 4))
#
#     print("Text:", result["text"])
# STEP 9: Generate answer using Gemini

answer = generate_answer(
    query=query,
    retrieved_chunks=results
)

print("\n===== FINAL ANSWER =====")
print(answer)