
from src.generator import generate_answer
from src.document_loader import load_pdf
from src.chunking import create_chunks
from src.embeddings import generate_embeddings
from src.vector_store import (
    create_vector_index,
    search_similar_chunks
)


# STEP 1: Load document
pages = load_pdf("data/documents/sample.pdf")


# STEP 2: Create chunks
chunks = create_chunks(
    pages,
    chunk_size=500,
    overlap=100
)

print("Total chunks:", len(chunks))


# STEP 3: Generate document embeddings
texts = [chunk["text"] for chunk in chunks]

embeddings = generate_embeddings(texts)


# STEP 4: Create FAISS index
index = create_vector_index(embeddings)

print("\nFAISS index created!")
print("Vectors stored:", index.ntotal)


# STEP 5: Ask a question
query = "What machine learning projects has Aryan worked on?"


# STEP 6: Convert question into embedding
query_embedding = generate_embeddings([query])


# STEP 7: Retrieve relevant chunks
results = search_similar_chunks(
    index,
    query_embedding,
    chunks,
    top_k=3
)


# STEP 8: Display results
print("\nRetrieved chunks:")

for i, result in enumerate(results):

    print(f"\n--- Result {i+1} ---")

    print("Page:", result["page_number"])

    print("Similarity:", round(result["similarity"], 4))

    print("Text:", result["text"])
# STEP 9: Generate answer using Gemini

answer = generate_answer(
    query=query,
    retrieved_chunks=results
)

print("\n===== FINAL ANSWER =====")
print(answer)