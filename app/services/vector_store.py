import chromadb
from chromadb.utils import embedding_functions

from app.config import COLLECTION_NAME, VECTOR_DB_PATH
from app.services.document_loader import load_all_pdfs
from app.services.preprocessing import chunk_pages

# Uses ChromaDB's built-in ONNX all-MiniLM-L6-v2 embedder (fast, offline, zero 404s)
default_ef = embedding_functions.DefaultEmbeddingFunction()

def get_chroma_collection():
    """Return persistent ChromaDB collection with cosine similarity."""
    chroma_client = chromadb.PersistentClient(path=VECTOR_DB_PATH)
    return chroma_client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=default_ef,
        metadata={"hnsw:space": "cosine"},
    )

def build_vector_store(reset: bool = True) -> int:
    """Load PDFs, preprocess into chunks, embed, and store in ChromaDB."""
    chroma_client = chromadb.PersistentClient(path=VECTOR_DB_PATH)

    if reset:
        try:
            chroma_client.delete_collection(name=COLLECTION_NAME)
        except Exception:
            pass

    collection = chroma_client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=default_ef,
        metadata={"hnsw:space": "cosine"},
    )

    pages = load_all_pdfs()
    chunks = chunk_pages(pages)
    if not chunks:
        return 0

    collection.add(
        ids=[c["chunk_id"] for c in chunks],
        documents=[c["text"] for c in chunks],
        metadatas=[c["metadata"] for c in chunks],
    )
    return len(chunks)

def retrieve_relevant_chunks(query: str, top_k: int = 3) -> list[dict]:
    """Retrieve top-k matching chunks with similarity scores and metadata."""
    collection = get_chroma_collection()
    if collection.count() == 0:
        build_vector_store(reset=False)

    results = collection.query(
        query_texts=[query],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    matches = []
    for i in range(len(results["ids"][0])):
        distance = results["distances"][0][i]
        similarity = round(1 - distance, 4)
        matches.append({
            "chunk_id": results["ids"][0][i],
            "text": results["documents"][0][i],
            "metadata": results["metadatas"][0][i],
            "similarity": similarity,
        })
    return matches

if __name__ == "__main__":
    count = build_vector_store(reset=True)
    print(f"Indexed {count} chunks into ChromaDB at '{VECTOR_DB_PATH}'.\n")

    test_query = "What is the non-maintenance charge for FinBase Prime?"
    hits = retrieve_relevant_chunks(test_query, top_k=2)
    print(f"Test Query: {test_query}")
    for h in hits:
        print(f"- [{h['metadata']['doc_id']} | {h['metadata']['source']} p.{h['metadata']['page']}] (Score: {h['similarity']})")
