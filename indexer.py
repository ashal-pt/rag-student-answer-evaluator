"""Create a local ChromaDB index from the PDF passages."""
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer
from similarity import cosine_similarity, similarity_percentage


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
COLLECTION_NAME = "study_material"
DATABASE_PATH = Path(__file__).resolve().parent / "chroma_db"
_model = None


def get_embedding_model() -> SentenceTransformer:
    """Load the embedding model once, then reuse it for later questions."""
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)
    return _model


def save_chunks_to_database(chunks: list[str]) -> int:
    """Embed passages and replace the local study_material collection."""
    if not chunks:
        raise ValueError("Choose a PDF with text before building the index.")

    vectors = get_embedding_model().encode(chunks, normalize_embeddings=True).tolist()

    client = chromadb.PersistentClient(path=str(DATABASE_PATH))
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    old_ids = collection.get()["ids"]
    if old_ids:
        collection.delete(ids=old_ids)

    collection.add(
        ids=[f"passage_{number}" for number in range(len(chunks))],
        documents=chunks,
        embeddings=vectors,
    )
    return len(chunks)


def retrieve_passages(question: str, limit: int = 3) -> list[str]:
    """Find the passages nearest to a student's question in the local index."""
    question = question.strip()
    if not question:
        raise ValueError("Type a question first.")

    client = chromadb.PersistentClient(path=str(DATABASE_PATH))
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )
    count = collection.count()
    if count == 0:
        raise ValueError("No study passages are indexed yet. Ask the teacher to create the PDF index first.")

    vector = get_embedding_model().encode([question], normalize_embeddings=True).tolist()
    results = collection.query(
        query_embeddings=vector,
        n_results=min(limit, count),
        include=["documents"],
    )
    return results["documents"][0]


def evaluate_answer(question: str, answer: str, limit: int = 3) -> tuple[int, list[str], int]:
    """Compare an answer to question-relevant passages; return score and match."""
    if not answer.strip():
        raise ValueError("Write an answer before checking similarity.")

    passages = retrieve_passages(question, limit)
    vectors = get_embedding_model().encode([answer, *passages], normalize_embeddings=True)
    scores = [cosine_similarity(vectors[0].tolist(), vector.tolist()) for vector in vectors[1:]]
    best_match = max(range(len(scores)), key=scores.__getitem__)
    return similarity_percentage(scores[best_match]), passages, best_match
