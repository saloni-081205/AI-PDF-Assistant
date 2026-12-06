
import os
import pickle
import re
import faiss

from rank_bm25 import BM25Okapi

from utils.embeddings import (
    generate_embeddings,
    generate_query_embedding
)


def tokenize_text(text):
    """Convert text into lowercase tokens."""
    return re.findall(r"\b\w+\b", text.lower())


# =====================================
# 1. BUILD VECTOR DATABASE
# =====================================

def build_vector_store(chunks, db_path="vector_db"):

    if not chunks:
        raise ValueError("No chunks available to index.")

    os.makedirs(db_path, exist_ok=True)

    texts = [chunk["text"] for chunk in chunks]

    embeddings = generate_embeddings(texts)

    dimension = embeddings.shape[1]

    # Create FAISS index
    index = faiss.IndexFlatIP(dimension)

    index.add(embeddings.astype("float32"))

    # Save FAISS index
    index_path = os.path.join(db_path, "document.index")

    faiss.write_index(index, index_path)

    # Save complete chunk metadata
    chunks_path = os.path.join(db_path, "chunks.pkl")

    with open(chunks_path, "wb") as file:
        pickle.dump(chunks, file)

    print("Vector database created successfully!")
    print("Total chunks indexed:", len(chunks))


# =====================================
# 2. HYBRID SEARCH
# =====================================


def search_similar_chunks(
    question,
    db_path="vector_db",
    top_k=6,
    min_similarity=0.20
):
    index_path = os.path.join(db_path, "document.index")
    chunks_path = os.path.join(db_path, "chunks.pkl")

    if not os.path.exists(index_path):
        raise FileNotFoundError("FAISS index not found.")

    if not os.path.exists(chunks_path):
        raise FileNotFoundError("Chunks file not found.")

    if not question or not question.strip():
        return []

    index = faiss.read_index(index_path)

    with open(chunks_path, "rb") as file:
        chunks = pickle.load(file)

    if not chunks:
        return []

    if index.ntotal != len(chunks):
        raise ValueError("FAISS index and chunks are inconsistent.")

    query_vector = generate_query_embedding(question).astype("float32")

    candidate_k = min(top_k * 3, len(chunks))

    # Semantic search
    semantic_scores, semantic_indices = index.search(
        query_vector,
        candidate_k
    )

    semantic_score_map = {
        int(idx): float(score)
        for idx, score in zip(
            semantic_indices[0],
            semantic_scores[0]
        )
        if idx != -1
    }

    # Keyword search
    tokenized_corpus = [
        tokenize_text(chunk["text"])
        for chunk in chunks
    ]

    bm25 = BM25Okapi(tokenized_corpus)
    query_tokens = tokenize_text(question)

    keyword_scores = bm25.get_scores(query_tokens)

    keyword_indices = sorted(
        range(len(keyword_scores)),
        key=lambda i: keyword_scores[i],
        reverse=True
    )[:candidate_k]

    # Keep candidates that have reasonable semantic similarity
    # OR a positive keyword match.
    candidates = set()

    for idx, score in semantic_score_map.items():
        if score >= min_similarity:
            candidates.add(idx)

    for idx in keyword_indices:
        if keyword_scores[idx] > 0:
            candidates.add(idx)

    if not candidates:
        return []

    # Reciprocal Rank Fusion
    rrf_scores = {}
    k = 60

    for rank, idx in enumerate(semantic_indices[0]):
        idx = int(idx)

        if idx in candidates:
            rrf_scores[idx] = (
                rrf_scores.get(idx, 0) + 1 / (k + rank + 1)
            )

    for rank, idx in enumerate(keyword_indices):
        if idx in candidates:
            rrf_scores[idx] = (
                rrf_scores.get(idx, 0) + 1 / (k + rank + 1)
            )

    ranked_indices = sorted(
        rrf_scores,
        key=rrf_scores.get,
        reverse=True
    )[:top_k]

    results = []

    for idx in ranked_indices:
        result = chunks[idx].copy()

        result["score"] = float(rrf_scores[idx])
        result["semantic_similarity"] = semantic_score_map.get(idx, 0.0)
        result["keyword_score"] = float(keyword_scores[idx])

        results.append(result)

    return results
