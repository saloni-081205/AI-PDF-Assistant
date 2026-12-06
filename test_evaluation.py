
from utils.vector_store import search_similar_chunks


def calculate_precision_at_k(results, relevant_chunk_ids, k):

    if k <= 0:
        raise ValueError("K must be greater than zero.")

    retrieved_ids = [
        chunk["chunk_id"]
        for chunk in results[:k]
    ]

    relevant_count = sum(
        1 for chunk_id in retrieved_ids
        if chunk_id in relevant_chunk_ids
    )

    return relevant_count / k


# Example question and manually verified relevant chunks
question = "What are the objectives of the project?"

# Replace these IDs after inspecting your retrieved chunks
relevant_chunk_ids = {2, 3, 4}

results = search_similar_chunks(
    question,
    db_path="vector_db",
    top_k=5
)

precision = calculate_precision_at_k(
    results,
    relevant_chunk_ids,
    k=5
)

print("Question:", question)
print("Precision@5:", round(precision, 3))

for result in results:
    print(
        result["chunk_id"],
        result.get("heading"),
        result.get("page")
    )
