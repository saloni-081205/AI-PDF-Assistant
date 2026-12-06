
import os
import pickle

from utils.vector_store import search_similar_chunks

from utils.gemini_service import (
    generate_answer,
    generate_summary,
    rewrite_followup_question
)

# =====================================
# 1. ASK QUESTION - SINGLE PDF
# =====================================

def ask_question(
    question,
    db_path="vector_db",
    conversation_history=None
):

    if not question or not question.strip():
        raise ValueError("Please enter a question.")

    # Rewrite follow-up question
    search_question = rewrite_followup_question(
        question,
        conversation_history or []
    )

    # Retrieve relevant chunks
    retrieved_chunks = search_similar_chunks(
        search_question,
        db_path=db_path,
        top_k=6
    )

    if not retrieved_chunks:
        return {
            "answer": "No relevant information was found in the provided document.",
            "sources": []
        }

    # Prepare context
    context_parts = []

    for chunk in retrieved_chunks:

        heading = chunk.get("heading", "General Content")
        pages = chunk.get("pages", [chunk.get("page")])

        context_parts.append(f"""
SECTION: {heading}
SOURCE PAGES: {pages}
CONTENT:
{chunk["text"]}
""")

    context = "\n\n".join(context_parts)

    # Generate answer
    answer = generate_answer(question, context)

    # Collect source pages
    sources = sorted({
        page
        for chunk in retrieved_chunks
        for page in chunk.get("pages", [chunk.get("page")])
        if page is not None
    })

    return {
        "answer": answer,
        "sources": sources
    }

# =====================================
# 2. ASK MULTIPLE DOCUMENTS
# =====================================

def ask_multiple_documents(
    question,
    document_databases,
    conversation_history=None,
    top_k=6
):

    if not question or not question.strip():
        raise ValueError("Please enter a question.")

    if not document_databases:
        return {
            "answer": "No documents are available for searching.",
            "sources": []
        }

    # Rewrite follow-up question
    search_question = rewrite_followup_question(
        question,
        conversation_history or []
    )

    all_results = []

    # Search each selected PDF
    for document_name, db_path in document_databases.items():

        retrieved_chunks = search_similar_chunks(
            search_question,
            db_path=db_path,
            top_k=top_k
        )

        for rank, chunk in enumerate(retrieved_chunks):

            chunk_copy = chunk.copy()

            chunk_copy["document"] = document_name

            # Rank-based score for combining results
            chunk_copy["combined_score"] = 1 / (60 + rank + 1)

            all_results.append(chunk_copy)

    # Sort results from all PDFs
    all_results.sort(
        key=lambda item: item["combined_score"],
        reverse=True
    )

    final_results = all_results[:top_k]

    if not final_results:
        return {
            "answer": "No relevant information was found in the selected documents.",
            "sources": []
        }

    # Prepare combined context
    context_parts = []

    for chunk in final_results:

        heading = chunk.get("heading", "General Content")
        pages = chunk.get("pages", [chunk.get("page")])

        context_parts.append(f"""
DOCUMENT: {chunk["document"]}
SECTION: {heading}
SOURCE PAGES: {pages}
CONTENT:
{chunk["text"]}
""")

    context = "\n\n".join(context_parts)

    # Generate answer using Gemini
    answer = generate_answer(question, context)

    # Collect document-wise sources
    sources = []

    for chunk in final_results:

        source = {
            "document": chunk["document"],
            "pages": chunk.get(
                "pages",
                [chunk.get("page")]
            )
        }

        if source not in sources:
            sources.append(source)

    return {
        "answer": answer,
        "sources": sources
    }

# =====================================
# 3. SUMMARIZE DOCUMENT
# =====================================

def summarize_document(
    db_path="vector_db",
    group_size=10
):

    chunks_path = os.path.join(
        db_path,
        "chunks.pkl"
    )

    if not os.path.exists(chunks_path):
        raise FileNotFoundError("Document chunks not found.")

    # Load chunks
    with open(chunks_path, "rb") as file:
        chunks = pickle.load(file)

    if not chunks:
        raise ValueError("No document content available to summarize.")

    if group_size <= 0:
        raise ValueError("Group size must be greater than zero.")

    # Map: summarize groups of chunks
    partial_summaries = []

    for start in range(0, len(chunks), group_size):

        group = chunks[start:start + group_size]

        group_text = "\n\n".join(
            f"Section: {chunk.get('heading', 'General Content')}\n"
            f"Pages: {chunk.get('pages', [chunk.get('page')])}\n"
            f"{chunk['text']}"
            for chunk in group
        )

        print(
            f"Summarizing chunks {start + 1} to "
            f"{min(start + group_size, len(chunks))} "
            f"of {len(chunks)}"
        )

        summary = generate_summary(
            group_text,
            instruction=(
                "Summarize the important information from this "
                "document section. Preserve key facts, concepts, "
                "names, and figures."
            )
        )

        partial_summaries.append(summary)

    # Reduce: combine partial summaries if necessary
    while len("\n\n".join(partial_summaries)) > 18000:

        reduced_summaries = []

        for start in range(0, len(partial_summaries), group_size):

            summary_group = partial_summaries[
                start:start + group_size
            ]

            group_text = "\n\n".join(summary_group)

            reduced = generate_summary(
                group_text,
                instruction=(
                    "Combine these partial summaries into a "
                    "concise summary while preserving important "
                    "information."
                )
            )

            reduced_summaries.append(reduced)

        partial_summaries = reduced_summaries

    # Final summary
    combined_summary = "\n\n".join(partial_summaries)

    final_summary = generate_summary(
        combined_summary,
        instruction=(
            "Create a well-organized final summary of the entire "
            "document. Include its main purpose, important topics, "
            "key findings, and conclusions where available."
        )
    )

    return final_summary