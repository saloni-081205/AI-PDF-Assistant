
from utils.rag_pipeline import ask_question

from utils.vector_store import search_similar_chunks

print("===== HYBRID SEARCH TEST =====")

while True:
    question = input("\nEnter question (type exit to stop): ")

    if question.lower().strip() == "exit":
        break

    results = search_similar_chunks(question, top_k=6)

    if not results:
        print("No relevant chunks found.")
        continue

    for i, chunk in enumerate(results, start=1):
        print(f"\n--- Result {i} ---")
        print("Page:", chunk["page"])
        print("RRF Score:", round(chunk["score"], 5))
        print("Text:", chunk["text"][:500])


    print("===== AI PDF ASSISTANT =====")

    question = input("\nAsk a question (type exit to stop): ")

    if question.lower().strip() == "exit":
        print("Thank you for using AI PDF Assistant!")
        break

    try:

        result = ask_question(question)

        print("\nAI ANSWER:")
        print(result["answer"])

        print("\nSOURCE PAGES:")
        print(result["sources"])

    except Exception as error:
        print("Error:", error)