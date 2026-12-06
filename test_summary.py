
from utils.rag_pipeline import summarize_document

print("===== DOCUMENT SUMMARIZATION TEST =====")

try:
    summary = summarize_document("vector_db")

    print("\nDOCUMENT SUMMARY:\n")
    print(summary)

except Exception as error:
    print("Summarization failed:", error)
