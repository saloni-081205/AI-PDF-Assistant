
from utils.pdf_processor import extract_text_from_pdf
from utils.text_chunker import create_chunks
from utils.vector_store import build_vector_store

pdf_path = "ISL_Peoject_Report(v1).pdf"

print("===== PDF PROCESSING TEST =====")

# Step 1: Extract PDF text
pages = extract_text_from_pdf(pdf_path)

print("Pages extracted:", len(pages))

# Step 2: Create structured chunks
chunks = create_chunks(
    pages,
    chunk_size=250,
    overlap=40
)

print("Chunks created:", len(chunks))

# Step 3: Display sample chunks
for chunk in chunks[:5]:

    print("\n------------------------------")
    print("Chunk ID:", chunk["chunk_id"])
    print("Heading:", chunk["heading"])
    print("Pages:", chunk["pages"])
    print("Content:")
    print(chunk["text"][:400])

# Step 4: Build a new vector database
build_vector_store(chunks)

print("\nVector database rebuilt successfully!")
