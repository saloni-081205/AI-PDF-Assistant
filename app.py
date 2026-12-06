
import os
import tempfile
import streamlit as st

from utils.pdf_processor import extract_text_from_pdf
from utils.text_chunker import create_chunks
from utils.vector_store import build_vector_store

from utils.rag_pipeline import (
    ask_question,
    ask_multiple_documents,
    summarize_document
)


# =====================================
# 1. PAGE CONFIGURATION
# =====================================

st.set_page_config(
    page_title="AI PDF Assistant",
    page_icon="📚",
    layout="wide"
)

st.title("📚 AI PDF Assistant")

st.write(
    "Upload your PDF documents and ask questions "
    "using AI-powered document search."
)


# =====================================
# 2. SESSION STATE
# =====================================

if "documents" not in st.session_state:
    st.session_state.documents = {}

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "selected_documents" not in st.session_state:
    st.session_state.selected_documents = []


# =====================================
# 3. SIDEBAR - PDF UPLOAD
# =====================================

with st.sidebar:

    st.header("📄 Upload Documents")

    uploaded_files = st.file_uploader(
        "Choose PDF files",
        type=["pdf"],
        accept_multiple_files=True
    )

    if uploaded_files:

        for uploaded_file in uploaded_files:

            name = uploaded_file.name

            # Avoid processing the same filename again
            if name in st.session_state.documents:
                continue

            try:

                with st.spinner(f"Processing {name}..."):

                    document_folder = tempfile.mkdtemp(
                        prefix="pdf_document_"
                    )

                    pdf_path = os.path.join(
                        document_folder,
                        name
                    )

                    with open(pdf_path, "wb") as file:
                        file.write(uploaded_file.getvalue())

                    pages = extract_text_from_pdf(pdf_path)

                    chunks = create_chunks(
                        pages,
                        chunk_size=250,
                        overlap=40
                    )

                    db_path = os.path.join(
                        document_folder,
                        "vector_db"
                    )

                    build_vector_store(
                        chunks,
                        db_path=db_path
                    )

                    st.session_state.documents[name] = {
                        "db_path": db_path,
                        "pages": len(pages),
                        "chunks": len(chunks)
                    }

                    st.success(f"{name} processed!")

            except Exception as error:
                st.error(f"Could not process {name}: {error}")

    st.divider()

    st.header("Your Documents")

    if st.session_state.documents:

        for name, details in st.session_state.documents.items():

            st.write(f"📄 **{name}**")
            st.caption(
                f"{details['pages']} pages | "
                f"{details['chunks']} chunks"
            )

    else:
        st.info("Upload a PDF to get started.")

    if st.button("Clear Chat", use_container_width=True):

        st.session_state.chat_history = []

        st.rerun()

    if st.button("Clear Documents", use_container_width=True):

        st.session_state.documents = {}
        st.session_state.chat_history = []

        st.rerun()


# =====================================
# 4. DOCUMENT SELECTION
# =====================================

document_names = list(
    st.session_state.documents.keys()
)

if not document_names:

    st.info("Upload one or more PDF files from the sidebar.")

    st.stop()


st.subheader("Select Documents")

selected_documents = st.multiselect(
    "Choose which documents the assistant should search",
    options=document_names,
    default=document_names
)

st.session_state.selected_documents = selected_documents


# =====================================
# 5. DOCUMENT SUMMARY
# =====================================

st.subheader("Document Summarization")

if st.button("Summarize Selected Documents"):

    if not selected_documents:

        st.warning("Please select at least one document.")

    else:

        for name in selected_documents:

            db_path = st.session_state.documents[name]["db_path"]

            with st.spinner(f"Summarizing {name}..."):

                try:

                    summary = summarize_document(db_path)

                    st.markdown(f"### {name}")
                    st.markdown(summary)

                except Exception as error:

                    st.error(
                        f"Summary failed for {name}: {error}"
                    )


# =====================================
# 6. DISPLAY CHAT HISTORY
# =====================================

st.divider()

st.subheader("💬 Ask Your Documents")

for message in st.session_state.chat_history:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message.get("sources"):

            st.caption("Sources:")

            for source in message["sources"]:
                st.write(
                    f"📄 {source['document']} — "
                    f"Pages {source['pages']}"
                )


# =====================================
# 7. CHAT INPUT
# =====================================

question = st.chat_input(
    "Ask anything about your uploaded documents..."
)

if question:

    if not selected_documents:

        st.warning("Please select at least one document.")

    else:

        # Display user question
        st.session_state.chat_history.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.markdown(question)

        # Prepare selected document databases
        document_databases = {
            name: st.session_state.documents[name]["db_path"]
            for name in selected_documents
        }

        # Previous conversation, excluding current question
        previous_history = st.session_state.chat_history[:-1]

        try:

            with st.chat_message("assistant"):

                with st.spinner("Searching your documents..."):

                    result = ask_multiple_documents(
                        question,
                        document_databases,
                        conversation_history=previous_history,
                        top_k=6
                    )

                st.markdown(result["answer"])

                if result["sources"]:

                    st.caption("Sources:")

                    for source in result["sources"]:

                        st.write(
                            f"📄 {source['document']} — "
                            f"Pages {source['pages']}"
                        )

                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": result["answer"],
                    "sources": result["sources"]
                })

        except Exception as error:

            error_message = (
                "Sorry, something went wrong while processing "
                "your question. Please try again."
            )

            st.error(error_message)

            st.session_state.chat_history.append({
                "role": "assistant",
                "content": error_message
            })

            # Log detailed errors in the terminal
            print("Chat error:", error)
