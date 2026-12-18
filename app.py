
import streamlit as st
from pathlib import Path

from langchain_community.vectorstores import FAISS

from src.ingestion import load_pdf
from src.chunking import split_documents
from src.embeddings import create_embeddings

from src.retrieval import (
    create_dense_retriever,
    create_bm25_retriever,
    hybrid_search
)

from src.generation import (
    create_llm,
    generate_answer
)


# ------------------------------------------------
# Page configuration
# ------------------------------------------------

st.set_page_config(
    page_title="Invest Telangana RAG Assistant",
    page_icon="📊",
    layout="wide"
)

st.title("Invest Telangana Global Summit 2026")
st.subheader("Hybrid RAG Assistant")

st.write(
    "Ask questions about the Invest Telangana "
    "Global Summit 2026 report."
)


# ------------------------------------------------
# Project paths
# ------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent

PDF_FOLDER = PROJECT_ROOT / "data" / "raw"
VECTORSTORE_PATH = PROJECT_ROOT / "vectorstore"


# ------------------------------------------------
# Initialize RAG pipeline
# ------------------------------------------------

@st.cache_resource
def initialize_rag():

    pdf_files = list(PDF_FOLDER.glob("*.pdf"))

    if len(pdf_files) != 1:
        raise RuntimeError(
            "Expected exactly one PDF in data/raw."
        )

    # Load PDF
    documents = load_pdf(str(pdf_files[0]))

    # Create chunks
    chunks = split_documents(documents)

    # Initialize embeddings
    embeddings = create_embeddings()

    # Load FAISS
    index_path = VECTORSTORE_PATH / "index.faiss"
    metadata_path = VECTORSTORE_PATH / "index.pkl"

    if not index_path.exists() or not metadata_path.exists():
        raise FileNotFoundError(
            "FAISS index not found. Run embeddings.py first."
        )

    vectorstore = FAISS.load_local(
        str(VECTORSTORE_PATH),
        embeddings,
        allow_dangerous_deserialization=True
    )

    # Create retrievers
    dense_retriever = create_dense_retriever(
        vectorstore,
        k=5
    )

    bm25_retriever = create_bm25_retriever(
        chunks,
        k=5
    )

    # Initialize Gemini
    llm = create_llm()

    return dense_retriever, bm25_retriever, llm


# ------------------------------------------------
# Load pipeline
# ------------------------------------------------

try:

    with st.spinner("Initializing RAG assistant..."):

        dense, bm25, llm = initialize_rag()

    st.success("RAG assistant is ready!")

except Exception as e:

    st.error(f"Initialization failed: {e}")
    st.stop()


# ------------------------------------------------
# Chat history
# ------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []


# Display previous messages

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message["role"] == "assistant":

            sources = message.get("sources", [])

            if sources:

                with st.expander("View sources"):

                    for source in sources:
                        st.write(
                            f"Page: {source['page'] + 1} | "
                            f"Chunk: {source['chunk_id']}"
                        )


# ------------------------------------------------
# Chat input
# ------------------------------------------------

question = st.chat_input(
    "Ask something about the report..."
)


if question:

    # Display user question
    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    # Generate answer
    with st.chat_message("assistant"):

        with st.spinner("Searching the report..."):

            try:

                # Hybrid retrieval
                results = hybrid_search(
                    question,
                    dense,
                    bm25,
                    top_k=5
                )

                # Gemini generation
                output = generate_answer(
                    question,
                    results,
                    llm
                )

                answer = output["answer"]
                sources = output["sources"]

                st.markdown(answer)

                # Display sources
                with st.expander("View sources"):

                    for source in sources:

                        page = source["page"]

                        if isinstance(page, int):
                            page += 1

                        st.write(
                            f"Page: {page} | "
                            f"Chunk: {source['chunk_id']} | "
                            f"RRF Score: {source['score']}"
                        )

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources
                })

            except Exception as e:

                st.error(f"Error generating answer: {e}")
