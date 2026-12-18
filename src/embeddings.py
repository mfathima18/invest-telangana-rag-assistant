
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS


def create_embeddings():
    """
    Initialize the Gemini embedding model.
    """

    project_root = Path(__file__).resolve().parent.parent
    load_dotenv(project_root / ".env")

    if not os.getenv("GOOGLE_API_KEY"):
        raise ValueError("GOOGLE_API_KEY not found in .env file.")

    embeddings = GoogleGenerativeAIEmbeddings(
        model="gemini-embedding-2-preview"
    )

    return embeddings


def create_vectorstore(chunks, embeddings):
    """
    Convert document chunks into embeddings
    and store them in FAISS.
    """

    if not chunks:
        raise ValueError("No chunks provided.")

    try:
        vectorstore = FAISS.from_documents(
            documents=chunks,
            embedding=embeddings
        )

        return vectorstore

    except Exception as e:
        raise RuntimeError(
            f"Error creating FAISS vectorstore: {e}"
        ) from e


def save_vectorstore(vectorstore, save_path):
    """
    Save FAISS index to the local project folder.
    """

    save_path = Path(save_path)

    try:
        vectorstore.save_local(str(save_path))
        print(f"Vectorstore saved successfully at: {save_path}")

    except Exception as e:
        raise RuntimeError(
            f"Error saving vectorstore: {e}"
        ) from e


if __name__ == "__main__":

    from src.ingestion import load_pdf
    from src.chunking import split_documents

    project_root = Path(__file__).resolve().parent.parent

    pdf_folder = project_root / "data" / "raw"
    vectorstore_path = project_root / "vectorstore"

    pdf_files = list(pdf_folder.glob("*.pdf"))

    if len(pdf_files) != 1:
        raise RuntimeError(
            "Expected exactly one PDF in data/raw."
        )

    # Step 1: Load PDF
    documents = load_pdf(str(pdf_files[0]))
    print("PDF loaded:", len(documents), "pages")

    # Step 2: Create chunks
    chunks = split_documents(documents)
    print("Total chunks:", len(chunks))

    # Step 3: Initialize embeddings
    embeddings = create_embeddings()
    print("Gemini embedding model initialized.")

    # Step 4: Create FAISS vectorstore
    vectorstore = create_vectorstore(chunks, embeddings)
    print("FAISS vectorstore created.")

    # Step 5: Save vectorstore
    save_vectorstore(vectorstore, vectorstore_path)

    print("Embedding pipeline completed successfully!")
