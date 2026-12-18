
from pathlib import Path

from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS


def create_bm25_retriever(chunks, k=5):
    """
    Create a BM25 keyword-based retriever.
    """

    if not chunks:
        raise ValueError("No chunks provided for BM25.")

    retriever = BM25Retriever.from_documents(
        documents=chunks,
        k=k
    )

    return retriever


def create_dense_retriever(vectorstore, k=5):
    """
    Create a FAISS dense retriever.
    """

    if vectorstore is None:
        raise ValueError("FAISS vectorstore is missing.")

    retriever = vectorstore.as_retriever(
        search_kwargs={"k": k}
    )

    return retriever


def reciprocal_rank_fusion(
    result_lists,
    weights=None,
    c=60,
    top_k=5
):
    """
    Combine multiple retrieval result lists using RRF.
    """

    if not result_lists:
        return []

    if weights is None:
        weights = [1.0 / len(result_lists)] * len(result_lists)

    if len(weights) != len(result_lists):
        raise ValueError("Weights must match the number of retrievers.")

    scores = {}
    documents = {}

    for results, weight in zip(result_lists, weights):

        for rank, doc in enumerate(results, start=1):

            # Use page content to identify duplicate documents
            doc_id = doc.page_content

            if doc_id not in scores:
                scores[doc_id] = 0.0
                documents[doc_id] = doc

            scores[doc_id] += weight / (c + rank)

    ranked_ids = sorted(
        scores,
        key=scores.get,
        reverse=True
    )

    return [
        (documents[doc_id], scores[doc_id])
        for doc_id in ranked_ids[:top_k]
    ]


def hybrid_search(
    query,
    dense_retriever,
    bm25_retriever,
    top_k=5
):
    """
    Perform dense + sparse retrieval and combine results.
    """

    if not query or not query.strip():
        raise ValueError("Search query cannot be empty.")

    try:
        dense_results = dense_retriever.invoke(query)
        bm25_results = bm25_retriever.invoke(query)

        final_results = reciprocal_rank_fusion(
            result_lists=[
                dense_results,
                bm25_results
            ],
            weights=[0.5, 0.5],
            c=60,
            top_k=top_k
        )

        return final_results

    except Exception as e:
        raise RuntimeError(
            f"Hybrid retrieval failed: {e}"
        ) from e


if __name__ == "__main__":

    from src.ingestion import load_pdf
    from src.chunking import split_documents
    from src.embeddings import create_embeddings

    project_root = Path(__file__).resolve().parent.parent

    pdf_folder = project_root / "data" / "raw"
    vectorstore_path = project_root / "vectorstore"

    pdf_files = list(pdf_folder.glob("*.pdf"))

    if len(pdf_files) != 1:
        raise RuntimeError("Expected exactly one PDF in data/raw.")

    # Step 1: Load and chunk the PDF
    documents = load_pdf(str(pdf_files[0]))
    chunks = split_documents(documents)

    print("Total chunks:", len(chunks))

    # Step 2: Initialize the embedding model
    embeddings = create_embeddings()

    # Step 3: Load the existing FAISS database
    if not (vectorstore_path / "index.faiss").exists():
        raise FileNotFoundError("FAISS index not found. Run embeddings.py first.")

    if not (vectorstore_path / "index.pkl").exists():
        raise FileNotFoundError("FAISS metadata file not found.")

    vectorstore = FAISS.load_local(
        str(vectorstore_path),
        embeddings,
        allow_dangerous_deserialization=True
    )

    print("FAISS database loaded.")

    # Step 4: Create both retrievers
    dense_retriever = create_dense_retriever(
        vectorstore,
        k=5
    )

    bm25_retriever = create_bm25_retriever(
        chunks,
        k=5
    )

    print("Dense and BM25 retrievers created.")

    # Step 5: Ask a test question
    query = input("\nEnter your question: ")

    results = hybrid_search(
        query,
        dense_retriever,
        bm25_retriever,
        top_k=5
    )

    # Step 6: Display results
    print("\nHYBRID RETRIEVAL RESULTS")

    for rank, (doc, score) in enumerate(results, start=1):

        print(f"\nResult {rank}")
        print("RRF Score:", round(score, 5))
        print("Page:", doc.metadata.get("page"))
        print("Chunk ID:", doc.metadata.get("chunk_id"))
        print("Content:", doc.page_content[:500])
