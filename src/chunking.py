
from langchain_text_splitters import RecursiveCharacterTextSplitter


def split_documents(documents):
    """
    Split extracted PDF documents into fixed-size chunks.
    """

    if not documents:
        raise ValueError("No documents provided for chunking.")

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        add_start_index=True
    )

    chunks = text_splitter.split_documents(documents)

    if not chunks:
        raise ValueError("No chunks generated from documents.")

    # Add a unique chunk ID
    for index, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = index

    return chunks


if __name__ == "__main__":

    from src.ingestion import load_pdf
    from pathlib import Path

    project_root = Path(__file__).resolve().parent.parent
    pdf_folder = project_root / "data" / "raw"

    pdf_files = list(pdf_folder.glob("*.pdf"))

    if len(pdf_files) != 1:
        raise RuntimeError("Expected exactly one PDF in data/raw.")

    documents = load_pdf(str(pdf_files[0]))

    chunks = split_documents(documents)

    print("Chunking completed successfully!")
    print("Total original pages:", len(documents))
    print("Total chunks generated:", len(chunks))

    print("\nFirst chunk:")
    print(chunks[0].page_content)

    print("\nFirst chunk metadata:")
    print(chunks[0].metadata)

    print("\nFirst chunk length:")
    print(len(chunks[0].page_content))
