
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader


def load_pdf(pdf_path: str):
    """
    Load a PDF document and extract its text page by page.
    """

    file_path = Path(pdf_path)

    # Check whether the PDF exists
    if not file_path.exists():
        raise FileNotFoundError(f"PDF not found: {file_path}")

    # Check file extension
    if file_path.suffix.lower() != ".pdf":
        raise ValueError("The provided file must be a PDF.")

    try:
        loader = PyPDFLoader(str(file_path))
        documents = loader.load()

        if not documents:
            raise ValueError("No content extracted from PDF.")

        # Check whether extracted text is empty
        if not any(doc.page_content.strip() for doc in documents):
            raise ValueError("PDF contains no extractable text.")

        return documents

    except Exception as e:
        raise RuntimeError(f"Error loading PDF: {e}") from e


if __name__ == "__main__":

    project_root = Path(__file__).resolve().parent.parent
    pdf_folder = project_root / "data" / "raw"

    pdf_files = list(pdf_folder.glob("*.pdf"))

    if len(pdf_files) != 1:
        raise RuntimeError(
            f"Expected exactly one PDF in {pdf_folder}, "
            f"but found {len(pdf_files)}."
        )

    docs = load_pdf(str(pdf_files[0]))

    print("PDF loaded successfully!")
    print("Total pages:", len(docs))

    print("\nFirst page content:")
    print(docs[0].page_content[:1000])

    print("\nMetadata:")
    print(docs[0].metadata)
