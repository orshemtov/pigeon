"""Document parsing and chunking utilities using LangChain text splitters."""

from pathlib import Path

import pymupdf
from bs4 import BeautifulSoup
from langchain_text_splitters import RecursiveCharacterTextSplitter

from pigeon.config import settings


def load_pdf(file_path: Path) -> str:
    """
    Extract text from a PDF file using PyMuPDF.

    Falls back to OCR (via Tesseract) for scanned PDFs without a text layer.

    Args:
        file_path: Path to the PDF file

    Returns:
        Extracted text content
    """
    doc = pymupdf.open(file_path)
    text_parts = []

    # First pass: try regular text extraction
    for page in doc:
        text = page.get_text()
        if text.strip():
            text_parts.append(text)

    # If no text found, try OCR
    if not text_parts:
        for page in doc:
            # Use Tesseract OCR via PyMuPDF
            text = page.get_textpage_ocr(flags=0, full=True).extractText()
            if text.strip():
                text_parts.append(text)

    doc.close()
    return "\n\n".join(text_parts)


def load_html(file_path: Path) -> str:
    """
    Extract text from an HTML file.

    Args:
        file_path: Path to the HTML file

    Returns:
        Extracted text content
    """
    with open(file_path, encoding="utf-8") as f:
        soup = BeautifulSoup(f, "lxml")

    # Remove script and style elements
    for script in soup(["script", "style"]):
        script.decompose()

    # Get text
    text = soup.get_text()

    # Clean up whitespace
    lines = (line.strip() for line in text.splitlines())
    chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
    text = "\n".join(chunk for chunk in chunks if chunk)

    return text


def load_text(file_path: Path) -> str:
    """
    Load text from a plain text file.

    Args:
        file_path: Path to the text file

    Returns:
        File content
    """
    with open(file_path, encoding="utf-8") as f:
        return f.read()


def load_document(file_path: Path) -> tuple[str, str]:
    """
    Load a document and detect its type.

    Args:
        file_path: Path to the document

    Returns:
        Tuple of (content, file_type)

    Raises:
        ValueError: If file type is not supported
    """
    suffix = file_path.suffix.lower()

    if suffix == ".pdf":
        return load_pdf(file_path), "pdf"
    elif suffix in {".html", ".htm"}:
        return load_html(file_path), "html"
    elif suffix == ".txt":
        return load_text(file_path), "txt"
    else:
        raise ValueError(f"Unsupported file type: {suffix}")


def chunk_text(text: str, chunk_size: int | None = None, overlap: int | None = None) -> list[str]:
    """
    Split text into overlapping chunks using LangChain's RecursiveCharacterTextSplitter.

    Args:
        text: The text to chunk
        chunk_size: Maximum size of each chunk (uses settings default if None)
        overlap: Overlap between chunks (uses settings default if None)

    Returns:
        List of text chunks
    """
    if chunk_size is None:
        chunk_size = settings.chunk_size
    if overlap is None:
        overlap = settings.chunk_overlap

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )

    chunks = splitter.split_text(text)

    # Filter out empty or whitespace-only chunks
    return [chunk.strip() for chunk in chunks if chunk.strip()]
