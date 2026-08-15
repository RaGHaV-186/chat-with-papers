from pypdf import PdfReader


def load_pdf(path: str) -> str:
    reader = PdfReader(path)
    pieces = []
    for page in reader.pages:
        text = page.extract_text()
        pieces.append(text)
    return "\n".join(pieces)


def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    stride = chunk_size - overlap
    chunks = []
    start = 0
    while start < len(text):
        chunk = text[start : start + chunk_size]
        chunks.append(chunk)
        start = start + stride
    return chunks