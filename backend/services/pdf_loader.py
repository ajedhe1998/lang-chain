from pypdf import PdfReader


def extract_text_from_pdf(file_path: str) -> str:
    try:
        reader = PdfReader(file_path)
    except Exception as exc:
        raise ValueError("The uploaded file could not be read as a PDF.") from exc

    pages_text = []
    for page in reader.pages:
        text = page.extract_text() or ""
        if text.strip():
            pages_text.append(text)

    return "\n\n".join(pages_text)
