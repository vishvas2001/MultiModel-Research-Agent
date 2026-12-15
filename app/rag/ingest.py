from io import BytesIO

from pypdf import PdfReader


class InvalidPDF(ValueError):
    """Safe validation error for the upload endpoint."""


def pdf_chunks(data, name):
    try:
        reader = PdfReader(BytesIO(data))
        chunks = []
        for page, sheet in enumerate(reader.pages, start=1):
            text = " ".join((sheet.extract_text() or "").split())
            for start in range(0, len(text), 450):
                chunks.append(
                    {
                        "text": text[start : start + 500],
                        "source": name,
                        "page": page,
                        "title": name,
                    }
                )
                if start + 500 >= len(text):
                    break
    except Exception as exc:
        raise InvalidPDF("The PDF could not be read.") from exc
    if not chunks:
        raise InvalidPDF("The PDF has no extractable text.")
    return chunks
