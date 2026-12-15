from io import BytesIO

import pytest
from pypdf import PdfReader, PdfWriter

from app.rag.vectorstore import Index
from eval.offline import LexicalEncoder
from eval.run import PDF


@pytest.fixture
def index(tmp_path):
    return Index(tmp_path, LexicalEncoder(), "test-hash")


@pytest.fixture
def page_bytes():
    def make(number):
        writer = PdfWriter()
        writer.add_page(PdfReader(PDF).pages[number - 1])
        stream = BytesIO()
        writer.write(stream)
        return stream.getvalue()

    return make
