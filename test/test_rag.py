from concurrent.futures import ThreadPoolExecutor

import pytest

from app.rag.vectorstore import Index
from eval.offline import LexicalEncoder


def test_warm_reader_sees_committed_upload(index, page_bytes):
    index.upload("travel.pdf", page_bytes(1))
    assert index.search("travel claims")[0][0]["source"] == "travel.pdf"
    writer = Index(index.root, LexicalEncoder(), "test-hash")
    writer.upload("badge.pdf", page_bytes(5))
    first = index.search("contractor badges expire")[0][0]
    assert (first["source"], first["page"]) == ("badge.pdf", 1)


def test_duplicate_and_invalid_upload_leave_index_intact(index, page_bytes):
    data = page_bytes(1)
    assert index.upload("policy.pdf", data) == 1
    assert index.upload("renamed.pdf", data) == 0
    with pytest.raises(ValueError):
        index.upload("broken.pdf", b"not a PDF")
    with pytest.raises(ValueError):
        index.upload("policy.pdf", page_bytes(2))
    assert len(index.search("claims")[0]) == 1


def test_concurrent_duplicate(index, page_bytes):
    data = page_bytes(2)
    stores = [Index(index.root, LexicalEncoder(), "test-hash") for _ in range(2)]
    with ThreadPoolExecutor(2) as pool:
        counts = list(pool.map(lambda s: s.upload("policy.pdf", data), stores))
    assert sorted(counts) == [0, 1]


def test_legacy_pdfs_rebuilt(index, page_bytes):
    folder = index.root / "pdfs"
    folder.mkdir()
    (folder / "original.pdf").write_bytes(page_bytes(4))
    docs, _ = index.search("receipts")
    assert docs[0]["source"] == "original.pdf"


def test_empty_index(index):
    assert index.search("unknown") == ([], [])
