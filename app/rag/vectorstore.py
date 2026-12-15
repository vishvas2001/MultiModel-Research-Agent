import hashlib
import json
import os
import tempfile
from pathlib import Path
from threading import RLock

import faiss
import numpy as np
from filelock import FileLock

from app.rag.ingest import InvalidPDF, pdf_chunks


class Index:
    """One atomic snapshot contains the vectors and their matching page metadata."""

    def __init__(self, root, embedder, model):
        self.root = Path(root)
        self.embedder = embedder
        self.model = model
        self.path = self.root / "research-index.npz"
        self.guard = RLock()
        self.stamp = None
        self.docs = []
        self.hashes = set()
        self.search_index = None
        self.vectors = None

    def _load(self):
        stat = self.path.stat()
        stamp = (stat.st_ino, stat.st_mtime_ns, stat.st_size)
        if self.stamp == stamp:
            return
        with np.load(self.path, allow_pickle=False) as archive:
            if str(archive["model"]) != self.model:
                raise RuntimeError(
                    "Embedding model changed. Use a separate RESEARCH_DATA directory."
                )
            docs = json.loads(str(archive["docs"]))
            hashes = set(json.loads(str(archive["hashes"])))
            vectors = archive["vectors"]
        index = faiss.IndexFlatL2(vectors.shape[1])
        index.add(vectors)
        self.docs, self.hashes, self.vectors, self.search_index = (
            docs,
            hashes,
            vectors,
            index,
        )
        self.stamp = stamp

    def _save(self, docs, hashes, vectors):
        with tempfile.NamedTemporaryFile(dir=self.root, delete=False) as tmp:
            name = tmp.name
        try:
            with open(name, "wb") as output:
                np.savez(
                    output,
                    model=self.model,
                    docs=json.dumps(docs),
                    hashes=json.dumps(sorted(hashes)),
                    vectors=vectors,
                )
            os.replace(name, self.path)
        finally:
            Path(name).unlink(missing_ok=True)
        self.stamp = None
        self._load()

    def _append(self, documents):
        docs = []
        hashes = self.hashes.copy()
        for name, data in documents:
            digest = hashlib.sha256(data).hexdigest()
            if digest in hashes:
                continue
            if any(doc["source"] == name for doc in self.docs + docs):
                raise InvalidPDF("A different PDF already uses this filename.")
            docs.extend(pdf_chunks(data, name))
            hashes.add(digest)
        if not docs:
            return 0
        vectors = np.asarray(
            self.embedder.embed_documents([d["text"] for d in docs]), dtype="float32"
        )
        self._normalize(vectors, len(docs))
        if self.vectors is not None:
            vectors = np.concatenate([self.vectors, vectors])
        self._save(self.docs + docs, hashes, vectors)
        return len(docs)

    def _normalize(self, vectors, count):
        if (
            vectors.ndim != 2
            or len(vectors) != count
            or not vectors.shape[1]
            or (self.vectors is not None and vectors.shape[1] != self.vectors.shape[1])
            or not np.isfinite(vectors).all()
        ):
            raise RuntimeError("Invalid embedding response.")
        faiss.normalize_L2(vectors)

    def _refresh(self):
        if self.path.exists():
            self._load()
        else:
            self.stamp = self.search_index = self.vectors = None
            self.docs = []
            self.hashes = set()
            # Rebuild legacy installations from source PDFs without loading a pickle.
            pdfs = sorted((self.root / "pdfs").glob("*.pdf"))
            self._append((p.name, p.read_bytes()) for p in pdfs)

    def upload(self, name, data):
        self.root.mkdir(parents=True, exist_ok=True)
        with self.guard, FileLock(str(self.path) + ".lock"):
            self._refresh()
            return self._append([(name, data)])

    def search(self, query, k=3):
        self.root.mkdir(parents=True, exist_ok=True)
        with self.guard, FileLock(str(self.path) + ".lock"):
            self._refresh()
            if self.search_index is None:
                return [], []
            vector = np.asarray([self.embedder.embed_query(query)], dtype="float32")
            self._normalize(vector, 1)
            if not vector.any():
                return [], []
            scores, ids = self.search_index.search(vector, min(k, len(self.docs)))
            return [self.docs[i] for i in ids[0]], scores[0].tolist()
