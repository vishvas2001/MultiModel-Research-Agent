"""Deterministic lexical baseline and replay search over the frozen snippet collection."""

import re

from app.rag.lexical import LexicalEncoder


class MiniLMEncoder:
    def __init__(self):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(
            "sentence-transformers/all-MiniLM-L6-v2", device="cpu"
        )

    def embed_documents(self, texts):
        return self.model.encode(texts, normalize_embeddings=True).tolist()

    def embed_query(self, query):
        return self.embed_documents([query])[0]


def rank(query, texts):
    encoder = LexicalEncoder().encoder
    scores = (encoder.transform(texts) @ encoder.transform([query]).T).toarray().ravel()
    return sorted(enumerate(scores), key=lambda item: -item[1])


def replay_search(query, corpus):
    ranking = rank(query, [doc["text"] + " " + doc["title"] for doc in corpus])
    return [corpus[i] for i, score in ranking[:5] if score > 0]


def extract(query, context):
    sentences = []
    owners = []
    for i, doc in enumerate(context, 1):
        for sentence in re.split(r"(?<=[.!?])\s+", doc["text"]):
            sentences.append(sentence)
            owners.append(i)
    best, score = rank(query, sentences)[0]
    if score < 0.25:
        return {}
    return {"answer": sentences[best], "sources": [owners[best]]}
