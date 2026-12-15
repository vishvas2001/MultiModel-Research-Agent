from sklearn.feature_extraction.text import HashingVectorizer


class LexicalEncoder:
    def __init__(self):
        self.encoder = HashingVectorizer(
            n_features=4096, alternate_sign=False, stop_words="english", norm="l2"
        )

    def embed_documents(self, texts):
        return self.encoder.transform(texts).toarray().tolist()

    def embed_query(self, query):
        return self.embed_documents([query])[0]
