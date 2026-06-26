
import numpy as np

class TFIDFRetrieval:
    def __init__(self, vectorizer, doc_vectors, doc_ids):
        self.vectorizer = vectorizer
        self.doc_vectors = doc_vectors
        self.doc_ids = doc_ids

    def search(self, query, top_k=10):
        q_vec = self.vectorizer.transform([query])

        scores = (self.doc_vectors @ q_vec.T).toarray().flatten()

        top_idx = np.argsort(scores)[::-1][:top_k]

        return [
            (self.doc_ids[i], float(scores[i]))
            for i in top_idx
        ]
