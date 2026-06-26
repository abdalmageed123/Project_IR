
import numpy as np

class TFIDFModel:
    def __init__(self, vectorizer, doc_vectors, doc_ids):
        self.vectorizer = vectorizer
        self.doc_vectors = doc_vectors
        self.doc_ids = doc_ids

    def get_vector(self, text):
        return self.vectorizer.transform([text])
