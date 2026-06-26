import os
import re

import numpy as np


def clean_for_word2vec(text):
    text = text.lower()
    text = text.replace("â\x80\x99", "'")
    text = text.replace("â\x80\x9c", '"')
    text = text.replace("â\x80\x9d", '"')
    text = text.replace("â\x80\x93", "-")
    text = text.replace("â\x80\x94", "-")
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


class EmbeddingService:

    def __init__(self, project_path):
        self.project_path = project_path
        self.models_path = os.path.join(project_path, "models")
        self.w2v_model = None
        self.doc_embeddings = None
        self.doc_ids = []

        self._load_models()

    def _load_models(self):
        word2vec_path = os.path.join(self.models_path, "word2vec_model.model")
        doc_embeddings_path = os.path.join(self.models_path, "doc_embeddings.npy")
        embedding_doc_ids_path = os.path.join(
            self.models_path, "embedding_doc_ids.pkl"
        )

        if os.path.exists(word2vec_path):
            try:
                from gensim.models import Word2Vec

                self.w2v_model = Word2Vec.load(word2vec_path)
            except ImportError:
                self.w2v_model = None

        if os.path.exists(doc_embeddings_path):
            self.doc_embeddings = np.load(doc_embeddings_path)

        if os.path.exists(embedding_doc_ids_path):
            import pickle

            with open(embedding_doc_ids_path, "rb") as f:
                self.doc_ids = pickle.load(f)

    def encode(self, query):
        if self.w2v_model is None:
            return None

        clean_query = clean_for_word2vec(query)
        tokens = clean_query.split()

        vectors = []
        for word in tokens:
            if word in self.w2v_model.wv:
                vectors.append(self.w2v_model.wv[word])

        if len(vectors) == 0:
            return None

        return np.mean(vectors, axis=0)

    def search(self, query_embedding, top_k=10):
        if self.doc_embeddings is None or query_embedding is None:
            return []

        sims = np.dot(self.doc_embeddings, query_embedding)
        ranked = np.argsort(sims)[::-1][:top_k]

        return [
            {"doc_id": str(self.doc_ids[i]), "score": float(sims[i])}
            for i in ranked
        ]
