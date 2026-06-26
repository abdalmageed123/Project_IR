import os
import pickle
import json
import numpy as np
from scipy.sparse import load_npz


class TFIDFService:

    def __init__(self, project_path):
        self.project_path = project_path
        self.models_path = os.path.join(project_path, "models")
        self.data_path = os.path.join(project_path, "data", "train_subset")

        self._load_data()
        self._load_models()

    def _load_data(self):
        with open(os.path.join(self.data_path, "train_docs_subset.json"), "r", encoding="utf-8") as f:
            self.raw_docs = json.load(f)

    def _load_models(self):
        with open(os.path.join(self.models_path, "tfidf_vectorizer_full.pkl"), "rb") as f:
            self.vectorizer = pickle.load(f)

        self.matrix = load_npz(os.path.join(self.models_path, "tfidf_matrix_docs_full.npz"))

        with open(os.path.join(self.models_path, "tfidf_doc_ids_full.pkl"), "rb") as f:
            self.doc_ids = pickle.load(f)

    def get_document(self, doc_id):
        return self.raw_docs.get(str(doc_id), "DOCUMENT NOT FOUND")

    def search(self, query, top_k=10):
        q_vec = self.vectorizer.transform([query])
        scores = (self.matrix @ q_vec.T).toarray().ravel()

        ranked = np.argsort(scores)[::-1][:top_k]

        results = []
        for i in ranked:
            doc_id = self.doc_ids[i]
            results.append({
                "doc_id": str(doc_id),
                "score": float(scores[i]),
                "document": self.get_document(doc_id)
            })

        return results