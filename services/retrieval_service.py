import json
import os
import pickle
import re

import faiss
import numpy as np
from rank_bm25 import BM25Okapi


K1 = 1.5
B = 0.75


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


def query_to_vector(query_text, w2v_model):
    clean_query = clean_for_word2vec(query_text)
    tokens = clean_query.split()

    vectors = []
    for word in tokens:
        if word in w2v_model.wv:
            vectors.append(w2v_model.wv[word])

    if len(vectors) == 0:
        return None

    return np.mean(vectors, axis=0)


class RetrievalService:
    def __init__(self, project_path):
        self.project_path = project_path
        self.models_path = os.path.join(project_path, "models")
        self.data_path = os.path.join(project_path, "data", "train_subset")

        self.w2v_model = None
        self.doc_embeddings = None
        self.embedding_doc_ids = []
        self.faiss_index = None

        self._load_data()
        self._load_models()

    def _load_data(self):
        docs_file = os.path.join(self.data_path, "train_docs_subset.json")
        with open(docs_file, "r", encoding="utf-8") as f:
            self.raw_docs = json.load(f)

    def _load_models(self):
        bm25_model_path = os.path.join(self.models_path, "bm25_model.pkl")
        bm25_doc_ids_path = os.path.join(self.models_path, "bm25_doc_ids.pkl")
        doc_embeddings_path = os.path.join(self.models_path, "doc_embeddings.npy")
        embedding_doc_ids_path = os.path.join(self.models_path, "embedding_doc_ids.pkl")
        word2vec_path = os.path.join(self.models_path, "word2vec_model.model")
        faiss_path = os.path.join(self.models_path, "faiss_index.bin")

        if os.path.exists(bm25_model_path) and os.path.exists(bm25_doc_ids_path):
            with open(bm25_model_path, "rb") as f:
                self.bm25_model = pickle.load(f)
            with open(bm25_doc_ids_path, "rb") as f:
                self.bm25_doc_ids = pickle.load(f)
        else:
            self._build_bm25()

        if os.path.exists(doc_embeddings_path) and os.path.exists(embedding_doc_ids_path):
            self.doc_embeddings = np.load(doc_embeddings_path)
            with open(embedding_doc_ids_path, "rb") as f:
                self.embedding_doc_ids = pickle.load(f)

        if os.path.exists(word2vec_path):
            from gensim.models import Word2Vec
            self.w2v_model = Word2Vec.load(word2vec_path)

        if os.path.exists(faiss_path):
            self.faiss_index = faiss.read_index(faiss_path)

    def _build_bm25(self):
        self.bm25_doc_ids = list(self.raw_docs.keys())
        doc_texts = []

        for doc_id in self.bm25_doc_ids:
            item = self.raw_docs[doc_id]
            text = item.get("text", "")
            title = item.get("title", "")
            full_text = (title + " " + text).strip()
            doc_texts.append(full_text)

        tokenized_docs = [text.split() for text in doc_texts]
        self.bm25_model = BM25Okapi(tokenized_docs, k1=K1, b=B)

    def get_document(self, doc_id):
        return self.raw_docs.get(str(doc_id), "DOCUMENT NOT FOUND")

    def encode_query(self, query):
        if self.w2v_model is None:
            return None
        return query_to_vector(query, self.w2v_model)

    def search_bm25(self, query, top_k=10):
        scores = self.bm25_model.get_scores(query.split())
        ranked = np.argsort(scores)[::-1][:top_k]

        results = []
        for i in ranked:
            doc_id = self.bm25_doc_ids[i]
            results.append({
                "doc_id": str(doc_id),
                "score": float(scores[i]),
                "document": self.get_document(doc_id),
            })

        return results

    def search_embedding(self, query_embedding, top_k=10):
        if self.doc_embeddings is None or query_embedding is None:
            return []

        sims = np.dot(self.doc_embeddings, query_embedding)
        ranked = np.argsort(sims)[::-1][:top_k]

        results = []
        for i in ranked:
            doc_id = self.embedding_doc_ids[i]
            results.append({
                "doc_id": str(doc_id),
                "score": float(sims[i]),
                "document": self.get_document(doc_id),
            })

        return results

    def search_faiss(self, query_embedding, top_k=10):
        if self.faiss_index is None or query_embedding is None:
            return []

        q = np.array([query_embedding]).astype("float32")
        scores, indices = self.faiss_index.search(q, top_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue

            doc_id = self.embedding_doc_ids[idx]
            results.append({
                "doc_id": str(doc_id),
                "score": float(score),
                "document": self.get_document(doc_id),
            })

        return results

    def search(self, query, model="bm25", query_embedding=None, top_k=10, use_faiss=False):
        if model == "bm25":
            return self.search_bm25(query, top_k)

        if model == "embedding":
            if use_faiss:
                return self.search_faiss(query_embedding, top_k)
            return self.search_embedding(query_embedding, top_k)

        return self.search_bm25(query, top_k)