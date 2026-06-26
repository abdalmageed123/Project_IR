import json
import math
import os

import numpy as np


class EvaluationService:

    def __init__(self, project_path):
        self.project_path = project_path
        self.qrels_path = os.path.join(project_path, "data", "test_subset")
        self._load_data()

    def _load_data(self):
        qrels_file = os.path.join(self.qrels_path, "test_qrels.json")
        with open(qrels_file, "r", encoding="utf-8") as f:
            self.qrels = json.load(f)

    @staticmethod
    def get_relevant_docs(qrel_docs):
        return {
            str(doc_id): int(rel)
            for doc_id, rel in qrel_docs.items()
            if int(rel) > 0
        }

    @staticmethod
    def get_doc_ids(results_list):
        doc_ids = []

        for item in results_list:
            if isinstance(item, dict):
                doc_ids.append(str(item["doc_id"]))
            else:
                doc_ids.append(str(item))

        return doc_ids

    def precision_at_k(self, retrieved, relevant, k=10):
        top_k = retrieved[:k]

        if len(top_k) == 0:
            return 0.0

        hits = sum(1 for doc_id in top_k if doc_id in relevant)
        return hits / k

    def recall(self, retrieved, relevant):
        if len(relevant) == 0:
            return 0.0

        hits = sum(1 for doc_id in retrieved if doc_id in relevant)
        return hits / len(relevant)

    def average_precision(self, retrieved, relevant):
        if len(relevant) == 0:
            return 0.0

        hits = 0
        precision_sum = 0.0

        for rank, doc_id in enumerate(retrieved, start=1):
            if doc_id in relevant:
                hits += 1
                precision_sum += hits / rank

        return precision_sum / len(relevant)

    def ndcg(self, retrieved, relevant, k=10):
        dcg = 0.0

        for rank, doc_id in enumerate(retrieved[:k], start=1):
            rel = relevant.get(doc_id, 0)
            dcg += (2 ** rel - 1) / math.log2(rank + 1)

        ideal_rels = sorted(relevant.values(), reverse=True)

        idcg = 0.0
        for rank, rel in enumerate(ideal_rels[:k], start=1):
            idcg += (2 ** rel - 1) / math.log2(rank + 1)

        if idcg == 0:
            return 0.0

        return dcg / idcg

    def evaluate(self, results_dict):
        precision_scores = []
        recall_scores = []
        map_scores = []
        ndcg_scores = []

        for qid, qrel_docs in self.qrels.items():
            if qid not in results_dict:
                continue

            relevant = self.get_relevant_docs(qrel_docs)
            retrieved = self.get_doc_ids(results_dict[qid])

            precision_scores.append(self.precision_at_k(retrieved, relevant))
            recall_scores.append(self.recall(retrieved, relevant))
            map_scores.append(self.average_precision(retrieved, relevant))
            ndcg_scores.append(self.ndcg(retrieved, relevant))

        if not precision_scores:
            return {
                "evaluated_queries": 0,
                "Precision@10": 0.0,
                "Recall": 0.0,
                "MAP": 0.0,
                "nDCG": 0.0,
            }

        return {
            "evaluated_queries": len(precision_scores),
            "Precision@10": float(np.mean(precision_scores)),
            "Recall": float(np.mean(recall_scores)),
            "MAP": float(np.mean(map_scores)),
            "nDCG": float(np.mean(ndcg_scores)),
        }

    def evaluate_from_files(self, result_files):
        evaluation_results = {}

        for model_name, path in result_files.items():
            with open(path, "r", encoding="utf-8") as f:
                results = json.load(f)

            evaluation_results[model_name] = self.evaluate(results)

        return evaluation_results
