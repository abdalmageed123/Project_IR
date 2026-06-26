
import json
import os

class DatasetLoader:

    def __init__(self, base_path="."):
        self.base_path = base_path

    def load_docs(self):
        path = os.path.join(self.base_path, "dataset1_docs_clean.json")
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    def load_queries(self):
        path = os.path.join(self.base_path, "dataset1_queries_clean.json")
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    def load_qrels(self):
        path = os.path.join(self.base_path, "dataset1_qrels.json")
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
