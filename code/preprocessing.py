import json
import os

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(PROJECT_ROOT, "data")

def load_train_docs():
    with open(os.path.join(DATA_PATH, "train_subset", "train_docs_subset.json"), encoding="utf-8") as f:
        return json.load(f)

def load_train_queries():
    with open(os.path.join(DATA_PATH, "train_subset", "train_queries_subset.json"), encoding="utf-8") as f:
        return json.load(f)

def load_train_qrels():
    with open(os.path.join(DATA_PATH, "train_subset", "train_qrels_subset.json"), encoding="utf-8") as f:
        return json.load(f)