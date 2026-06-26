
from preprocessing import *

class DatasetLoader:

    def load_train(self):
        docs = load_train_docs()
        queries = load_train_queries()
        qrels = load_train_qrels()
        return docs, queries, qrels
