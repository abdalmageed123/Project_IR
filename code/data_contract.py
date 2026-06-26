
class DataContract:

    @staticmethod
    def validate_docs(docs):
        if not isinstance(docs, dict):
            raise ValueError("Docs must be a dictionary")
        if len(docs) == 0:
            raise ValueError("Docs is empty")
        return True

    @staticmethod
    def validate_queries(queries):
        if not isinstance(queries, dict):
            raise ValueError("Queries must be a dictionary")
        if len(queries) == 0:
            raise ValueError("Queries is empty")
        return True

    @staticmethod
    def validate_qrels(qrels):
        if not isinstance(qrels, dict):
            raise ValueError("Qrels must be a dictionary")
        return True
