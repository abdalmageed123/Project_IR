import re


class QueryProcessingService:

    def process(self, query: str):
        original_query = query

        query = query.lower()
        query = re.sub(r"[^a-z0-9\s]", " ", query)
        query = re.sub(r"\s+", " ", query).strip()

        tokens = query.split()

        return {
            "original_query": original_query,
            "clean_query": query,
            "tokens": tokens,
        }
