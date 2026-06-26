class RankingService:

    def __init__(self, retrieval_service):
        self.retrieval = retrieval_service

    def serial_hybrid(self, query, query_embedding, top_k=10):
        bm25_results = self.retrieval.search_bm25(query, top_k=top_k * 2)
        emb_results = self.retrieval.search_embedding(query_embedding, top_k=top_k * 2)

        scores = {}

        for result in bm25_results:
            doc_id = result["doc_id"]
            scores[doc_id] = scores.get(doc_id, 0) + result["score"] * 0.5

        for result in emb_results:
            doc_id = result["doc_id"]
            scores[doc_id] = scores.get(doc_id, 0) + result["score"] * 0.5

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]

        return [{"doc_id": doc_id, "score": score} for doc_id, score in ranked]

    def parallel_hybrid(self, query, query_embedding, top_k=10):
        bm25_results = self.retrieval.search_bm25(query, top_k=top_k)
        emb_results = self.retrieval.search_embedding(query_embedding, top_k=top_k)

        scores = {}

        def add(results, weight):
            for result in results:
                doc_id = result["doc_id"]
                scores[doc_id] = scores.get(doc_id, 0) + result["score"] * weight

        add(bm25_results, 0.5)
        add(emb_results, 0.5)

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]

        return [{"doc_id": doc_id, "score": score} for doc_id, score in ranked]
