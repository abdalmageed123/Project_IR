import json
import os
import time

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from services.evaluation_service import EvaluationService
from services.query_processing_service import QueryProcessingService
from services.query_refinement_service import QueryRefinementService
from services.ranking_service import RankingService
from services.retrieval_service import RetrievalService
from services.tfidf_service import TFIDFService


PROJECT_PATH = "."
FRONTEND_PATH = "frontend"

app = FastAPI(title="IR System")

# يسمح للواجهة (Frontend) بإرسال طلبات للـ API بدون رفض طلبات OPTIONS التمهيدية
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

if os.path.exists(FRONTEND_PATH):
    app.mount("/static", StaticFiles(directory=FRONTEND_PATH), name="static")


@app.get("/")
def home():
    return FileResponse(os.path.join(FRONTEND_PATH, "index.html"))


query_service = QueryProcessingService()
refinement_service = QueryRefinementService()
retrieval_service = RetrievalService(PROJECT_PATH)
ranking_service = RankingService(retrieval_service)
evaluation_service = EvaluationService(PROJECT_PATH)
tfidf_service = TFIDFService(PROJECT_PATH)


class APIGateway:
    def __init__(
        self,
        query_service,
        refinement_service,
        retrieval_service,
        ranking_service,
        tfidf_service,
    ):
        self.query_service = query_service
        self.refinement_service = refinement_service
        self.retrieval_service = retrieval_service
        self.ranking_service = ranking_service
        self.tfidf_service = tfidf_service

    def search(
        self,
        query,
        model="bm25",
        top_k=10,
        use_faiss=False,
        use_features=True,
        k1=1.5,
        b=0.75,
    ):
        processed = self.query_service.process(query)
        clean_query = processed["clean_query"]

        refined = self.refinement_service.refine(clean_query if use_features else query)
        final_query = refined["corrected_query"] if use_features else query

        query_embedding = self.retrieval_service.encode_query(final_query)

        if model == "tfidf":
            results = self.tfidf_service.search(final_query, top_k)

        elif model == "embedding":
            if use_faiss:
                results = self.retrieval_service.search_faiss(query_embedding, top_k)
            else:
                results = self.retrieval_service.search_embedding(query_embedding, top_k)

        elif model == "serial":
            results = self.ranking_service.serial_hybrid(
                final_query, query_embedding, top_k
            )

        elif model == "parallel":
            results = self.ranking_service.parallel_hybrid(
                final_query, query_embedding, top_k
            )
        else:
            results = self.retrieval_service.search_bm25(final_query, top_k)

        return {
            "original_query": query,
            "processed_query": clean_query,
            "refined_query": final_query,
            "model": model,
            "use_faiss": use_faiss,
            "results": results,
            "refinement_details": refined,
        }


gateway = APIGateway(
    query_service,
    refinement_service,
    retrieval_service,
    ranking_service,
    tfidf_service,
)


class SearchRequest(BaseModel):
    query: str
    model: str = "bm25"
    top_k: int = 10
    use_faiss: bool = False
    use_features: bool = True
    k1: float = 1.5
    b: float = 0.75


class EvaluateModelRequest(BaseModel):
    model: str = "bm25"
    top_k: int = 10
    use_faiss: bool = False
    use_features: bool = True
    max_queries: int = 43
    k1: float = 1.5
    b: float = 0.75


@app.post("/search")
def search(req: SearchRequest):
    return gateway.search(
        query=req.query,
        model=req.model,
        top_k=req.top_k,
        use_faiss=req.use_faiss,
        use_features=req.use_features,
        k1=req.k1,
        b=req.b,
    )


@app.post("/evaluate")
def evaluate(results: dict):
    return evaluation_service.evaluate(results)


@app.post("/evaluate_model")
def evaluate_model(req: EvaluateModelRequest):
    test_queries_path = os.path.join(
        PROJECT_PATH,
        "data",
        "test_subset",
        "test_queries.json",
    )

    with open(test_queries_path, "r", encoding="utf-8") as f:
        test_queries = json.load(f)

    results_dict = {}
    start_time = time.time()

    for count, (qid, query_text) in enumerate(test_queries.items()):
        if count >= req.max_queries:
            break

        response = gateway.search(
            query=query_text,
            model=req.model,
            top_k=req.top_k,
            use_faiss=req.use_faiss,
            use_features=req.use_features,
            k1=req.k1,
            b=req.b,
        )

        results_dict[str(qid)] = response["results"]

    metrics = evaluation_service.evaluate(results_dict)
    elapsed_time = time.time() - start_time

    return {
        "model": req.model,
        "use_faiss": req.use_faiss,
        "top_k": req.top_k,
        "k1": req.k1,
        "b": req.b,
        "evaluated_queries": metrics["evaluated_queries"],
        "Precision@10": metrics["Precision@10"],
        "Recall": metrics["Recall"],
        "MAP": metrics["MAP"],
        "nDCG": metrics["nDCG"],
        "time_seconds": elapsed_time,
    }