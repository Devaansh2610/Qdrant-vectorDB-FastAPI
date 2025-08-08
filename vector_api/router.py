# app/router.py

from fastapi import APIRouter, Query
from .ingest import run_ingestion
from .query import run_query
from .clear import clear_collection


router = APIRouter()

@router.post("/ingest")
def ingest_endpoint():
    return run_ingestion()

@router.get("/query")
def query_endpoint(q: str = Query(...)):
    return run_query(q)

@router.delete("/clear")
def clear_endpoint(collection: str = Query(default="minio_rag")):
    return clear_collection(collection)
