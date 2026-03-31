"""
Hybrid AI Orchestrator — FastAPI Application
"""
import os
import logging
import shutil
import uuid
import time
from typing import Dict, Any, List, Optional

from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from contextlib import asynccontextmanager
import requests

from config import UPLOAD_DIR, ALLOWED_EXTENSIONS, BASE_DIR, OLLAMA_BASE_URL
from services import vector_store, rag_engine, graph_store
from services.db_to_graph_sync import sync_service
from services.document_processor import parse_document
from services.rag_engine import get_active_documents
from services.vector_store import get_vector_documents
from services.agent_orchestrator import agent_orchestrator
from services.memory import memory
from services.graph_query_engine import schema_discovery
from services.metrics import global_metrics

# ── Logging ─────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-8s %(name)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# Suppress harmless but noisy pdfminer warnings
logging.getLogger("pdfminer").setLevel(logging.ERROR)


# ── Lifespan ──────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    logger.info("Initializing Agentic Engine (RAG, Graph, Pager)...")
    vector_store.initialise()
    graph_store.initialise()
    rag_engine.initialise()
    # Discover graph schema once at startup — cached for all queries
    try:
        schema_discovery.discover()
    except Exception as exc:
        logger.warning("Schema discovery failed at startup (will retry on first query): %s", exc)
    yield
    graph_store.shutdown()


app = FastAPI(title="Hybrid AI Orchestrator", version="2.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Routes ──────────────────────────────────────────────

@app.get("/")
async def serve_frontend():
    index_path = os.path.join(BASE_DIR, "index.html")
    if not os.path.exists(index_path):
        raise HTTPException(status_code=404, detail="index.html not found")
    return FileResponse(index_path, media_type="text/html")

@app.post("/ingest")
async def ingest(file: UploadFile = File(...), target: str = Query("both", pattern="^(both|rag|pager)$")):
    file_name = file.filename or "unknown"
    ext = os.path.splitext(file_name)[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail=f"Unsupported file type '{ext}'")

    unique_name = f"{uuid.uuid4().hex}_{file_name}"
    save_path = os.path.join(UPLOAD_DIR, unique_name)

    with open(save_path, "wb") as out:
        shutil.copyfileobj(file.file, out)
    
    chunks = parse_document(save_path, original_filename=file_name)
    if not chunks:
        raise HTTPException(status_code=400, detail="Empty document")

    count = len(chunks)
    
    if target in ["both", "rag"]:
        count = vector_store.ingest_chunks(chunks)
        logger.info("Document chunk insertion initiated [target_store=Vector, count=%d, source=%s]", count, file_name)
    
    if target in ["both", "pager"]:
        from services.pager_engine import pager_engine
        pager_engine.ingest_chunks(chunks)
        logger.info("Document chunk insertion initiated [target_store=Pager, count=%d, source=%s]", len(chunks), file_name)
    
    return {"status": "success", "chunks": count, "target": target}

@app.get("/query")
async def query_agent(
    q: str = Query(..., min_length=1),
    mode: str = Query("auto", pattern="^(auto|graph|rag|pager)$")
):
    """
    Agentic Query Orchestrator that chooses optimally between Graph, RAG, and Pager.
    """
    try:
        result = agent_orchestrator.execute(q, mode=mode)
        return result
    except Exception as exc:
        logger.exception("Agent execution failed")
        raise HTTPException(status_code=500, detail=f"Agent Error: {exc}")

@app.post("/reset-memory")
async def reset_memory():
    """Wipe the conversational history."""
    memory.clear()
    return {"status": "success", "message": "Short-term memory cleared."}

@app.get("/documents")
async def list_documents():
    """Retrieve indexed documents directly from the Vector Database."""
    docs = vector_store.get_vector_documents()
    files = sorted(list(set([doc["source"] for doc in docs])))
    return {"documents": files}

@app.delete("/document")
async def delete_document(file_name: str):
    """Delete a specific document strictly from the Vector RAG Database."""
    logger.info("Document deletion initiated [target_store=Vector, source=%s]", file_name)
    vector_store.delete_by_source(file_name)
    return {"status": "success"}

@app.get("/pager-documents")
async def list_pager_documents():
    """Retrieve indexed documents from the Pager FTS Database."""
    from services.pager_engine import pager_engine
    docs = pager_engine.get_documents()
    return {"documents": docs}

@app.delete("/pager-document")
async def delete_pager_document(file_name: str):
    """Delete a specific document strictly from the Pager FTS Database."""
    logger.info("Document deletion initiated [target_store=Pager, source=%s]", file_name)
    from services.pager_engine import pager_engine
    pager_engine.delete_by_source(file_name)
    return {"status": "success"}

@app.post("/sync-graph")
async def sync_graph():
    logger.info("Synchronization process initiated [target=Graph]")
    result = sync_service.sync_data()
    if result["status"] == "error": 
        logger.error("Synchronization process failed [target=Graph, error=%s]", result["message"])
        raise HTTPException(status_code=500, detail=result["message"])
    logger.info("Synchronization process completed [target=Graph, status=success]")
    return result

@app.get("/metrics")
async def get_system_metrics():
    """Retrieve evaluated global execution metrics for analysis."""
    return global_metrics.get_stats()

@app.get("/health")
async def get_health():
    """Check the connectivity of all downstream services."""
    from services.pager_engine import pager_engine
    
    # 1. Ollama Health
    ollama_up = False
    models = []
    try:
        resp = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=2)
        if resp.status_code == 200:
            ollama_up = True
            models = [m["name"] for m in resp.json().get("models", [])]
    except Exception:
        pass

    return {
        "status": "healthy" if ollama_up else "degraded",
        "services": {
            "neo4j": graph_store.check_health(),
            "qdrant": vector_store.check_health(),
            "postgres": pager_engine.check_health(),
            "ollama": {
                "connected": ollama_up,
                "models": models
            }
        }
    }

if __name__ == "__main__":
    import uvicorn
    logger.info("FastAPI application startup sequence initiated [host=0.0.0.0, port=8000]")
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)
