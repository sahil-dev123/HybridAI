import logging
import os
from typing import List, Dict, Any, Optional

import llama_index.core
import requests
from llama_index.core import VectorStoreIndex, StorageContext, load_index_from_storage
from llama_index.core.schema import NodeWithScore

from config import (
    INDEX_STORAGE_DIR,
    ROUTER_MODEL,
    SIMILARITY_THRESHOLD,
    TOP_K,
    OLLAMA_BASE_URL,
    REASONING_MODEL,
    LLM_TEMPERATURE,
    LLM_MAX_TOKENS,
    ROUTER_TIMEOUT,
    LLM_REQUEST_TIMEOUT,
    SYSTEM_PROMPT,
)
from services import vector_store

logger = logging.getLogger(__name__)

# --- Reusing initialization and active document logic ---

def initialise():
    """Warm up RAG resources."""
    logger.info("Initializing RAG Engine resources...")
    os.makedirs(INDEX_STORAGE_DIR, exist_ok=True)
    logger.info("RAG Engine initialised successfully. Directory: %s", INDEX_STORAGE_DIR)


def get_active_documents() -> List[str]:
    """Returns list of sources in the vector store."""
    logger.debug("Retrieving active documents from Vector Store.")
    try:
        docs = vector_store.get_vector_documents()
        sources = [d["source"] for d in docs]
        logger.debug("Found %d active source documents.", len(sources))
        return sources
    except Exception as e:
        logger.error("Failed to retrieve active documents: %s", e)
        return []


def get_index() -> Optional[VectorStoreIndex]:
    """Loads index from vector store or storage."""
    logger.debug("Loading VectorStoreIndex.")
    try:
        index = vector_store.get_index()
        if index:
            logger.debug("Index successfully retrieved.")
        return index
    except Exception as e:
        logger.error("Error retrieving LlamaIndex: %s", e)
        return None


class RAGEngine:
    """
    Expert RAG Engine with Intent Routing.
    """
    def query(self, question: str, mode: str = "auto") -> Dict[str, Any]:
        """Entry point for RAG queries."""
        logger.info("Querying RAG Engine for question: '%s' (mode: %s)", question, mode)
        if mode == "rag":
            logger.info("Forcing direct RAG path.")
            return self._run_rag_query(question)
        
        # Default Auto routing
        logger.info("Auto routing query intent...")
        route = self.classify_query(question)
        logger.info("Query classified as: %s", route)
        if route == "GRAPH":
            from services.graph_query_engine import graph_query_engine
            return graph_query_engine.query(question)
        
        return self._run_rag_query(question)

    def classify_query(self, question: str) -> str:
        """Determines if query is better suited for GRAPH or RAG."""
        logger.info("Asking Router model (%s) to classify query intent.", ROUTER_MODEL)
        prompt = f"""Classify intent: GRAPH or RAG.
        - GRAPH: lists, counts, hierarchy, people, relationships.
        - RAG: policy documents, summaries, text analysis.
        Q: {question}
        Return ONLY the word: GRAPH or RAG."""
        
        try:
            res = requests.post(
                f"{OLLAMA_BASE_URL}/api/generate",
                json={"model": ROUTER_MODEL, "prompt": prompt, "stream": False},
                timeout=ROUTER_TIMEOUT
            )
            res.raise_for_status()
            text = res.json().get("response", "").strip().upper()
            logger.info("Router classified intent as: '%s'", text)
            return "GRAPH" if "GRAPH" in text else "RAG"
        except Exception as e:
            logger.error("Classification failed (%s). Defaulting to GRAPH for safety.", e)
            return "GRAPH"

    def _run_rag_query(self, question: str) -> Dict[str, Any]:
        """Core RAG retrieval and generation."""
        logger.info("Starting direct RAG execution path.")
        index = get_index()
        if not index:
            logger.warning("No index found. RAG cannot proceed.")
            return {"answer": "No documents ingested yet.", "sources": [], "confidence": "low", "_engine_metrics": {"retrieved_chunks": 0, "used_chunks": 0, "relevance_score": 0.0}}

        logger.info("Retrieving relevant nodes from Vector Store (TOP_K=%d)...", TOP_K)
        retriever = index.as_retriever(similarity_top_k=TOP_K)
        nodes = retriever.retrieve(question)
        logger.info("Found %d initial candidate nodes.", len(nodes))
        
        # 1. Guard clause: Only skip if NO documents retrieved at all
        if not nodes:
            logger.info({
                "event": "rag_no_docs",
                "query": question,
                "top_score": 0.0,
                "docs_retrieved": 0,
                "docs_used": 0,
                "reason": "No documents found in vector store for this query."
            })
            return {
                "answer": "No relevant information found in documents.",
                "confidence": "none",
                "sources": [],
                "_engine_metrics": {
                    "retrieved_chunks": 0,
                    "used_chunks": 0,
                    "relevance_score": 0.0
                }
            }

        # 2. Calculate top_score and apply RELATIVE filtering
        max_score = max([n.score for n in nodes if n.score is not None] + [0.0])
        
        # Relative scoring: keep chunks that are at least 80% as relevant as the top result
        threshold_nodes = [n for n in nodes if n.score is not None and n.score >= (max_score * 0.8)]
        
        # 3. Deduplicate sources
        seen_sources = set()
        sources = []
        for n in threshold_nodes:
            source = n.metadata.get("source", "unknown")
            page = n.metadata.get("page", "?")
            if (source, page) not in seen_sources:
                seen_sources.add((source, page))
                sources.append({
                    "source": source,
                    "page": page,
                    "snippet": n.text[:150].strip()
                })
        
        logger.info({
            "event": "rag_retrieval_success",
            "query": question,
            "top_score": round(max_score, 4),
            "docs_retrieved": len(nodes),
            "docs_used": len(threshold_nodes)
        })
        
        rag_metrics = {
            "retrieved_chunks": len(nodes),
            "used_chunks": len(threshold_nodes),
            "relevance_score": round(max_score, 4)
        }

        # 4. Generate response using Reasoning Model
        context = "\n---\n".join([n.text for n in threshold_nodes])
        
        # IMPROVED GROUNDING PROMPT
        prompt = f"""You MUST answer using the provided context.
If the answer is not clearly present, say:
'The information is not clearly available in the documents.'

DO NOT use prior knowledge.

CONTEXT:
{context}

QUESTION: {question}"""
        
        try:
            res = requests.post(
                f"{OLLAMA_BASE_URL}/api/generate",
                json={
                    "model": REASONING_MODEL,
                    "system": SYSTEM_PROMPT,
                    "prompt": prompt,
                    "stream": False,
                    "options": {"temperature": LLM_TEMPERATURE, "num_predict": LLM_MAX_TOKENS}
                },
                timeout=LLM_REQUEST_TIMEOUT
            )
            res.raise_for_status()
            logger.info("RAG response generated successfully.")
            return {
                "answer": res.json().get("response", "").strip(),
                "sources": sources,
                "source": "rag",
                "confidence": "high" if max_score > 0.7 else "medium",
                "_engine_metrics": rag_metrics
            }
        except Exception as e:
            logger.error("RAG LLM generation failed: %s", e)
            rag_metrics["error"] = str(e)
            return {"answer": f"RAG LLM error: {e}", "sources": sources, "confidence": "low", "_engine_metrics": rag_metrics}

rag_engine = RAGEngine()
