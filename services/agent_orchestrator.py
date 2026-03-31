"""
Agent Orchestrator
------------------
Routes each user question to the correct tool (Graph DB, RAG, Pager, or Hybrid).
"""
import logging
import re
from typing import Dict, Any, List

from services.graph_query_engine import graph_query_engine, schema_discovery
from services.rag_engine import rag_engine
from services.pager_engine import pager_engine
from services.memory import memory
from config import ROUTER_MODEL, ROUTER_TIMEOUT
import time

logger = logging.getLogger(__name__)

_GRAPH_INTENT_SIGNALS = [
    "how many", "count", "show all", "list all", "list the",
    "who is", "who are", "details of", "tell me about",
    "where does", "where is", "which city", "who works",
    "what is the", "find all", "give me all", "who has", "who have",
    "relationship", "connected", "shortest path", "between", "graph traversal",
    "most", "least", "top ", "ranked", "aggregate", "located in", "working at"
]

_PAGER_INTENT_SIGNALS = [
    "exact word", "exact phrase", "keyword", "find text", "where mentioned", 
    "where is mentioned", "search exact", "find where", "where does it say",
    "pagerindex", "page", "chunk", "document_chunks", "tsv", "text search",
    "specification", "specifications", "manual", "guide", "features", 
    "parameters", "data sheet", "characteristics"
]

_RAG_INTENT_SIGNALS = [
    "meaning", "explanation", "summary", "explain", "summarize", "what does it mean",
    "what is", "what are", "define", "definition"
]

def _build_router_prompt(question: str, history: str, graph_labels: List[str]) -> str:
    labels_str = ", ".join(graph_labels) if graph_labels else "unknown"
    return f"""\
You are a system router. Your ONLY job is to decide which tool answers the
user's question. Reply with exactly ONE of: GRAPH, RAG, or PAGER.

TOOLS:
- GRAPH   : Use EXCLUSIVELY to traverse graph relationships, map network structures, and find connections/paths between entities. DO NOT use this tool to search for text inside documents, fetch document pages, or query 'pagerIndex'. Entity types: {labels_str}.
- RAG     : Use for text documents, policies, manuals, reports, or anything requiring reading uploaded file content.
- PAGER   : Use EXCLUSIVELY to search exact document text, find mentions of specific phrases in documents, retrieve document pages (pagerIndex), and fetch text document_chunks. You MUST use this tool if the user mentions 'page', 'chunk', 'tsv', or 'text search'. DO NOT use this tool to find network relationships.

CONVERSATION HISTORY:
{history or 'None.'}

QUESTION: {question}

Reply with ONLY one exactly word: GRAPH, RAG, or PAGER."""

class AgentOrchestrator:

    def __init__(self):
        self.tools = {
            "graph": graph_query_engine.query,
            "rag": lambda q: rag_engine.query(q, mode="rag"),
            "pager": pager_engine.query,
        }
        logger.debug("AgentOrchestrator initialisation complete.")

    def _get_tool_selection(self, question: str, history: str) -> str:
        ql = question.lower()
        labels = schema_discovery.get_labels()

        # 1. High-Confidence Document Guards (e.g. "specification", "page")
        # These should override graph label matching because they imply document focus.
        if any(sig in ql for sig in ["specification", "exact phrase", "page ", " chunk", "tsv", "manual"]):
            logger.info("Routing decision made [reasoning=high_priority_pager_signal, target_tool=PAGER]")
            return "PAGER"

        # 2. Graph Label Match
        for label in labels:
            # Match word boundaries for the label (e.g., "employee" or "employees")
            if re.search(rf"\b{re.escape(label.lower())}s?\b", ql):
                logger.info("Routing decision made [reasoning=graph_label_match_found, label=%s, target_tool=GRAPH]", label)
                return "GRAPH"
        
        # 2.1 Extra Graph Signals (location/work/skill)
        if any(sig in ql for sig in ["located in", "working at", "skill", "who is", "who has"]):
             logger.info("Routing decision made [reasoning=high_priority_graph_signal, target_tool=GRAPH]")
             return "GRAPH"

        # 3. Other Signals
        if any(sig in ql for sig in _PAGER_INTENT_SIGNALS):
            logger.info("Routing decision made [reasoning=pager_intent_signal_match, target_tool=PAGER]")
            return "PAGER"

        if any(sig in ql for sig in _GRAPH_INTENT_SIGNALS):
            logger.info("Routing decision made [reasoning=graph_intent_signal_match, target_tool=GRAPH]")
            return "GRAPH"

        if any(sig in ql for sig in _RAG_INTENT_SIGNALS):
            logger.info("Routing decision made [reasoning=rag_intent_signal_match, target_tool=RAG]")
            return "RAG"

        # 4. LLM Router (Fallback if no guards hit)
        prompt = _build_router_prompt(question, history, labels)
        logger.info("LLM router service invoked [model=%s, timeout=%s]", ROUTER_MODEL, ROUTER_TIMEOUT)
        
        try:
            raw_output = graph_query_engine._call_llm(
                ROUTER_MODEL, prompt, timeout=ROUTER_TIMEOUT
            ).strip().upper()
            
            logger.info("LLM router service response received [output=%s]", raw_output)

            for token in ("GRAPH", "RAG", "PAGER"):
                if token in raw_output:
                    logger.info("Routing decision extracted from LLM [target_tool=%s]", token)
                    return token
        except Exception as exc:
            logger.error("LLM router call failed/timed out: %s", exc)

        # 5. Smart Fallback for Timeout/Invalid output
        # If the question starts with "How", "What", "Explain" and we have no graph label, prefer RAG/PAGER.
        if any(ql.startswith(prefix) for prefix in ["what", "how", "explain", "describe", "define"]):
            logger.warning("Router failed; using smart document fallback [target_tool=RAG]")
            return "RAG"

        logger.warning("Invalid LLM router response or timeout detected [fallback_target=GRAPH]")
        return "GRAPH_FALLBACK"

    def execute(self, question: str, mode: str = "auto") -> Dict[str, Any]:
        global_start_time = time.time()
        
        logger.info("Execution pipeline started [question=%r, requested_mode=%s]", question, mode)
        history = memory.get_context()

        fallback_used = False
        if mode == "auto":
            selected_tool = self._get_tool_selection(question, history)
            if selected_tool == "GRAPH_FALLBACK":
                fallback_used = True
                selected_tool = "GRAPH"
        else:
            selected_tool = mode.upper()
            if selected_tool not in ["GRAPH", "RAG", "PAGER"]:
                selected_tool = "GRAPH"
                fallback_used = True
                logger.warning("Invalid manual mode detected [fallback_target=GRAPH, requested_mode=%s]", mode)
            else:
                logger.info("Manual routing override applied [requested_mode=%s, target_tool=%s]", mode, selected_tool)

        logger.info("Routing decision: [target_tool=%s, fallback_used=%s]", selected_tool, fallback_used)
        logger.info("Dispatching execution to selected tool [target_tool=%s]", selected_tool)

        tool_func = self.tools.get(selected_tool.lower(), self.tools["graph"])
        res = tool_func(question)
        
        # Strip out any lingering metrics the tool returned to keep the payload minimal
        res.pop("_engine_metrics", None)
        
        global_latency_ms = round((time.time() - global_start_time) * 1000, 2)
        logger.info("Execution completed [tool=%s, total_latency_ms=%.2f]", selected_tool, global_latency_ms)

        try:
            if selected_tool in ["GRAPH", "RAG", "PAGER"]:
                memory.add_interaction(question, res.get("answer", ""), selected_tool.lower())
                logger.info("Conversation history updated successfully [target_tool=%s]", selected_tool)
        except Exception as exc:
            logger.error("Conversation history update failed [error=%s]", exc)

        return res

agent_orchestrator = AgentOrchestrator()
