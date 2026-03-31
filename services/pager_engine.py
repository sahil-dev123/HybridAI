"""
Pager Engine
------------
PostgreSQL Full Text Search for exact keyword retrieval.
"""
import logging
import psycopg2
from typing import Dict, Any

from config import (
    POSTGRES_DB,
    POSTGRES_USER,
    POSTGRES_PASSWORD,
    POSTGRES_HOST,
    POSTGRES_PORT,
    ROUTER_MODEL,
    REASONING_MODEL,
    ROUTER_TIMEOUT
)
from services.graph_query_engine import graph_query_engine

import math
import re
from llama_index.core import Settings
from llama_index.core.embeddings.utils import EmbedType

logger = logging.getLogger(__name__)

class PagerEngine:
    def _connect(self):
        logger.info("Database connection initiation triggered [host=%s, database=%s]", POSTGRES_HOST, POSTGRES_DB)
        return psycopg2.connect(
            dbname=POSTGRES_DB,
            user=POSTGRES_USER,
            password=POSTGRES_PASSWORD,
            host=POSTGRES_HOST,
            port=POSTGRES_PORT
        )

    def _cosine_similarity(self, v1, v2) -> float:
        dot_product = sum(x*y for x, y in zip(v1, v2))
        norm_v1 = math.sqrt(sum(x*x for x in v1))
        norm_v2 = math.sqrt(sum(x*x for x in v2))
        if norm_v1 == 0 or norm_v2 == 0:
            return 0.0
        return dot_product / (norm_v1 * norm_v2)

    def _get_semantic_similarity(self, text1: str, text2: str) -> float:
        try:
            model = Settings.embed_model
            if not model:
                return 0.0
            v1 = model.get_text_embedding(text1)
            v2 = model.get_text_embedding(text2)
            return self._cosine_similarity(v1, v2)
        except Exception as e:
            logger.error("Semantic similarity calculation failed: %s", e)
            return 0.0

    def _sentence_level_overlap(self, ans: str, ctx: str) -> bool:
        """Split context into sentences and check for > 40% keyword overlap with any."""
        sentences = re.split(r'(?<=[.!?]) +', ctx)
        ans_words = {w.lower() for w in ans.split() if len(w) > 3}
        if not ans_words: return True 

        for sent in sentences:
            sent_words = {w.lower() for w in sent.split() if len(w) > 3}
            if not sent_words: continue
            overlap = ans_words.intersection(sent_words)
            coverage = len(overlap) / len(ans_words)
            if coverage > 0.4:
                return True
        return False

    def check_health(self) -> bool:
        """Verify PostgreSQL connectivity."""
        try:
            conn = self._connect()
            cur = conn.cursor()
            cur.execute("SELECT 1")
            cur.close()
            conn.close()
            return True
        except Exception as e:
            logger.error("PostgreSQL health check failed: %s", e)
            return False

    def ingest_chunks(self, chunks: list):
        """Insert document chunks into PostgreSQL for Full Text Search."""
        if not chunks:
            logger.warning("Ingestion process skipped [reasoning=empty_payload]")
            return
            
        try:
            conn = self._connect()
            cur = conn.cursor()
            logger.info("Document chunk insertion initiated [total_chunks=%d]", len(chunks))
            
            source_name = chunks[0].get('metadata', {}).get('source', 'unknown')
            
            # Upsert document to get ID
            cur.execute(
                "INSERT INTO documents (source_name) VALUES (%s) "
                "ON CONFLICT (source_name) DO UPDATE SET source_name=EXCLUDED.source_name RETURNING id",
                (source_name,)
            )
            document_id = cur.fetchone()[0]
            
            for chunk in chunks:
                meta = chunk.get('metadata', {})
                page = meta.get('page')
                chunk_order = meta.get('chunk_order', 0)
                content = chunk.get('text', '')
                
                cur.execute(
                    "INSERT INTO document_chunks (document_id, page_number, chunk_order, content) VALUES (%s, %s, %s, %s)",
                    (document_id, page, chunk_order, content)
                )
            
            conn.commit()
            logger.info("Transaction sequence committed successfully [records_inserted=%d, source=%s]", len(chunks), source_name)
            
        except Exception as e:
            logger.error("Transaction sequence failed [error=%s]", e)
            if 'conn' in locals():
                conn.rollback()
                logger.info("Transaction sequence rolled back successfully")
        finally:
            if 'cur' in locals(): 
                cur.close()
            if 'conn' in locals(): 
                conn.close()
                logger.info("Database connection closed gracefully")
            
    def get_documents(self) -> list:
        """Fetch distinct document sources stored in Pager DB."""
        try:
            conn = self._connect()
            cur = conn.cursor()
            cur.execute("SELECT source_name FROM documents ORDER BY source_name ASC")
            rows = cur.fetchall()
            logger.info("Successfully fetched Pager documents [count=%d]", len(rows))
            return [r[0] for r in rows]
        except Exception as e:
            logger.error("Failed to fetch Pager documents [error=%s]", e)
            return []
        finally:
            if 'cur' in locals(): 
                cur.close()
            if 'conn' in locals(): 
                conn.close()

    def delete_by_source(self, source_name: str):
        """Remove chunks for a specific document."""
        try:
            conn = self._connect()
            cur = conn.cursor()
            logger.info("Document chunk deletion initiated [target_source=%s]", source_name)
            
            cur.execute("DELETE FROM documents WHERE source_name = %s", (source_name,))
            conn.commit()
            logger.info("Transaction sequence committed successfully [deleted_source=%s]", source_name)
            
        except Exception as e:
            logger.error("Deletion transaction failed [target_source=%s, error=%s]", source_name, e)
            if 'conn' in locals():
                conn.rollback()
                logger.info("Transaction sequence rolled back successfully")
        finally:
            if 'cur' in locals(): 
                cur.close()
            if 'conn' in locals(): 
                conn.close()
                logger.info("Database connection closed gracefully")

    def query(self, question: str) -> Dict[str, Any]:
        """Execute Pager reasoning: RETRIEVE -> THRESHOLD -> REASON -> VALIDATE -> ANSWER."""
        logger.info("Pager reasoning pipeline triggered [query=%r]", question)
        
        try:
            conn = self._connect()
            cur = conn.cursor()
            
            # 1. RETRIEVE: Direct document search with Rank
            cur.execute("""
                SELECT d.source_name, c.page_number, c.content, ts_rank(c.tsv, websearch_to_tsquery('english', %s)) as rank
                FROM document_chunks c
                JOIN documents d ON c.document_id = d.id
                WHERE c.tsv @@ websearch_to_tsquery('english', %s)
                ORDER BY rank DESC
                LIMIT 5
            """, (question, question))
            
            rows = cur.fetchall()
            
            # 1.1 THRESHOLD CHECK
            # ts_rank ranges from 0 to 1, but for short document chunks, 0.01-0.1 is standard.
            # We'll use 0.05 as a strict-ish threshold for "relevance".
            PAGER_THRESHOLD = 0.05
            top_score = rows[0][3] if rows else 0.0
            
            if not rows or top_score < PAGER_THRESHOLD:
                logger.warning("Pager retrieval below threshold [top_score=%.4f, threshold=%.2f]", top_score, PAGER_THRESHOLD)
                return {
                    "answer": "The requested information is not available in the documents provided.",
                    "sources": [],
                    "confidence": "low"
                }

            # 2. BUILD CONTEXT
            context = "\n\n".join([f"Source: {r[0]} (Page {r[1] or '?'})\nContent: {r[2]}" for r in rows])
            
            # 3. REASON & SYNTHESIZE (Strictly Bound Prompt)
            prompt = f"""
STRICT DOCUMENT GROUNDING RULES:
1. Use ONLY the provided context below to answer.
2. Do NOT add any external information or general knowledge.
3. If the answer is not clearly found in the content, say: 'Information not found in document.'
4. Provide a direct, concise answer.

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:
"""
            from config import LLM_REQUEST_TIMEOUT, SYNTHESIS_MAX_TOKENS
            answer = graph_query_engine._call_llm(
                REASONING_MODEL,
                prompt,
                timeout=LLM_REQUEST_TIMEOUT,
                max_tokens=SYNTHESIS_MAX_TOKENS
            ).strip()

            # 4. POST-GENERATION VALIDATION (Multi-layered Semantic Grounding)
            is_grounded = False
            
            # 4.1 Score-based override (Strong retrieval usually implies valid answer)
            if top_score > 0.6:
                is_grounded = True
                logger.info("Grounding [reason=high_retrieval_score, top_score=%.4f]", top_score)
            
            # 4.2 Semantic similarity check (> 0.5)
            if not is_grounded:
                sim = self._get_semantic_similarity(answer, context)
                if sim > 0.5:
                    is_grounded = True
                    logger.info("Grounding [reason=semantic_similarity, score=%.4f]", sim)
            
            # 4.3 Sentence-level keyword overlap (> 40%)
            if not is_grounded:
                if self._sentence_level_overlap(answer, context):
                    is_grounded = True
                    logger.info("Grounding [reason=sentence_overlap]")

            # 5. FAIL-SAFE: If context exists but validation fails, return with medium confidence
            if not is_grounded and "Information not found" not in answer:
                logger.warning("Grounding validation failed; applying medium confidence fail-safe [query=%r]", question)
                confidence = "medium"
            else:
                confidence = "high" if is_grounded else "low"

            # 6. RETURN STRUCTURE
            sources = []
            seen_sources = set()
            for r in rows:
                source = r[0] or "unknown"
                page = r[1] or "?"
                # Deduplicate by source and page
                if (source, page) not in seen_sources:
                    seen_sources.add((source, page))
                    sources.append({
                        "source": source,
                        "page": page,
                        "snippet": r[2][:150].strip() if r[2] else ""
                    })
            
            logger.info({
                "pager_event": "query_completed",
                "query": question,
                "top_score": round(top_score, 4),
                "grounded": is_grounded,
                "confidence": confidence
            })

            return {
                "answer": answer,
                "sources": sources,
                "confidence": confidence
            }

        except Exception as e:
            logger.error("Pager pipeline failed: %s", e)
            return {
                "answer": "An error occurred during Pager processing.",
                "sources": [],
                "confidence": "low"
            }
        finally:
            if 'cur' in locals(): 
                cur.close()
            if 'conn' in locals(): 
                conn.close()

pager_engine = PagerEngine()
