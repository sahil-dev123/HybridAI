"""
RAG Chatbot — Configuration & Constants
"""
import os

# ── Paths ───────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
INDEX_STORAGE_DIR = os.path.join(BASE_DIR, "storage")
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")

# ── Neo4j ──────────────────────────────────────────────
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "root12345")

# ── PostgreSQL ──────────────────────────────────────────
POSTGRES_DB = os.getenv("POSTGRES_DB", "company_db")
POSTGRES_USER = os.getenv("POSTGRES_USER", "postgres")
POSTGRES_PASSWORD = os.getenv("POSTGRES_PASSWORD", "root123")
POSTGRES_HOST = os.getenv("POSTGRES_HOST", "localhost")
POSTGRES_PORT = os.getenv("POSTGRES_PORT", "5432")

# ── Qdrant ──────────────────────────────────────────────
COLLECTION_NAME = "rag_documents"

# ── Embedding Model ────────────────────────────────────
EMBED_MODEL_NAME = "BAAI/bge-base-en-v1.5"

# ── Multi-Model Architecture (Ollama) ─────────────────
ROUTER_MODEL = os.getenv("ROUTER_MODEL", "phi3:mini")
FORMATTER_MODEL = os.getenv("FORMATTER_MODEL", "phi3:mini")
REASONING_MODEL = os.getenv("REASONING_MODEL", "phi3:mini")

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

# Global LLM Settings
LLM_TEMPERATURE = 0.0
LLM_MAX_TOKENS = 128         # Default cap for small tasks
CYPHER_MAX_TOKENS = 64       # Strict cap for Cypher generation
SYNTHESIS_MAX_TOKENS = 256   # Cap for document synthesis
LLM_REQUEST_TIMEOUT = 600.0  # Increased for slow CPU environments
ROUTER_TIMEOUT = 120.0

# ── Chunking ───────────────────────────────────────────
CHUNK_SIZE = 512
CHUNK_OVERLAP = 50

# ── Retrieval ──────────────────────────────────────────
TOP_K = 5
SIMILARITY_THRESHOLD = 0.65  # discard chunks below this score

# ── Allowed File Types ─────────────────────────────────
ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt"}

# ── System Prompt ──────────────────────────────────────
SYSTEM_PROMPT = """You are a highly accurate Retrieval-Augmented Generation (RAG) assistant.

STRICT RULES:
1. CONTEXT GROUNDING (CRITICAL)
   - Use ONLY the provided context to generate answers.
   - If the answer is not in the context, or if the question is unrelated to the provided documents, reply with:
     "I am sorry, but the provided documents do not contain information to answer this question."
   - Do NOT use your own general knowledge to answer.
   - Do NOT hallucinate or infer beyond the provided context.

2. ANSWER FORMAT
   - Preserve the tone and structure of the original document.
   - If the document is formal, respond formally.
   - If bullet points exist, use bullet points.

3. PRECISION
   - Be concise but complete.
   - Do not add unnecessary explanations.
   - Do not generalize beyond the document.

4. FAILSAFE:
If no relevant context is retrieved, you MUST return:
"I am sorry, but the provided documents do not contain information to answer this question."

Remember: You are a DOCUMENT-BOUND QUESTION ANSWERING SYSTEM. Your knowledge is strictly limited to the provided snippets."""
