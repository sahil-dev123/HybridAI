# 🚀 Hybrid AI System: Graph + RAG + Full-Text Search

A production-grade hybrid AI platform that integrates Knowledge Graph querying, Retrieval-Augmented Generation (RAG), and PostgreSQL Full-Text Search (FTS) into a unified intelligent system.

---

## 🧠 Project Overview

This system is designed to overcome key limitations of traditional AI systems such as hallucinations, lack of structured reasoning, and weak semantic retrieval.

It introduces an **Agent Orchestrator** that intelligently routes user queries to the most suitable engine:
- Graph → structured queries & relationships  
- RAG → semantic understanding  
- Pager → exact keyword search  

---

## 💪 Core Strengths Demonstrated

### 🔹 1. Hybrid AI Architecture Design
- Designed and implemented a **multi-engine AI system**
- Combined Graph, Vector Search (RAG), and FTS into one pipeline
- Built a modular and extensible architecture

---

### 🔹 2. Intelligent Query Routing System
- Developed rule-based intent detection for fast decisions
- Implemented **LLM fallback routing** for edge cases
- Optimized for **low latency and reduced LLM cost**

---

### 🔹 3. Deep Understanding of RAG Systems
- Implemented document ingestion → chunking → embedding → retrieval
- Applied semantic similarity using vector embeddings
- Enabled context-aware response generation

---

### 🔹 4. Knowledge Graph Integration
- Built support for structured queries and relationship traversal
- Implemented dynamic schema discovery
- Enabled real-world queries like organizational hierarchies

---

### 🔹 5. PostgreSQL Full-Text Search (FTS)
- Designed exact search system using `TSVECTOR` and `GIN indexes`
- Built page-level and chunk-level retrieval
- Eliminated hallucination for critical queries

---

### 🔹 6. Scalable Data Pipelines
- Dual ingestion pipelines:
  - Vector DB (RAG)
  - PostgreSQL FTS (Pager)
- Efficient document chunking and indexing strategies

---

### 🔹 7. Conversational Memory System
- Implemented session-based memory
- Enabled contextual and follow-up queries

---

### 🔹 8. Production-Ready UI & UX
- Built interactive chat interface (Auto / Graph / RAG / Pager modes)
- Added:
  - Source attribution
  - Confidence scoring
  - Retry across engines

---

### 🔹 9. Performance & Optimization
- Reduced unnecessary LLM calls via rule-based routing
- Designed fallback mechanisms for robustness
- Measured and optimized latency

---

## ⚙️ Tech Stack

- Python (Backend)
- PostgreSQL (FTS with TSVECTOR)
- Vector Embeddings (RAG)
- Transformer-based LLMs
- JavaScript + HTML (Frontend)
- Graph Query Engine

---

## 🔁 System Flow

1. User submits query  
2. Orchestrator detects intent  
3. Routes to Graph / RAG / Pager  
4. Engine executes  
5. Response returned with sources + confidence  

---

## 🎯 Key Achievements

- Built a **hybrid AI system from scratch**
- Reduced hallucination using exact search
- Enabled structured + semantic + keyword querying in one platform
- Designed a scalable and extensible architecture

---

## 📌 Future Enhancements

- Hybrid query execution (Graph + RAG combined)
- Advanced ranking algorithms
- Streaming responses
- Multi-modal support (images, PDFs)

---

## 👨‍💻 Author

Developed as a real-world **enterprise-grade AI system** demonstrating strong expertise in system design, AI architecture, and scalable backend engineering.

---

⭐ If you find this project useful, consider giving it a star!
