# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is an AI Engineer Assignment for Virallens with two independent components:

- **Q1**: A production-ready multi-agent RAG (Retrieval-Augmented Generation) workflow
- **Q2**: A custom domain-specific embedder with clustering and comparative analysis

No frontend is needed. A `main.py` (or equivalent) with required function calls must be present.

## Commands

```bash
# Install dependencies
pip install -r requirements.txt

# Index all PDFs into Chroma (incremental — skips already-indexed docs)
python main.py ingest

# Wipe and reindex from scratch
python main.py ingest --rebuild

# Smoke-test retrieval (pre-agent vector search)
python main.py query "What is the holding in Macquarie v. Moab Partners?"

# Build and run Docker image (Q1 requirement)
docker build -t vrlens-rag .
docker run --env-file .env vrlens-rag
```

## Q1 – Multi-Agent RAG Architecture

**Stack**: LangChain + LangGraph + DeepAgents
**LLM APIs**: Groq, Gemini, or OpenRouter (free tier) — rate limiting must be handled.

Key design requirements:
- Define distinct **agent roles** (e.g., retriever, reasoner, synthesizer)
- Build the workflow as a **LangGraph** state graph with clearly defined nodes and edges
- Integrate **DeepAgents** for agent coordination
- Use an appropriate **chunking methodology** for the provided documents
- Include a `Dockerfile` for containerization
- Include a README explaining: agent roles, LangGraph flow, DeepAgents flow, and approach

## Q2 – Custom Embedder Architecture

**Deliverables must be in separate Python files or clearly separated notebook sections:**

1. **Preprocessing** — document cleaning and preparation pipeline
2. **Training** — custom domain-specific embedding model (short embedding lengths are fine; approach is what's evaluated)
3. **Embedding** — generate embeddings from trained model
4. **Clustering** — apply traditional clustering (e.g., KMeans, DBSCAN)
5. **Evaluation** — 3–5 metrics/visualizations including:
   - Similarity checks
   - Silhouette score (clustering separation)
   - Cluster maps / neighbor checks / plots
6. **Baseline comparison** — compare against a pre-trained baseline embedding model
7. **Summary** — short write-up: findings, challenges, model behavior
8. **References** — raw dump of any resources consulted

## Data

The provided sample documents serve as the data source for both Q1 (RAG corpus) and Q2 (embedding training/evaluation).
