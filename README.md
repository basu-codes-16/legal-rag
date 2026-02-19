# Legal RAG Pipeline — Multi-Agent Orchestration

A production-quality multi-agent RAG system built with **LangChain**, **LangGraph**, and **DeepAgents** for answering securities law questions over a corpus of five legal documents.

---

## Agent Roles

| Agent | Model | Framework | Role |
|---|---|---|---|
| **OrchestratorAgent** | `llama-3.3-70b` | `create_react_agent` + `write_todos`/`finalize_plan` tools | Decomposes the user query into sub-questions, selects retrieval strategy, rewrites the query with precise legal terminology |
| **RetrieverAgent** | `llama-3.1-8b-instant` | `bind_tools` + `tool_choice="required"` | Executes semantic vector search via a `retrieve_passages` tool; returns top-k chunks from Chroma |
| **CrossReferenceAgent** | `llama-3.1-8b-instant` | `create_react_agent` | Expands the retrieved set by running follow-up `cross_reference_search` calls against related cases and doctrines |
| **LegalAnalystAgent** | `llama-3.3-70b` | `create_react_agent` + `score_passage` tool | Scores every passage 0–1 for relevance, extracts the key legal proposition, identifies holdings, and computes an aggregate confidence score |
| **SynthesizerAgent** | `llama-3.3-70b` | Plain `llm.invoke()` | Generates a grounded final answer with inline `[N]` citations; never invents facts not in the retrieved passages |
| **QueryRewriteNode** | `llama-3.1-8b-instant` | Plain `llm.invoke()` | Rewrites sub-queries with different terminology when analyst confidence is below threshold (feedback loop, max 2 rewrites) |

---

## LangGraph Flow

```
user_query
    │
    ▼
┌─────────────────────┐
│  OrchestratorAgent  │  → sub_queries, retrieval_strategy,
│  (write_todos +     │    query_plan, rewritten_query
│   finalize_plan)    │
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│   RetrieverAgent    │  → retrieved_chunks
│  (retrieve_passages)│
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│ CrossReferenceAgent │  → cross_ref_chunks
│(cross_ref_search×N) │
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│  LegalAnalystAgent  │  → analyzed_passages,
│  (score_passage×N)  │    confidence_score
└────────┬────────────┘
         │
    confidence ≥ 0.6        confidence < 0.6 AND rewrites < 2
    OR rewrites == 2              │
         │                        ▼
         │              ┌──────────────────────┐
         │              │   QueryRewriteNode   │ ──► back to RetrieverAgent
         │              │  (plain llm.invoke)  │
         │              └──────────────────────┘
         ▼
┌─────────────────────┐
│  SynthesizerAgent   │  → final_answer, citations
│  (plain llm.invoke) │
└─────────────────────┘
```

### DeepAgents Integration

The OrchestratorAgent was designed to use `create_deep_agent` from **DeepAgents** for its built-in `write_todos` iterative planning tool. Due to an active incompatibility between DeepAgents' XML-style tool call format and Groq's function calling API (HTTP 400 `tool_use_failed`), the agent runs on `create_react_agent` with a manually-defined `write_todos` tool that provides identical behaviour. The DeepAgents import is retained and the fallback is automatic — switching to a compatible provider re-enables the native path by setting `_HAS_DEEPAGENTS = True` in `src/agents/orchestrator.py`.

---

## Approach

**Chunking**: `LegalChunker` splits documents at structural boundaries (headings, paragraph breaks) targeting 512 tokens with a 51-token overlap, bounded by 768 tokens maximum. This preserves legal argument continuity better than fixed-size splitting.

**Retrieval**: Semantic search via `sentence-transformers/all-MiniLM-L6-v2` embeddings stored in ChromaDB. The retriever uses tool-calling (`tool_choice="required"`) to force a structured `retrieve_passages(query, k)` call so top-k is controllable per query.

**Structured output via tool calling**: Rather than `with_structured_output()`, agents like `LegalAnalystAgent` and `OrchestratorAgent` encode their decisions as *arguments* to a terminal tool call (`score_passage`, `finalize_plan`). These are extracted from `AIMessage.tool_calls` after `agent.invoke()` completes — more reliable than parsing free-form text.

**Rate limiting**: All LLM calls are wrapped in `call_with_backoff()` (exponential backoff, max 4 attempts) to handle Groq's free-tier TPM limits gracefully.

**Feedback loop**: If analyst confidence < 0.6 and fewer than 2 rewrites have occurred, `QueryRewriteNode` issues alternative sub-queries using different legal terminology and the pipeline re-runs retrieval → analysis.

---

## Setup

**Prerequisites**: Python 3.11+, a [Groq API key](https://console.groq.com).

```bash
# 1. Clone and enter the project
git clone <repo-url>
cd proj1_vrlens

# 2. Create a virtual environment (Python 3.11 required)
python3.11 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure environment variables
cp .env.example .env              # then edit .env with your keys
```

**.env file:**

```
GROQ_API_KEY=gsk_...
# Optional — only needed if using those providers
GEMINI_API_KEY=
OPENROUTER_API_KEY=
```

```bash
# 5. Ingest the PDF corpus (run once)
python main.py ingest

# To rebuild the index from scratch:
python main.py ingest --rebuild

# 6. Query the pipeline
python main.py query "What is the holding in Macquarie v. Moab Partners?"
python main.py query "What is the materiality standard under Rule 10b-5?"
```

---

## Environment Variables

| Variable | Required | Default | Description |
|---|---|---|---|
| `GROQ_API_KEY` | **Yes** | — | Groq API key for all LLM calls |
| `GEMINI_API_KEY` | No | — | Google Gemini (alternative provider) |
| `OPENROUTER_API_KEY` | No | — | OpenRouter (alternative provider) |
| `DATA_DIR` | No | `data/` | Directory containing source PDFs |
| `CHROMA_DIR` | No | `chroma_db/` | ChromaDB persistence directory |
| `ORCHESTRATOR_MODEL` | No | `groq:llama-3.3-70b` | Model for OrchestratorAgent |
| `ANALYST_MODEL` | No | `groq:llama-3.3-70b` | Model for LegalAnalystAgent |
| `SYNTHESIZER_MODEL` | No | `groq:llama-3.3-70b` | Model for SynthesizerAgent |
| `RETRIEVER_MODEL` | No | `groq:llama-3.1-8b-instant` | Model for RetrieverAgent + CrossRef + QueryRewrite |
| `EMBEDDING_MODEL` | No | `sentence-transformers/all-MiniLM-L6-v2` | HuggingFace embedding model |

---

## Docker

```bash
# Build
docker build -t legal-rag .

# Ingest (mounts data dir read-only, persists chroma_db)
docker run --rm \
  -e GROQ_API_KEY=gsk_... \
  -v "$(pwd)/data:/app/data:ro" \
  -v "$(pwd)/chroma_db:/app/chroma_db" \
  legal-rag ingest

# Query
docker run --rm \
  -e GROQ_API_KEY=gsk_... \
  -v "$(pwd)/data:/app/data:ro" \
  -v "$(pwd)/chroma_db:/app/chroma_db" \
  legal-rag query "What did the Macquarie court hold on omission liability?"
```

---

## Source Documents

| File | Description |
|---|---|
| `20240809133545974_23-980_petbrief.pdf` | Petition brief, SCOTUS No. 23-980 |
| `22-1165_10n2.pdf` | Tenth Circuit opinion No. 22-1165 |
| `23-980bsacus_facebookvamalgamatedbank.pdf` | Amicus brief, Facebook v. Amalgamated Bank |
| `USCOURTS-ilnd-1_04-cv-00397-5.pdf` | N.D. Illinois district court filing |
| `comp26286.pdf` | SEC enforcement complaint |
