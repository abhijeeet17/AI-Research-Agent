# AI Research Assistant

A production-grade multi-agent research system built with **LangGraph**, **LangChain**, **RAG**, and **tool calling**. Given any topic, it plans research, searches multiple sources in parallel, builds a temporary knowledge base, cross-checks facts, and produces a structured, cited research report.

## Architecture

```
                        ┌─────────────┐
                        │   Planner   │
                        └──────┬──────┘
                               │
                        ┌──────▼──────┐
                  ┌────►│    Search    │
                  │     └──────┬──────┘
                  │            │
                  │     ┌──────▼──────┐
                  │     │ PDF Retrieval│
                  │     └──────┬──────┘
                  │            │
                  │     ┌──────▼──────┐
        retry_search    │     RAG      │
                  │     └──────┬──────┘
                  │            │ (conditional: context found?)
                  └────────────┤
                        ┌──────▼──────┐
              ┌────────►│  Research    │
              │         └──────┬──────┘
              │                │
              │         ┌──────▼──────┐
      retry research    │ Fact Checker │
              │         └──────┬──────┘
              │                │ (conditional: facts verified?)
              └────────────────┤
                        ┌──────▼──────┐
                        │  Summarizer  │
                        └──────┬──────┘
                               │
                        ┌──────▼──────┐
                        │Report Generator│
                        └──────┬──────┘
                               │
                             FINAL
                              REPORT
```

The graph is a `langgraph.graph.StateGraph` with conditional edges for retry logic, a shared `GraphState`, and a `MemorySaver` checkpointer for conversation memory across turns.

## Folder Structure

```
research-agent/
├── app.py
├── graph/
│   ├── graph.py        # StateGraph assembly, compilation, run/stream helpers
│   ├── state.py         # GraphState TypedDict
│   ├── nodes.py         # Node implementations
│   └── edges.py         # Conditional edge routing functions
├── agents/
│   ├── planner.py
│   ├── researcher.py
│   ├── fact_checker.py
│   ├── summarizer.py
│   └── report_generator.py
├── tools/
│   ├── tavily.py
│   ├── wikipedia.py
│   ├── arxiv.py
│   ├── youtube.py
│   ├── calculator.py
│   ├── pdf_loader.py
│   └── url_loader.py
├── rag/
│   ├── loader.py
│   ├── chunker.py
│   ├── embeddings.py
│   ├── vectorstore.py
│   ├── retriever.py
│   └── pipeline.py
├── prompts/
│   └── templates.py
├── config/
│   ├── settings.py
│   └── llm_factory.py
├── utils/
│   ├── logger.py
│   └── helpers.py
├── requirements.txt
└── README.md
```

## Installation

```bash
git clone <your-repo-url> research-agent
cd research-agent
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` and fill in the keys you need (see below).

## Environment Variables

| Variable | Description |
|---|---|
| `LLM_PROVIDER` | `openai`, `anthropic`, `gemini`, or `groq` |
| `LLM_MODEL` | Model name for the chosen provider |
| `EMBEDDING_PROVIDER` | `openai` or `huggingface` |
| `EMBEDDING_MODEL` | Embedding model name |
| `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` / `GOOGLE_API_KEY` / `GROQ_API_KEY` | LLM provider keys |
| `TAVILY_API_KEY` | Required for web search |
| `YOUTUBE_API_KEY` | Required for YouTube search |
| `CHROMA_PERSIST_DIR` | Local directory for the Chroma vector store |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | RAG chunking parameters |
| `MAX_SEARCH_RESULTS` | Results per search tool call |
| `RETRIEVAL_TOP_K` | Chunks retrieved per query |
| `MAX_RETRIES` | Retry budget for the search/RAG and fact-check loops |

## API Keys

- **Tavily**: https://tavily.com
- **YouTube Data API**: Google Cloud Console → enable "YouTube Data API v3"
- **OpenAI / Anthropic / Google Gemini / Groq**: from each provider's console
- Wikipedia and Arxiv tools require no API key.

## How RAG Works

1. **Loader** (`rag/loader.py`) wraps raw tool outputs (web pages, PDFs, text/markdown files) into `Document` objects with metadata (`source_url`, `title`, `document_type`, `page`).
2. **Chunker** (`rag/chunker.py`) splits documents recursively (`chunk_size`, `chunk_overlap` configurable).
3. **Embeddings** (`rag/embeddings.py`) generates vector representations via a configurable OpenAI or HuggingFace model.
4. **Vector Store** (`rag/vectorstore.py`) persists embeddings and metadata in **ChromaDB**, one fresh collection per research session.
5. **Retriever** (`rag/retriever.py`) performs **hybrid search**: semantic similarity blended with keyword overlap, run across every expanded query from the plan, then deduplicated and ranked.
6. **Pipeline** (`rag/pipeline.py`) orchestrates ingestion and retrieval end to end and is invoked from the `rag` graph node.

## How LangGraph Works

- **State**: a single `GraphState` TypedDict threads through every node; list fields (`tool_outputs`, `errors`) use the `add` reducer so parallel/looping updates accumulate instead of overwrite.
- **Parallel execution**: `search_node` fans out every `(tool, query)` pair across a `ThreadPoolExecutor`, then merges and deduplicates results before continuing.
- **Conditional edges**: `route_after_rag` sends the graph back to `search` (via `increment_retry`) if no context was retrieved and the retry budget allows it; `route_after_fact_checker` sends the graph back to `research` if no facts were verified.
- **Retry logic**: `increment_retry_node` bumps `retry_count`; both conditional routers respect `MAX_RETRIES` to guarantee termination.
- **Error handling**: every node wraps its logic in `try/except`, appending to the `errors` list and returning safe defaults instead of crashing the graph.
- **Memory**: the graph is compiled with a `MemorySaver` checkpointer keyed by `thread_id`, enabling multi-turn conversation state.

## How Tool Calling Works

Every tool in `tools/` is a `@tool`-decorated LangChain tool with a typed signature and docstring description, callable independently or bound to an LLM's tool-calling interface. The `SEARCH_TOOLS` registry lets the planner select only the tools relevant to a given topic (e.g. skip YouTube for a purely academic query), and `TOOL_REGISTRY` exposes every tool by name for ad hoc invocation from `app.py` or a future API layer.

## Example Queries

```bash
python app.py "Explain Retrieval-Augmented Generation in detail"
python app.py "Compare transformer and state-space model architectures" --stream
python app.py "What are the environmental tradeoffs of large-scale battery storage?" --output report.md
```

## Future Improvements

- Add a FastAPI layer exposing `/research` with server-sent event streaming.
- Add a reranker (e.g. Cohere rerank or a cross-encoder) after hybrid retrieval.
- Persist per-user vector collections instead of one-per-session.
- Add a citation-linter node that rejects reports with dangling `[S#]` references.
- Add human-in-the-loop approval of the research plan before search begins.
