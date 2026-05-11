# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Educational content generation pipeline that processes textbook PDFs into knowledge graphs and supports Q&A on the textbook content. Uses OpenAI API (GPT-4o + text-embedding-3-small), Neo4j for graph storage, and the `unstructured` library for PDF parsing.

## Pipeline Execution Order

```bash
python download_pdf.py          # Step 0: Download test PDF (A Course in Machine Learning)
python ingestion_v1.py          # Step 1: Parse PDF → JSON intermediates
python kg_generation_v1.py      # Step 2: Build Neo4j knowledge graph + embeddings
python qa.py                    # Step 3: Interactive Q&A against the graph
```

## Architecture

### Data Flow
```
PDF → ingestion_v1.py → JSON files (chapter_dict.json, chapter_lo.json, chunks.json)
                      → kg_generation_v1.py → Neo4j (nodes/relations + vector index)
                      → qa.py → vector search → GPT-4o-mini answer
```

The `INTERMEDIATE_DIR` path is printed at ingestion time. `kg_generation_v1.py` has a hardcoded `OUTPUT_ID` pointing to the last ingestion run — update it when re-ingesting.

### Key Files
- **`shared/utils/entities.py`** — Pydantic models for all data structures (`KGNode`, `KGRelation`, etc.)
- **`shared/utils/databases.py`** — Neo4j CRUD; converts between Neo4j records and `KGNode` models
- **`shared/utils/llm.py`** — All LLM/embedding functions: `generate_text`, `generate_embedding`, `structured_output_at_home`, `query_with_string`, summarization
- **`shared/utils/prompts.py`** — All LLM prompt templates
- **`shared/utils/constants.py`** — Model names (`GPT4O`, `GPT4O_MINI`), `EMBEDDING_MODEL`, `EMBEDDING_DIM=1536`

### LLM/Embedding Setup
- **LLM**: `AsyncOpenAI` (gpt-4o for complex extraction, gpt-4o-mini for summaries/Q&A)
- **Embeddings**: OpenAI `text-embedding-3-small` (1536 dims) — same `AsyncOpenAI` client used for both
- All LLM and DB calls are async; concurrency controlled via `asyncio.Semaphore`

### Neo4j Graph Schema
Taxonomy hierarchy: `Book → Chapter → LO (Learning Objective) → Concept nodes (ontology)`

Concept nodes have 1536-dim embeddings indexed under `node_embeddings` (cosine similarity). `query_with_string()` in `llm.py` queries this index for semantic search.

## Configuration (`.env`)

```
BASE_PATH=../test_data           # Directory containing the PDF
TEXTBOOK_FILENAME=<book>.pdf
TOC_PAGE_RANGE=1,3               # Page range (0-indexed) for table of contents
MAX_PAGES=40                     # Max pages to ingest per PDF (0 = all pages)
BOOK_NAME=<Book Title>
OPENAI_API_KEY=<key>
NEO4J_URI=neo4j+s://...
NEO4J_USERNAME=...
NEO4J_PASSWORD=...
NEO4J_DBNAME=neo4j
HF_TOKEN=<huggingface-token>     # For Unstructured hi_res OCR
DEBUG=True
```

## Key Constants (`shared/utils/constants.py`)
- `GPT4O = "gpt-4o"` — used for KG extraction and chapter summarization
- `GPT4O_MINI = "gpt-4o-mini"` — used for LO summarization and Q&A
- `EMBEDDING_MODEL = "text-embedding-3-small"`, `EMBEDDING_DIM = 1536`
