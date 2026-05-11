# KG-RAG Pipeline & Explorer UI

## Prerequisites

- Python 3.10+, Node.js 18+
- Neo4j Aura instance (or local)
- OpenAI API key
- `.env` file at project root:
```
OPENAI_API_KEY=sk-...
NEO4J_URI=neo4j+s://...
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=...
BASE_PATH=../test_data
TEXTBOOK_FILENAME=<your>.pdf
TOC_PAGE_RANGE=1,3
MAX_PAGES=0
BOOK_NAME=<Book Title>
```

## 1. Run the Pipeline

```bash
# Step 1: Parse PDFs → JSON intermediates (chunks, chapters, learning objectives)
python ingestion_v1.py

# Step 2: Build knowledge graph in Neo4j (taxonomy + ontology nodes, embeddings, dedup)
python kg_generation_v1.py

# Step 3 (optional): Test Q&A in terminal
python qa.py
```

## 2. Start the App

**Backend** (from project root):
```bash
pip install fastapi uvicorn
uvicorn api.server:app --reload --port 8000
```

**Frontend** (separate terminal):
```bash
cd frontend
npm install
npm run dev
```

Open http://localhost:5173

## Project Structure

```
├── ingestion_v1.py        # PDF parsing & chunking
├── kg_generation_v1.py    # KG construction & embeddings
├── qa.py                  # CLI Q&A
├── api/                   # FastAPI backend for the UI
│   ├── server.py          # Routes: GET /api/graph, POST /api/ask
│   ├── models.py          # Pydantic models
│   ├── graph_queries.py   # Neo4j queries for visualization
│   └── qa_service.py      # RAG pipeline (vector search → expansion → LLM)
├── frontend/              # React UI
│   └── src/
│       ├── App.jsx        # Graph visualization + chat panel
│       └── index.css      # Dark theme styles
├── shared/utils/          # Shared library (LLM, Neo4j, prompts, constants)
└── app_kt/                # Detailed guides for backend & frontend
```
