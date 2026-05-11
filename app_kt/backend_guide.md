# Backend Guide — KG-RAG Visualization API

## Overview

The backend is a FastAPI server that sits between the React frontend and the existing KG-RAG pipeline (Neo4j + OpenAI). It exposes two endpoints:

1. `GET /api/graph` — Returns the full knowledge graph for initial visualization
2. `POST /api/ask` — Accepts a question, runs the RAG pipeline, and returns both the answer and graph metadata for visualization

## File Structure

```
api/
├── __init__.py          # Empty — makes api/ a Python package
├── models.py            # Pydantic request/response models
├── graph_queries.py     # Neo4j Cypher queries for graph data
├── qa_service.py        # RAG pipeline wrapper (vector search → expansion → LLM answer)
└── server.py            # FastAPI app, routes, CORS, session management
```

---

## File-by-File Breakdown

### `api/models.py` — Data Models

Defines the shape of all data flowing between backend and frontend.

**GraphNode** — Represents a single node in the knowledge graph:
```python
class GraphNode(BaseModel):
    id: str           # e.g. "node_abc123"
    name: str         # e.g. "Amazon.com Services LLC"
    label: str        # e.g. "Party", "Property", "Amount"
    node_type: str    # "taxonomy" (Portfolio/Deal/Section) or "ontology" (concept)
    summary: str      # e.g. "Amazon is the tenant occupying 5,431 SF at 74 Amity Street..."
    chapter: str      # e.g. "Lease | SECTION 1"
```

**GraphEdge** — Represents a relationship between two nodes:
```python
class GraphEdge(BaseModel):
    source: str          # source node ID
    target: str          # target node ID
    relation_type: str   # e.g. "PAYS", "LEASES_TO", "SELLS_FOR", "IS_PART_OF"
    summary: str         # e.g. "Amazon pays $434,480 annual base rent"
```

**Request/Response models:**
- `GraphResponse` — wraps `list[GraphNode]` + `list[GraphEdge]` for the `/api/graph` endpoint
- `AskRequest` — `{ question: str, session_id: Optional[str] }` sent by the chat panel
- `AskResponse` — `{ answer: str, vector_nodes: [...], expanded_nodes: [...], edges: [...] }` returned after RAG

**Real example — AskResponse for "What is Amazon's annual rent?":**
```json
{
  "answer": "Amazon's annual rent starts at $434,480 for the first five years...",
  "vector_nodes": [
    {"id": "node_x1", "name": "Base Rent (Amazon)", "label": "Amount", "node_type": "vector_hit", "summary": "Annual base rent of $434,480 ($80/SF)...", "chapter": "Lease | SECTION 1"}
  ],
  "expanded_nodes": [
    {"id": "node_y1", "name": "Amazon.com Services LLC", "label": "Party", "node_type": "expanded", "summary": "Tenant at 74 Amity Street...", "chapter": "Lease | SECTION 1"}
  ],
  "edges": [
    {"source": "node_x1", "target": "node_y1", "relation_type": "PAYS", "summary": "Amazon pays base rent"}
  ]
}
```

---

### `api/graph_queries.py` — Neo4j Graph Queries

Contains three functions that fetch graph data directly from Neo4j.

#### `fetch_taxonomy_graph()`

Retrieves the taxonomy skeleton — the structural hierarchy of the deal.

**Cypher query:**
```cypher
MATCH (a)-[r:IS_PART_OF]->(b)
RETURN a.node_id, a.name, labels(a), b.node_id, b.name, labels(b)
```

**What it returns for 74 Amity Street:**
```
Nodes:
  - Portfolio: "74 Amity Street Portfolio"    (taxonomy, label=Portfolio)
  - Deal: "74 Amity Street"                   (taxonomy, label=Deal)
  - Section: "Appraisal | Four-Story Shell.." (taxonomy, label=Appraisal)
  - Section: "OM | SECTION 1"                 (taxonomy, label=OM)
  - Section: "Lease | SECTION 1"              (taxonomy, label=Lease)
  ... (5-8 total taxonomy nodes)

Edges:
  - Deal --IS_PART_OF--> Portfolio
  - Section --IS_PART_OF--> Deal
```

These are the large blue/indigo nodes at the center of the full graph.

#### `fetch_sampled_ontology(limit=250)`

Returns the top 250 most-connected ontology (concept) nodes and all edges between them. This prevents loading all 2,165 nodes at once.

**How it works:**
1. Ranks ontology nodes by their edge count (degree), excludes IS_PART_OF and INVOLVES edges
2. Takes the top 250
3. Fetches all edges between those 250 nodes

**Real output for 74 Amity Street:** ~250 nodes including:
- Parties: "Amazon.com Services LLC", "FedEx Ground", "DHL Express", "Cushman & Wakefield"
- Properties: "74 Amity Street", "Premises at 74 Amity...", "Brooklyn Heights"
- Amounts: "Base Rent (Amazon)", "$1,900,000 Appraised Value", "Property Taxes 2013"
- Valuations: "Sales Comparison Approach", "Income Capitalization", "Final Value Opinion"
- Plus ~338 edges like PAYS, LEASES_TO, EMPLOYS, ANALYZES, SELLS_FOR

#### `fetch_edges_between(node_ids)`

Given a list of node IDs (from vector search results), finds all edges that connect them. Used during Q&A to show relationships between the retrieved nodes.

**Example:** If vector search returns nodes for "Base Rent", "Amazon", and "Lease Term", this query finds edges like:
- Amazon --PAYS--> Base Rent
- Base Rent --DEFINED_IN--> Lease Term

---

### `api/qa_service.py` — RAG Pipeline

This is the core intelligence layer. It mirrors `qa.py` but returns structured graph metadata alongside the answer.

**Pipeline steps (with real data):**

**Step 1 — Vector Search** (`query_with_string`, top_k=20):
```
Question: "What is Amazon's annual rent?"
→ Embeds question using text-embedding-3-small
→ Queries Neo4j vector index (cosine similarity, 1536 dims)
→ Returns top 20 matching nodes:
    1. "Base Rent (Amazon)"         score=0.91  chapter="Lease | SECTION 1"
    2. "Rent Escalation Schedule"   score=0.87  chapter="Lease | SECTION 1"
    3. "Amazon.com Services LLC"    score=0.84  chapter="Lease | SECTION 1"
    ...
```

**Step 2 — Document Balancing** (DOC_CAP=7):
Caps at 7 nodes per document type to prevent single-doc dominance:
```python
grouped = {"Lease": 0, "Appraisal": 0, "OM": 0}
# Ensures we get nodes from Lease AND Appraisal AND OM, not just 20 Lease nodes
```

**Step 3 — Graph Expansion** (1-hop, max 30 related nodes):
Takes the top 10 vector nodes and traverses all outgoing edges (except IS_PART_OF, INVOLVES):
```
"Base Rent (Amazon)" --PAYS--> "Amazon.com Services LLC"
"Base Rent (Amazon)" --DEFINED_IN--> "Lease Term (Years 1-5)"
"Rent Escalation"    --ESCALATES--> "Base Rent (Years 6-10)"
```
Returns up to 30 related nodes not already in the vector results.

**Step 4 — Context Assembly:**
Builds a text context from all retrieved + expanded nodes:
```
=== Lease Document Overview ===
This lease agreement between Amazon.com Services LLC and...

=== Relevant Concepts ===
**Base Rent (Amazon)** [Lease] (relevance: 0.91)
Annual base rent of $434,480 ($80/SF) for 5,431 SF...
Source passages:
"...Tenant shall pay annual base rent of $434,480.00..."

=== Related Concepts (via graph relations) ===
**Amazon.com Services LLC** [Lease] -- linked from Base Rent via PAYS
Amazon is the tenant occupying 5,431 SF at 74 Amity Street...
```

**Step 5 — LLM Answer** (gpt-4o-mini, temperature=0.1):
Sends context + question + system prompt to GPT, gets structured answer citing documents.

**What it returns to the frontend:**
```python
{
    "answer": "Amazon's annual rent is structured as follows:\n1. Years 1-5: $434,480 ($80/SF)...",
    "vector_nodes": [GraphNode(id="x1", name="Base Rent (Amazon)", ...)],     # 10-15 nodes
    "expanded_nodes": [GraphNode(id="y1", name="Amazon.com Services LLC", ...)], # 15-30 nodes
    "edges": [GraphEdge(source="x1", target="y1", relation_type="PAYS", ...)]  # 20-40 edges
}
```

**Key constants:**
| Constant | Value | Purpose |
|----------|-------|---------|
| `TOP_K` | 20 | Vector search candidates |
| `DOC_CAP` | 7 | Max nodes per document type |
| `EXPAND_NODES` | 10 | How many vector nodes get 1-hop expansion |
| `MAX_RELATED` | 30 | Cap on expansion results |
| `PASSAGE_NODES` | 5 | Top N nodes get raw text passages in context |

---

### `api/server.py` — FastAPI Application

The entry point that wires everything together.

**Startup:**
```python
@asynccontextmanager
async def lifespan(app: FastAPI):
    global openai_client
    openai_client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    yield
```
Creates the OpenAI client once at startup (shared across all requests).

**CORS Configuration:**
```python
allow_origins=["http://localhost:5173", "http://localhost:3000", "http://127.0.0.1:5173"]
```
The Vite dev server runs on port 5173 — CORS must allow it.

**GET /api/graph:**
```python
tax_nodes, tax_edges = await fetch_taxonomy_graph(...)    # ~8 taxonomy nodes
ont_nodes, ont_edges = await fetch_sampled_ontology(..., limit=250)  # ~250 ontology nodes
return GraphResponse(nodes=tax_nodes + ont_nodes, edges=tax_edges + ont_edges)
```
Returns ~258 nodes, ~338 edges for the initial full graph view.

**POST /api/ask:**
```python
result = await answer_with_metadata(question=req.question, ...)
# Update session history (keeps last 10 messages for follow-up context)
history.append({"role": "user", "content": req.question})
history.append({"role": "assistant", "content": result["answer"]})
```
Session management enables follow-up questions like "What about DHL?" after asking about Amazon.

---

## How to Run

```bash
# From the project root (graph_v1/)
uvicorn api.server:app --reload --port 8000
```

**Environment variables required (.env):**
```
OPENAI_API_KEY=sk-...
NEO4J_URI=neo4j+s://...
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=...
```

**API docs:** http://localhost:8000/docs (Swagger UI)

---

## Data Flow Summary

```
Frontend asks question
    ↓
POST /api/ask { question: "What is Amazon's rent?" }
    ↓
qa_service.answer_with_metadata()
    ├── query_with_string() → 20 vector search hits from Neo4j
    ├── Document balancing → cap 7 per doc type
    ├── retrieve_related_nodes() → 1-hop graph expansion (30 nodes)
    ├── fetch_edges_between() → edges among vector hits
    ├── Assemble context text
    └── GPT-4o-mini generates answer
    ↓
Returns: { answer, vector_nodes (orange), expanded_nodes (blue), edges }
    ↓
Frontend updates graph view + chat panel
```
