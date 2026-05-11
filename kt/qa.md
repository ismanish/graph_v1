# qa.py and eval_qa.py — Q&A Interface and Evaluation

## Overview

`qa.py` is the third stage of the pipeline. It provides an interactive command-line Q&A session against the Neo4j knowledge graph built by `kg_generation_v1.py`. Questions are answered by:
1. Embedding the question and running a vector similarity search over ontology concept nodes.
2. **Document balancing**: capping nodes per document type (DOC_CAP=7) to prevent single-doc dominance.
3. **Graph expansion**: traversing 1-hop ontology neighbors via typed edges for the top vector-search nodes.
4. Fetching document-level summaries for matched + related concepts.
5. Assembling a rich context block (document overviews + concept-level facts + raw source passages + related concepts).
6. Calling `gpt-4o-mini` with a real estate analyst persona to synthesize a grounded answer.

Multi-turn conversation history is maintained across questions (last 10 messages).

`eval_qa.py` is the evaluation harness that runs 15 ground-truth questions through `qa.py`, judges answers via an LLM, and produces a scored table.

---

## qa.py — Module-Level Constants

| Constant | Value | Purpose |
|---|---|---|
| `TOP_K` | `20` | Number of ontology nodes retrieved by vector search per question |
| `PASSAGE_NODES` | `5` | Top N nodes that also include raw source passage text in the context |
| `EXPAND_NODES` | `10` | Only the top N vector-search nodes are used for 1-hop graph expansion |
| `MAX_RELATED` | `30` | Hard cap on total related nodes returned by graph expansion |
| `DOC_CAP` | `7` | Max vector-search nodes kept per document type — prevents single-doc dominance |

---

## qa.py — Functions

### `_doc_type_from_chapter(chapter)`

**Purpose**: Extracts the document-type prefix from a node's `chapter` attribute. Used to annotate each concept in the Q&A context with its source document.

**Parameters**:
- `chapter` (`str | list`) — the `chapter` field from a vector search result; may be a list because `merge_nodes` accumulates multiple chapter strings

**Returns**: `str` — document type label (e.g., `"Lease (FEDEX)"`, `"Appraisal"`, `"OM"`), or `"Document"` as default.

**Key logic**:
```python
if isinstance(chapter, list):
    chapter = chapter[0] if chapter else ""     # use first chapter entry
if isinstance(chapter, str) and " |" in chapter:
    return chapter.split(" |")[0].strip()       # "Lease (FEDEX) | ARTICLE 6: ..." -> "Lease (FEDEX)"
return "Document"
```

**Examples**:
```python
_doc_type_from_chapter("Lease (FEDEX) | ARTICLE 6: NET LEASE")  # -> "Lease (FEDEX)"
_doc_type_from_chapter(["Appraisal | SECTION 1", "OM | SECTION 2"])  # -> "Appraisal"
_doc_type_from_chapter("OM")  # -> "Document" (no " |" separator)
```

---

### `answer_question(question, client, neo4j_uri, neo4j_username, neo4j_password, history)`

**Purpose**: Full retrieval-augmented generation pipeline for one question turn.

**Signature**:
```python
async def answer_question(
    question: str,
    client: AsyncOpenAI,
    neo4j_uri: str,
    neo4j_username: str,
    neo4j_password: str,
    history: list,
) -> str
```

**Parameters**:
- `question` — user's natural language question
- `client` — async OpenAI client (used for both embedding and generation)
- `neo4j_uri/username/password` — Neo4j connection
- `history` — list of `{"role": ..., "content": ...}` dicts (last 10 messages from prior turns)

**Returns**: `str` — model-generated answer.

**Step-by-step logic**:

#### Step 1 — Vector search
```python
relevant_nodes = await query_with_string(
    neo4j_uri, neo4j_username, neo4j_password, question, client, top_k=TOP_K
)
```
Calls `generate_embedding(question)` then runs:
```cypher
CALL db.index.vector.queryNodes('node_embeddings', $top_k, $embeddings)
YIELD node, score
RETURN node.name AS name, node.node_id AS id, node.summary AS summary,
       node.chapter AS chapter, node.documents AS documents, score
```
Returns up to 20 records sorted by cosine similarity score (highest first).

If `relevant_nodes` is empty, returns a "no information found" message immediately.

#### Step 2 — Document balancing (DOC_CAP)

Caps the number of vector-search nodes kept per document type to prevent a single document from dominating the context. This is critical for cross-document questions where, without balancing, a highly relevant document (e.g., a 50-article FedEx lease) could consume all 20 result slots.

```python
DOC_CAP = 7  # max nodes per document type

grouped = defaultdict(int)
balanced = []
for node in relevant_nodes:
    doc = _doc_type_from_chapter(node.get("chapter", ""))  # e.g., "Lease (FEDEX)"
    if grouped[doc] < DOC_CAP:
        grouped[doc] += 1
        balanced.append(node)
relevant_nodes = balanced
```

**Example**: For a question about structural maintenance, vector search might return 12 FedEx nodes, 5 Amazon nodes, and 3 Appraisal nodes. After balancing with DOC_CAP=7: 7 FedEx + 5 Amazon + 3 Appraisal = 15 nodes with better document diversity.

#### Step 3 — Graph expansion (1-hop related nodes)

Expands the retrieval context by traversing 1-hop ontology neighbors of the top vector-search nodes via typed edges (e.g., `PAYS`, `OBLIGATES`, `MAINTAINS`). This surfaces concepts that are semantically connected in the knowledge graph but may not have been directly matched by vector search.

```python
EXPAND_NODES = 10   # only expand the top N vector-search nodes
MAX_RELATED = 30    # hard cap on total related nodes

expand_ids = node_ids[:EXPAND_NODES]
related_records = await retrieve_related_nodes(
    expand_ids, neo4j_uri, neo4j_username, neo4j_password, max_total=MAX_RELATED
)

# Deduplicate: skip nodes already in vector results or already seen
vector_id_set = set(node_ids)
seen_related = set()
deduped_related = []
for rec in related_records:
    rid = rec.get("related_id")
    if rid and rid not in vector_id_set and rid not in seen_related:
        seen_related.add(rid)
        deduped_related.append(rec)
```

**Key design**: The `retrieve_related_nodes` Cypher uses `[r]` (wildcard edge) with `NOT type(r) IN ['IS_PART_OF', 'INVOLVES']` to traverse all APOC-created typed edges while excluding taxonomy edges. This means it follows real semantic relationships like:
```
(Absolute Net Lease) -[:OBLIGATES]-> (FedEx Ground Package System)
(Base Rent Years 1-5) -[:ESCALATES_TO]-> (Base Rent Years 6-10)
(Security Deposit) -[:SECURES]-> (Base Rent Years 1-5)
```

#### Step 4 — Document summary lookup
```python
# Fetch doc summaries for union of vector-search + related node IDs
all_node_ids = node_ids + [r["related_id"] for r in deduped_related]
doc_summaries = await retrieve_doc_summaries_for_nodes(all_node_ids, ...)
```
Runs the Cypher:
```cypher
MATCH (doc:Document)-[:INVOLVES]->(n:ontology)
WHERE n.node_id IN $node_ids
  AND doc.summary IS NOT NULL AND doc.summary <> ''
RETURN DISTINCT doc.name AS doc_name, doc.summary AS doc_summary
ORDER BY doc.name
```
Returns a list of `{"doc_name": "Lease (FEDEX)", "doc_summary": "..."}` dicts — only Documents with non-empty summaries are returned.

#### Step 5 — Context assembly
Context is built as a list of string sections joined with `"\n\n"`:

**Document overviews** (prepended, one per document found):
```
=== Appraisal Document Overview ===
<doc.summary paragraph>

=== Lease (FEDEX) Document Overview ===
<doc.summary paragraph>
```

**Concept section header**:
```
=== Relevant Concepts ===
```

**Per-concept entries** (for each balanced node, skipping those with no summary):
```
**Absolute Net Lease** [Lease (FEDEX)] (relevance: 0.89)
FedEx lease is Absolute Net -- tenant assumes all structural maintenance including masonry walls and foundation
```
For the top 5 nodes (`i < PASSAGE_NODES`), up to 2 raw source passages are appended, each truncated to 300 characters:
```
Source passages:
ARTICLE 6: NET LEASE. This is an Absolute Net lease. Tenant shall be responsible for all costs, expenses, and obligations...
---
The Tenant's obligations under this Absolute Net lease shall include but not be limited to all structural maintenance...
```

**Related concepts via graph expansion** (if any deduped_related nodes exist):
```
=== Related Concepts (via graph relations) ===

**Foundation Stabilization** [Lease (FEDEX)] -- linked from **Absolute Net Lease** via REQUIRES (Absolute Net lease requires tenant to perform foundation stabilization)
Tenant must complete all foundation remediation work within the first 24 months of the lease term...
```

Each related concept entry shows:
- The related node's name and document type
- Which vector-search node it was linked from and via which relationship type
- The relationship summary (if available)
- The related node's summary

#### Step 6 — Prompt construction
```python
prompt = f"""Based on the following information extracted from real estate documents, answer the question clearly and precisely.

{context}

Question: {question}

Instructions:
- Cite which document (Appraisal, Lease, or OM) each fact comes from.
- Be precise with numbers: prices, dates, square footage, rent amounts.
- If documents appear to give conflicting information, note the discrepancy.
- Answer based only on the provided context. If the context is insufficient, say so explicitly."""
```

System prompt establishes the real estate analyst persona:
```python
system_prompt = (
    f"You are an expert real estate analyst answering due-diligence questions about {COLLECTION_NAME}. "
    "You have access to extracted facts from Appraisals, Leases, and Offering Memoranda. "
    "Always state which document a fact comes from. "
    "Be precise with financial figures, dates, and legal terms. "
    "If information from multiple documents is relevant, synthesize it coherently."
)
```

#### Step 7 — LLM call
```python
messages = [{"role": "system", "content": system_prompt}]
messages.extend(history)               # prior turns for multi-turn context
messages.append({"role": "user", "content": prompt})

response = await client.chat.completions.create(
    model=GPT4O_MINI,       # "gpt-4o-mini"
    messages=messages,
    max_tokens=1500,
    temperature=0.1,        # low temperature for factual precision
)
return response.choices[0].message.content
```

---

### `main()`

**Purpose**: Interactive REPL loop. Reads environment variables, initialises the OpenAI client, then loops on `input()` until the user types `quit`, `exit`, or `q`.

**Key logic**:
1. Validates that all four required env vars are present (`NEO4J_URI`, `NEO4J_USERNAME`, `NEO4J_PASSWORD`, `OPENAI_API_KEY`); exits if any are missing.
2. Maintains `history: list` across turns. After each turn, appends the question and answer as user/assistant messages. Trims history to the last 10 messages (`history[-10:]`) to avoid context overflow.
3. Prints `"Searching knowledge graph..."` before each `answer_question` call.
4. Handles `EOFError` and `KeyboardInterrupt` gracefully (prints "Goodbye!" and exits).

---

## eval_qa.py — Evaluation Harness

### Overview

`eval_qa.py` runs 15 ground-truth questions through the Q&A pipeline and scores each answer using an LLM judge. It produces a table of results and saves full details to `eval_results.json`.

### Ground-Truth Questions

15 questions across three categories:

| Category | ID Range | Count | Description |
|---|---|---|---|
| **Fact Retrieval** | C1-Q1 to C1-Q5 | 5 | Single-document fact extraction (GBA, lease expiry, security deposits, early access, taxes) |
| **Cross-Document** | C2-Q1 to C2-Q5 | 5 | Synthesis across multiple documents (rent comparison, tax consistency, roof maintenance differences, permitted use, GBA alignment) |
| **Analytical** | C3-Q1 to C3-Q5 | 5 | Reasoning over extracted facts (rent step-ups, break-even analysis, landmarks risk, credit risk from deposits, structural burden) |

Each question has an expected answer with specific facts and figures.

**Example questions with expected answers**:

**C1-Q3** (Fact Retrieval):
```
Q: "What is the required security deposit for the DHL lease, and in what form must it be paid?"
Expected: "Amount: $100,000. Form: not explicitly a Letter of Credit; payments via ACH transfer."
```

**C2-Q3** (Cross-Document):
```
Q: "How do the maintenance responsibilities for the building's roof differ between the Amazon and FedEx leases?"
Expected: "Amazon: tenant responsible for repair/replacement as part of initial build-out.
FedEx: must replace existing membrane with FM Global-rated TPO system within first 24 months."
```

**C3-Q4** (Analytical):
```
Q: "Based on the Security Deposit requirements, which tenant is perceived to have the lowest credit risk?"
Expected: "FedEx ($150,000 LOC) and Amazon ($217,240 LOC) both use Letters of Credit from
major institutions, indicating higher creditworthiness than DHL's $100,000 cash deposit."
```

### LLM Judge

All 15 question/expected/actual triples are batched into a single LLM judge call:

```python
judge_response = await client.chat.completions.create(
    model=GPT4O_MINI,
    messages=[{"role": "user", "content": JUDGE_PROMPT.format(questions_json=...)}],
    max_tokens=2000,
    temperature=0,
    response_format={"type": "json_object"},
)
```

The judge scores each answer:
- **PASS** (1.0): All key facts correct and present
- **PARTIAL** (0.5): Main conclusion correct but missing specific figures or details
- **FAIL** (0.0): Wrong conclusion or key facts missing/wrong

### Output

**Console table**:
```
============================================================
EVALUATION RESULTS -- 74 Amity Street
============================================================
 ID       Category         Verdict  Score   Note
------------------------------------------------------------
 C1-Q1    Fact Retrieval   PASS     1.0     Pipeline answer correctly provides GBA (5,431 SF)...
 C2-Q3    Cross-Document   PASS     1.0     Pipeline clearly explains Amazon's general roof...
 C3-Q4    Analytical       PASS     1.0     Pipeline correctly concludes FedEx and Amazon use LOC...
 C3-Q5    Analytical       FAIL     0.0     Pipeline states Amazon lease places greatest...
------------------------------------------------------------
 Total: 12.0 / 15.0  (80%)
 PASS: 10  PARTIAL: 4  FAIL: 1
============================================================
```

**JSON file** (`eval_results.json`): Full results including pipeline answers, expected answers, verdicts, scores, and notes for each question.

### Current Results (latest run)

| Score | % | PASS | PARTIAL | FAIL |
|---|---|---|---|---|
| 12.0/15 | 80% | 10 | 4 | 1 |

The single FAIL (C3-Q5) is about which lease places the greatest structural burden — the pipeline incorrectly attributes this to Amazon instead of FedEx's Absolute Net lease. The 4 PARTIALs are cases where the main conclusion is correct but specific figures are missing.

---

## Answer Quality Design Decisions

| Decision | Rationale |
|---|---|
| `TOP_K=20` | Cross-document synthesis requires nodes from multiple documents. With 6 documents, top_k=20 gives enough headroom for diverse document coverage |
| `DOC_CAP=7` | Prevents a single document type from dominating the context window. Without this, a dense document like the FedEx lease (50 articles) could consume all 20 result slots, starving other documents of representation. 7 per doc type ensures at least 2-3 document types appear in results for cross-document questions |
| `EXPAND_NODES=10` | Only the top 10 vector-search nodes are expanded via 1-hop graph traversal. Expanding all 20 would be too expensive and would surface too many tangentially related concepts |
| `MAX_RELATED=30` | Hard cap on total graph-expanded nodes prevents context explosion. In practice, 10 source nodes × ~3 neighbors each ≈ 30 is a natural ceiling |
| `PASSAGE_NODES=5` | Only top 5 nodes get raw passages to keep context size manageable while grounding the highest-relevance concepts |
| `temperature=0.1` | Low temperature for factual precision on financial/legal questions |
| `max_tokens=1500` | Sufficient for multi-document synthesis answers without truncating |
| Document summaries prepended | Provides high-level orientation before concept-level facts; helps the model frame its answer in the context of each document |
| Graph expansion via typed edges | Using `[r]` wildcard with taxonomy exclusion (not `[r:RELATED_TO]`) traverses all APOC-created semantic edges (`PAYS`, `OBLIGATES`, `MAINTAINS`, etc.), surfacing related concepts that vector search alone would miss |
| History trimmed to 10 | Balances multi-turn context with token budget; older turns are less likely to be relevant |
| `new_after_n_chars=500` in ingestion | Ensures dense documents like FedEx lease get per-article chunks, preventing detail loss during extraction (improved eval from 70% to 80%) |
