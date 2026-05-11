# kg_generation_v1.py — Knowledge Graph Construction

## Overview

`kg_generation_v1.py` is the second stage of the pipeline. It reads the JSON intermediates produced by `ingestion_v1.py`, builds a Neo4j knowledge graph with taxonomy nodes and ontology concept nodes, creates concept-to-concept and document-to-concept edges, then runs three-pass summarization and re-embeds all nodes on enriched summaries.

---

## Module-Level Globals and Configuration

```python
NEO4J_URI      = os.getenv("NEO4J_URI")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")
NEO4J_DBNAME   = os.getenv("NEO4J_DBNAME")
DATA_DIR       = os.getenv("DATA_DIR", "./data")
COLLECTION_NAME = "Real Estate Deal Pipeline"   # from .env
```

At import time the script attempts to load `data/.last_output.json`. If found, it logs the manifest's `book_name`. If not found, it logs a notice and sets `_manifest = None` — the actual data discovery is handled by `_scan_intermediate_dirs()`, not the manifest.

---

## `main()` — Full Execution Flow

The entry point orchestrates all steps in a fixed order. With the 74 Amity Street dataset (6 PDFs: Appraisal, 3 Leases, OM, Operating Statement) the concrete stats are:

### Step 1 — Clear database
```python
clear_db(NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD)
```
Wipes all nodes and relationships (`MATCH (n) DETACH DELETE n`).

### Step 2 — Discover intermediate directories
```python
all_deals = _scan_intermediate_dirs(DATA_DIR)
# Result: [("74 Amity Street", [appraisal_manifest, lease_amazon_manifest,
#           lease_dhl_manifest, lease_fedex_manifest, om_manifest, opstatement_manifest])]
```
Returns a list of `(deal_name, [pdf_manifests])` tuples. Each manifest is a dict with `stem`, `intermediate_dir`, `book_name`.

### Step 3 — Load chunks and stamp section labels
```python
for deal_name, pdf_manifests in all_deals:
    for m in pdf_manifests:
        chunks = json.load(open(os.path.join(idir, 'chunks.json')))
        chapter_dict = json.load(open(os.path.join(idir, 'chapter_dict.json')))
        doc_label = _derive_doc_label(m["stem"])
        for chunk in chunks:
            if chunk['metadata'].get('chapter'):
                # Tier 1: use chunk-level chapter from ingestion
                raw_chapter = chunk['metadata']['chapter']
            else:
                # Tier 2: fall back to page-level chapter_dict
                raw_chapter = chapter_dict.get(
                    str(chunk['metadata']['page_number'] - 1), m["book_name"]
                )
            chunk['metadata']['chapter'] = f"{doc_label} | {raw_chapter}" if raw_chapter else doc_label
```

The two-tier chapter resolution ensures:
- **Dense documents** (FedEx lease): chunk-level chapter from ingestion's text-scanning gives accurate per-article labels like "ARTICLE 6: NET LEASE"
- **Sparse documents** (OM, Operating Statement): no chunk-level chapter was set, so falls back to page-level chapter_dict

The `chapter` stamp is **always** `"{doc_label} | {raw_section}"`, e.g.:
- `"Appraisal | Four-Story Shell Building"`
- `"Lease (AMAZON) | SECTION 1: PREMISES AND TERM"`
- `"Lease (FEDEX) | ARTICLE 6: NET LEASE"`
- `"OM | SECTION 1"`
- `"Operating Statement | Revenue Projections"`

Global `chunk_order` indices are assigned across all chunks from all PDFs. Total for 74 Amity Street: **~237 chunks**.

### Step 4 — Build library_dict for taxonomy
```python
library_dict = {
    "Real Estate Deal Pipeline": {
        "74 Amity Street": [
            "Appraisal", "Lease (AMAZON)", "Lease (DHL)",
            "Lease (FEDEX)", "OM", "Operating Statement"
        ]
    }
}
```
L2 values are distinct `doc_label` strings, one per PDF.

### Step 5 — Create taxonomy graph
```python
create_taxonomy_graph(library_dict, NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD)
add_node_type_as_label(NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD)
```
Creates 8 taxonomy nodes: 1 Portfolio + 1 Deal + 6 Document. Also creates IS_PART_OF edges.

### Step 6 — Process all chunks concurrently
```python
sem = asyncio.Semaphore(50)
tasks = [wrapper_function_with_limit(sem, process_chunk, chunk, anthropic_client, embed_model)
         for chunk in chunks]
results = await tqdm_asyncio.gather(*tasks)
```
~237 `process_chunk` tasks run concurrently, throttled to 50 at a time. Uses `gpt-4o-mini` (high TPM). Result: raw nodes and relations before deduplication.

### Step 7 — Merge duplicate nodes
```python
merged_nodes = merge_nodes(nodes)
# ~1239 merged nodes (many raw nodes deduplicated by lowercase name)
```

### Step 8 — Write nodes and relations to Neo4j
```python
await batch_add_nodes_to_kg(merged_nodes, ...)           # ~1239 concept nodes
relations = update_relation_references(relations, original_nodes, merged_nodes)
await batch_add_relations_to_kg(relations, ...)          # concept-concept edges
```
Intermediate node/relation lists are also saved to `nodes.json` and `relations.json` in the first deal's first PDF intermediate directory.

### Step 9 — Link Document nodes to ontology nodes
```python
chapter_nodes = await retrieve_all_chapters(COLLECTION_NAME, ...)   # [Deal node]
for chapter_node in chapter_nodes:
    doc_nodes = await retrieve_lo_by_chapter(COLLECTION_NAME, chapter_node.node_name, ...)
    for doc_node in doc_nodes:      # [Appraisal, Lease (AMAZON), Lease (DHL), ...]
        doc_rels = link_doc_to_ontology_nodes(doc_node, merged_nodes)
        doc_relations.extend(doc_rels)
await batch_add_relations_to_kg(doc_relations, ...)
```
INVOLVES relations link each Document node to all ontology concepts that have matching chapter prefixes.

### Step 10 — Add ontology labels and create vector index
```python
add_node_type_as_label(NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD)
create_embeddings_index(NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD, EMBEDDING_DIM)
```

### Step 11 — Summarization
```python
await run_summaries(anthropic_client)
```
Three-pass summarization; see `create_recursive_summaries_direct` below.

### Step 12 — Re-embed on enriched summaries
```python
all_ont_nodes = await fetch_all_ontology_nodes(...)      # ~1239 nodes
embed_updates = await tqdm_asyncio.gather(*[_reembed(n) for n in all_ont_nodes])
drop_embeddings_index(...)
await update_node_embeddings(embed_updates, ...)
create_embeddings_index(...)
```
Drops the existing index, writes updated embeddings (computed from the post-summarization `name: summary` text), then rebuilds the vector index.

---

## Functions

### `create_taxonomy_graph(library_dict, uri, username, password)`

**Purpose**: Creates the Portfolio->Deal->Document taxonomy hierarchy in Neo4j using pure MERGE Cypher. No LLM calls. All taxonomy nodes get `node_type='taxonomy'`.

**Input format**:
```python
{
    "Real Estate Deal Pipeline": {                    # TAXONOMY_L0 = Portfolio
        "74 Amity Street": [                          # TAXONOMY_L1 = Deal
            "Appraisal", "Lease (AMAZON)",            # TAXONOMY_L2 = Document
            "Lease (DHL)", "Lease (FEDEX)",
            "OM", "Operating Statement"
        ]
    }
}
```

**Key logic**:

The function handles three shapes of `chapter_data` in the inner loop (str, list, dict) because the function was originally written for a more generic hierarchy. In the real estate use case, `chapter_data` is always a string (the deal name key), and `lo_lst` comes from `chapters.get(chapter_name)`:

```
book_name = "Real Estate Deal Pipeline"   (Portfolio)
chapters  = {"74 Amity Street": ["Appraisal", "Lease (AMAZON)", ...]}
  chapter_data = "74 Amity Street"          (Deal)
  lo_lst = chapters.get("74 Amity Street") = ["Appraisal", "Lease (AMAZON)", ...]
    lo_description = "Appraisal"            -> MERGE (lo:Document {name: "Appraisal"})
    lo_description = "Lease (AMAZON)"       -> MERGE (lo:Document {name: "Lease (AMAZON)"})
    lo_description = "Lease (DHL)"          -> MERGE (lo:Document {name: "Lease (DHL)"})
    lo_description = "Lease (FEDEX)"        -> MERGE (lo:Document {name: "Lease (FEDEX)"})
    lo_description = "OM"                   -> MERGE (lo:Document {name: "OM"})
    lo_description = "Operating Statement"  -> MERGE (lo:Document {name: "Operating Statement"})
```

Cypher patterns used (with labels from `.env`):
```cypher
MERGE (b:Portfolio {name: $book_name}) SET b.node_id = ..., b.node_type = 'taxonomy', ...
MERGE (c:Deal {name: $chapter_name})  SET c.node_id = ..., c.node_type = 'taxonomy', ...
MERGE (b)-[r:IS_PART_OF]->(c)
MERGE (lo:Document {name: $lo_name})  SET lo.node_id = ..., lo.node_type = 'taxonomy', ...
MERGE (c)-[r:IS_PART_OF]->(lo)
```

All operations use synchronous `GraphDatabase.driver`.

---

### `merge_nodes(nodes)`

**Purpose**: Deduplicates a flat list of `KGNode` objects by lowercase `node_name`. Merges metadata (documents, relations, chapters) from duplicate nodes into the first (canonical) occurrence. This is the mechanism that allows cross-document concepts to be linked to multiple Document nodes.

**Parameters**:
- `nodes` (`list[KGNode]`) — all raw nodes from all `process_chunk` calls

**Returns**: `list[KGNode]` — deduplicated list; canonical node IDs preserved.

**Key logic**:

```python
merged_nodes = {}   # dict: lowercase_name -> canonical KGNode
for node in nodes:
    node_name = node.node_name.lower()
    if node_name not in merged_nodes:
        # First occurrence becomes canonical
        merged_nodes[node_name] = node
        # Normalise chapter to list for accumulation
        node.chapter = [node.chapter] if isinstance(node.chapter, str) and node.chapter else []
    else:
        merged = merged_nodes[node_name]
        # Accumulate documents list
        if node.documents:
            merged.documents = (merged.documents or []) + node.documents
        # Accumulate relations list
        if node.relations:
            merged.relations = (merged.relations or []) + node.relations
        # Accumulate unique chapters
        new_chapters = node.chapter if isinstance(node.chapter, list) else (
            [node.chapter] if isinstance(node.chapter, str) and node.chapter else []
        )
        for ch in new_chapters:
            if ch not in (merged.chapter or []):
                merged.chapter.append(ch)
```

**CRITICAL behaviour**: A concept like "74 Amity Street" that appears in chunks from the Appraisal, Amazon Lease, and OM will end up with `chapter: ["Appraisal | Four-Story Shell Building", "Lease (AMAZON) | SECTION 1", "OM | SECTION 1"]`. This chapter list is later used by `link_doc_to_ontology_nodes()` to create INVOLVES edges to all three Document nodes.

---

### `process_chunk(chunk, llm_client, embedding_model, timeout=150)`

**Purpose**: Core LLM extraction function. Calls `structured_output_at_home` on a single text chunk to extract concept nodes and relationships, then generates an embedding for each node. Protected by a 150-second async timeout.

**Parameters**:
- `chunk` (`dict`) — one entry from `chunks.json` with `text` and `metadata` (including the stamped `chapter`)
- `llm_client` (`AsyncOpenAI`) — used for both LLM calls and embeddings
- `embedding_model` (`AsyncOpenAI`) — same client (historical parameter naming)
- `timeout` (`int`, default `150`) — seconds before `asyncio.TimeoutError`

**Returns**: `tuple[list[KGNode], list[KGRelation]]` — extracted nodes and intra-chunk relations.

**Key logic**:

1. **Prompt assembly**:
```python
prompt = NODE_GENERATION_TEMPLATE.format(
    text=chunk['text'],
    chapter=chunk['metadata']['chapter']   # e.g., "Lease (FEDEX) | ARTICLE 6: NET LEASE"
)
```

2. **LLM call** (wrapped in `asyncio.wait_for`):
```python
nodes_and_rels = await structured_output_at_home(
    prompt=prompt,
    client=llm_client,
    model=GPT4O_MINI,            # "gpt-4o-mini"
    output_type=EXAMPLE_NODES_AND_RELS
)
```
Returns a `NodesAndRels` Pydantic object with `.nodes` and `.relations`.

3. **Node construction**: For each extracted `Node`:
```python
kg_node = KGNode(
    node_name=node.node_name,
    chapter=chunk['metadata']['chapter'],   # stamped at chunk load time
    page_num=chunk['metadata']['page_number'],
    chunk_num=chunk['metadata']['chunk_order'],
    node_id=str(uuid.uuid4()),
    summary=node.summary,
    node_type='ontology',
    documents=[chunk['text']],              # raw source text stored on node
    label=node.label
)
embed_text = f"{kg_node.node_name}: {kg_node.summary}" if kg_node.summary else kg_node.node_name
kg_node.embeddings = await generate_embedding(embed_text, embedding_model)
```

4. **Relation construction**: For each extracted `Relationship`, searches `output_nodes` for matching source and target by exact `node_name`. If either is missing, the relation is silently dropped. Both matched nodes' `.relations` lists are updated.

5. **Timeout / error handling**: Returns `([], [])` on `asyncio.TimeoutError` or any other exception (with a warning log).

---

### `link_doc_to_ontology_nodes(doc_node, ontology_nodes)`

**Purpose**: Creates INVOLVES edges from a Document node to all ontology concept nodes that were extracted from that document. Purely synchronous — no LLM calls, no DB calls.

**Parameters**:
- `doc_node` (`KGNode`) — a Document taxonomy node (e.g., `node_name="Lease (FEDEX)"`)
- `ontology_nodes` (`list[KGNode]`) — the full merged node list

**Returns**: `list[KGRelation]` — one INVOLVES relation per matched ontology node.

**Key logic**:

```python
doc_name = doc_node.node_name        # e.g., "Lease (FEDEX)"
prefix   = doc_name + " |"           # "Lease (FEDEX) |"

for ont_node in ontology_nodes:
    chapters = ont_node.chapter      # list after merge_nodes
    matched = any(
        ch.startswith(prefix) or ch == doc_name
        for ch in chapters
    )
    if matched:
        rel = KGRelation(name="INVOLVES", ...)
        relations.append(rel)
```

Because `merge_nodes` accumulates all chapters as a list, a cross-document concept will have `chapter: ["Lease (AMAZON) | SECTION 1", "Lease (FEDEX) | ARTICLE 1", "OM | SECTION 2"]` and will be matched by the Amazon, FedEx, and OM Document nodes, resulting in three INVOLVES edges.

---

### `batch_add_relations_to_kg(relations, uri, username, password, debug=False)` (local definition)

**Purpose**: Adds a list of `KGRelation` objects to Neo4j, but only for relations where both source and target nodes already exist in the database.

Note: this function is defined locally in `kg_generation_v1.py` and has different behaviour from `databases.batch_add_relations_to_kg()`. It is the one called in `main()`.

**Key logic**:
1. Collects all unique source and target `node_id` values.
2. Checks existence in Neo4j in batches of 100.
3. Filters to only relations where both endpoints exist.
4. Processes valid relations in batches of 50, one relation at a time:
```cypher
MATCH (source) WHERE source.node_id = $source_id
MATCH (target) WHERE target.node_id = $target_id
CALL apoc.create.relationship(source, $rel_type, {
    source_node_name: ..., target_node_name: ..., summary: ...
}, target) YIELD rel
RETURN count(rel) as count
```
The relationship type is sanitised with `re.sub(r'[^a-zA-Z0-9_]', '_', rel.name).upper()`.

---

### `update_relation_references(relations, original_nodes, merged_nodes)`

**Purpose**: After `merge_nodes` deduplicates nodes, relation endpoints may still point to non-canonical (duplicate) node IDs. This function remaps all relation source/target IDs to the canonical merged node IDs.

**Parameters**:
- `relations` (`list[KGRelation]`) — all relations from all `process_chunk` calls
- `original_nodes` (`list[KGNode]`) — pre-merge node list (copied before merging)
- `merged_nodes` (`list[KGNode]`) — post-merge canonical node list

**Returns**: `list[KGRelation]` — same relations with updated `source_node_id` and `target_node_id`.

**Key logic**:
```python
original_name_to_id = {node.node_name.lower(): node.node_id for node in original_nodes}
merged_name_to_id   = {node.node_name.lower(): node.node_id for node in merged_nodes}

# Build mapping: original_id -> merged_canonical_id
for node in original_nodes:
    if node.node_id != merged_name_to_id[node.node_name.lower()]:
        node_id_mapping[node.node_id] = merged_name_to_id[node.node_name.lower()]

# Apply mapping
rel.source_node_id = node_id_mapping.get(rel.source_node_id, rel.source_node_id)
rel.target_node_id = node_id_mapping.get(rel.target_node_id, rel.target_node_id)
```

---

### `create_recursive_summaries_direct(book_name, neo4j_uri, neo4j_username, neo4j_password, anthropic_client)`

**Purpose**: Three-pass hierarchical summarization that populates the `summary` property of Document and Deal taxonomy nodes in Neo4j.

**Pass 1 — Section-level summaries** (for each Document, for each section within it):

```python
for doc_node in doc_nodes:   # [Appraisal, Lease (AMAZON), ..., Operating Statement]
    _, ont_nodes = await retrieve_ont_nodes_by_lo(book_name, deal_node.node_name, doc_node.node_name, ...)
    # Group ontology nodes by their section (chapter attribute)
    section_groups = {}
    for n in ont_nodes:
        sec = n.chapter if isinstance(n.chapter, str) else n.chapter[0]
        section_groups.setdefault(sec, []).append(n)
    # Summarize each section group (cap at 50 nodes per group)
    section_results = await tqdm_asyncio.gather(*section_tasks)
```

Each section task calls `summarize_nodes(section_center, sec_nodes[:50], ONT_NODE_SUMMARIZATION_PROMPT_TEMPLATE, GPT4O_MINI, client)`.

**Pass 2 — Document-level summary**:
```python
doc_summary = await summarize_nodes(
    doc_node, section_summary_nodes,
    CH_SUMMARIZATION_PROMPT_TEMPLATE, GPT4O_MINI, anthropic_client
)
await update_node_summary(doc_node.node_id, doc_summary, ...)
```

**Pass 3 — Deal-level summary**:
```python
deal_summary = await summarize_nodes(
    deal_node, doc_summary_nodes,
    CH_SUMMARIZATION_PROMPT_TEMPLATE, GPT4O, anthropic_client    # gpt-4o (not mini)
)
await update_node_summary(deal_node.node_id, deal_summary, ...)
```

Uses `GPT4O` ("gpt-4o") for the top-level deal summary, as it synthesizes across all six documents.

Concurrency is controlled by `asyncio.Semaphore(10)` around section-level tasks.

---

### `_scan_intermediate_dirs(data_dir)`

**Purpose**: Discovers all ingested PDF intermediate directories under `data/intermediate/`. Supports two directory layouts.

**Returns**: `list[tuple[str, list[dict]]]` — list of `(deal_name, [pdf_manifests])`.

**Layout detection**:
```
Deal-nested (new):   data/intermediate/<deal_folder>/<pdf_stem>/chunks.json
Flat / legacy:       data/intermediate/<pdf_stem>/chunks.json
```

Detection logic: if any top-level directory directly contains `chunks.json`, it is the flat/legacy layout. Otherwise, each top-level directory is treated as a deal folder.

- **Flat**: all PDF dirs assigned to one deal; deal name comes from `DEAL_NAME` env var.
- **Deal-nested**: deal name derived by `_folder_to_deal_name(dir.name)`.

---

### `_folder_to_deal_name(folder_name)`

**Purpose**: Converts a filesystem folder name to a human-readable deal name.

```python
"74_amity_street" -> "74 Amity Street"
"greenwich-portfolio" -> "Greenwich Portfolio"
```

Logic: `.replace("_", " ").replace("-", " ").title()`.

---

### `_derive_doc_label(stem)`

**Purpose**: Maps a PDF filename stem to a short document-type label used for section prefixing and taxonomy Document node naming.

**Parameters**: `stem` (`str`) — PDF filename without extension (e.g., `"74 Amity Street - Lease - FedEx"`)

**Returns**: `str` — label string.

| Condition | Label | Example |
|---|---|---|
| `"appraisal"` in lowercase stem | `"Appraisal"` | `"74 Amity Street - Appraisal"` -> `"Appraisal"` |
| `"offering"` or `" om"` in lowercase stem | `"OM"` | `"74 Amity Street - Offering Memorandum"` -> `"OM"` |
| `"operating statement"` or `"operating_statement"` in lowercase stem | `"Operating Statement"` | `"74 Amity Street - Operating Statement"` -> `"Operating Statement"` |
| `"lease"` in lowercase stem + known tenant name | `"Lease (TENANT)"` | `"74 Amity Street - Lease - FedEx"` -> `"Lease (FEDEX)"` |
| `"lease"` in lowercase stem, no tenant match | `"Lease"` | `"74 Amity Street - Lease"` -> `"Lease"` |
| `"memo"` in lowercase stem | `"Memo"` | |
| None of the above | Last segment, title-cased | `"74 Amity Street - Summary"` -> `"Summary"` |

**Multi-tenant detection**: For stems containing "lease", the function checks for known tenant names (`amazon`, `dhl`, `fedex`, `ups`, `usps`). If found, the label becomes `"Lease (TENANT_UPPER)"`. This ensures each tenant's lease gets a distinct Document taxonomy node:
```python
for tenant in ["amazon", "dhl", "fedex", "ups", "usps"]:
    if tenant in s:
        return f"Lease ({tenant.upper()})"
```

---

### `run_summaries(anthropic_client)`

**Purpose**: Thin async wrapper around `create_recursive_summaries_direct` that supplies the module-level Neo4j credentials and `COLLECTION_NAME`.

---

## Graph Schema After `main()` Completes

```
(:Portfolio {name: "Real Estate Deal Pipeline"})
    -[:IS_PART_OF]->
(:Deal {name: "74 Amity Street", summary: "<deal summary>"})
    -[:IS_PART_OF]->
(:Document {name: "Appraisal",          summary: "<appraisal summary>"})
(:Document {name: "Lease (AMAZON)",      summary: "<amazon lease summary>"})
(:Document {name: "Lease (DHL)",         summary: "<dhl lease summary>"})
(:Document {name: "Lease (FEDEX)",       summary: "<fedex lease summary>"})
(:Document {name: "OM",                  summary: "<om summary>"})
(:Document {name: "Operating Statement", summary: "<op statement summary>"})

(:Document) -[:INVOLVES]-> (:ontology {name: "...", chapter: [...], embeddings: [...]})
(:ontology) -[:<VERB_PHRASE>]-> (:ontology)   # concept-concept relations
```

**Vector index**: `node_embeddings` on `(:ontology).embeddings`, 1536-dim cosine similarity, used by `query_with_string()` in `qa.py`.

---

## Concurrency and Rate Limit Notes

- Chunk processing: `Semaphore(50)` — safe for `gpt-4o-mini`'s rate limits.
- Re-embedding: `Semaphore(20)` — embedding API has higher throughput than text generation.
- Section summarization: `Semaphore(10)` — conservative because summarization prompts can be large.
- All `process_chunk` calls are protected by a 150-second `asyncio.wait_for` timeout; timeouts return `([], [])`.
