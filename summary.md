# KG-RAG System Overview

A Knowledge Graph-based Retrieval-Augmented Generation system for real estate document analysis.

---

## Architecture at a Glance

```
┌─────────────────────────────────────────────────────────────────────────────┐
│  PHASE 1: INGESTION (ingestion_v1.py)                                       │
│  PDFs → Page Images → TOC Extraction → PDF Partition → Chapter Mapping →    │
│  Image Description → Chunking                                               │
└─────────────────────────────────────────────────────────────────────────────┘
                                    ↓
┌─────────────────────────────────────────────────────────────────────────────┐
│  PHASE 2: KNOWLEDGE GRAPH BUILD (kg_generation_v1.py)                       │
│  Taxonomy Creation → Ontology Extraction → Node Merging → Neo4j Storage →   │
│  Recursive Summarization → Re-Embedding                                     │
└─────────────────────────────────────────────────────────────────────────────┘
                                    ↓
┌─────────────────────────────────────────────────────────────────────────────┐
│  PHASE 3: RETRIEVAL & Q&A (qa.py)                                           │
│  Vector Search → Document Balancing → 1-Hop Expansion → Context Assembly →  │
│  LLM Answer Generation                                                      │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## Phase 1: Document Ingestion

### 1.1 PDF Discovery

The system scans `data/<deal_folder>/` for PDF files. Each PDF is processed independently and outputs are stored in `data/intermediate/<deal_folder>/<pdf_stem>/`.

### 1.2 Page Image Extraction

Every page of the PDF is rendered as a base64-encoded JPEG image using `pdf2image`. These images serve two purposes:
- **TOC Extraction**: First few pages are sent to GPT-4o Vision to extract the table of contents
- **Visual Reference**: Used for image/table description later

```python
page_imgs = get_and_resize_page_img(pdf_path)  # Returns list of base64 images
```

Images are resized to control token usage while preserving readability.

### 1.3 Table of Contents (TOC) Extraction

GPT-4o Vision analyzes the first 1-5 pages to extract the document's structure as JSON:

```json
{
  "SECTION 1: PREMISES AND TERM": ["1.1. Description", "1.2. Term"],
  "SECTION 2: RENT AND SECURITY": ["2.1. Base Rent", "2.2. Security Deposit"],
  "SECTION 3: USE AND OCCUPANCY": ["3.1. Permitted Use"]
}
```

**Fallback Strategy**: If TOC extraction fails across multiple page ranges (0-3, 1-5, 3-8), the system asks the LLM to generate a plausible TOC based on the document title and type.

### 1.4 PDF Partitioning (Text & Element Extraction)

The `unstructured` library parses the PDF using the **hi_res strategy** with OCR:

```python
elements = partition_pdf(
    filename=pdf_path,
    strategy="hi_res",              # High-resolution parsing
    extract_images_in_pdf=True,     # Extract embedded images
    extract_image_block_types=["Image", "Table"],  # Capture tables as images
    extract_image_block_output_dir=image_dir,      # Save to disk
    token=HF_TOKEN                  # For layoutlm model access
)
```

This produces a list of `Element` objects (paragraphs, titles, tables, images) with metadata including page number and coordinates.

### 1.5 Chapter-to-Page Mapping

Each page is assigned to a chapter using **text-based pattern matching** against the extracted TOC. This step uses **zero API calls**.

**Three-Priority Matching Strategy**:

1. **Full Match**: Normalized chapter name found as substring in element text
   - `"ARTICLE 1: LEASED PREMISES"` matches element containing same text
   
2. **Prefix Match**: Article/Section number with word boundaries
   - `"article 1"` matches but won't false-trigger on `"$1.50"` or `"article 10"`
   - Uses regex: `\barticle\s*1\b`

3. **Tail Match**: Descriptive portion after the number
   - `"LEASED PREMISES"` (from `"ARTICLE 1: LEASED PREMISES"`) matches headings that omit numbering

**Gap Filling**: After matching, unmapped pages are filled using:
- Forward-fill (inherit from previous page)
- Neighbor-fill (if both neighbors have same chapter, fill middle)
- Backfill remaining with first chapter

### 1.6 Image & Table Description

Extracted images/tables (minimum 200px resolution) are sent to GPT-4o Vision for text description:

```python
for image_element in valid_images:
    base64_img = encode_image(image_element.metadata.image_path)
    description = await image_to_text([base64_img], prompt, client, GPT4O)
    image_element.metadata.text = description  # Attach description to element
```

Concurrency is controlled via semaphore (10 parallel requests) with exponential backoff on rate limits.

### 1.7 Chunking

Elements are grouped into chunks using `unstructured`'s title-based chunking:

```python
chunks = chunk_by_title(elements, max_characters=1500, new_after_n_chars=500)
```

**Chunk Assignment**: Each chunk is scanned against TOC patterns to assign its chapter. The chapter is then prefixed with a document type label derived from the filename:

| Filename | Label | Chunk Chapter |
|----------|-------|---------------|
| `74 Amity Street - Lease - Amazon.pdf` | `Lease (AMAZON)` | `Lease (AMAZON) \| SECTION 2: RENT` |
| `74 Amity Street - Appraisal.pdf` | `Appraisal` | `Appraisal \| CERTIFICATION` |

### 1.8 Output Files

Each PDF produces these intermediates:

```
data/intermediate/<deal>/<pdf_stem>/
  ├── chapter_dict.json   # Page number → chapter name mapping
  ├── chapter_lo.json     # Full TOC structure
  ├── chunks.json         # Text chunks with metadata (page, chapter)
  └── images/             # Extracted images and tables
```

---

## Phase 2: Knowledge Graph Construction

### 2.1 Taxonomy Creation (Structural Hierarchy)

The taxonomy is the **organizational skeleton** — it contains no facts, only structure. Created once per deal.

```
Portfolio (L0)
  └── Deal (L1)
        ├── Appraisal (L2)
        ├── Lease (AMAZON) (L2)
        ├── Lease (DHL) (L2)
        ├── Lease (FEDEX) (L2)
        ├── OM (L2)
        └── Operating Statement (L2)
```

| Level | Label | Purpose | Edge to Parent |
|-------|-------|---------|----------------|
| L0 | `taxonomy_l0` | Portfolio grouping | — |
| L1 | `taxonomy_l1` | Deal/Property | `IS_PART_OF` → L0 |
| L2 | `taxonomy_l2` | Document | `IS_PART_OF` → L1 |

Each taxonomy node stores a `summary` field (populated later during recursive summarization).

### 2.2 Ontology Extraction (Facts & Relations)

For each text chunk, GPT-4o-mini extracts structured knowledge using a detailed prompt template.

**Input**: A text chunk with chapter context
**Output**: Lists of nodes and relations

**Node Structure**:
```python
class KGNode:
    node_id: str          # UUID
    node_name: str        # "Base Rent Years 1-5"
    label: str            # "LeaseTerm", "Party", "Amount"
    summary: str          # "Tenant pays $434,480/year ($80.00/SF)"
    chapter: str          # "Lease (AMAZON) | SECTION 2"
    documents: List[str]  # Source text passages
    embedding: List[float]  # 1536-dim vector (added later)
```

**Relation Structure**:
```python
class KGRelation:
    source_node_name: str  # "Amazon"
    target_node_name: str  # "Base Rent Years 1-5"
    name: str              # "PAYS"
    summary: str           # "Amazon pays $434,480/year base rent"
```

**Concurrency**: 50 parallel chunk extractions with rate limiting.

### 2.3 Node Embeddings

Each node gets a 1536-dimensional embedding from `text-embedding-3-small`:

```python
embed_text = f"{node.node_name}: {node.summary}"
embedding = await generate_embedding(embed_text, client)
```

### 2.4 Node Merging (Deduplication)

The same concept often appears across multiple chunks and documents. `merge_nodes()` deduplicates by **case-insensitive name matching**:

```python
def merge_nodes(nodes):
    merged = {}
    for node in nodes:
        key = node.node_name.lower()
        if key not in merged:
            merged[key] = node
            node.chapter = [node.chapter]  # Convert to list
        else:
            existing = merged[key]
            existing.documents += node.documents    # Accumulate passages
            existing.relations += node.relations    # Accumulate relations
            if node.chapter not in existing.chapter:
                existing.chapter.append(node.chapter)  # Accumulate chapters
            # NOTE: summary is NOT merged — first occurrence wins
    return list(merged.values())
```

**What Gets Merged**:
| Field | Behavior |
|-------|----------|
| `node_name` | Key for matching (lowercased) |
| `summary` | **First occurrence kept** (others discarded) |
| `chapter` | Accumulated as list |
| `documents` | Accumulated |
| `relations` | Accumulated, IDs remapped to merged node |

**Result**: A node like `74 Amity Street` that appeared in all 6 documents becomes a single node with `chapter: ["Appraisal | ...", "Lease (AMAZON) | ...", "OM | ...", ...]`

### 2.5 Neo4j Storage

**Batch Node Creation**:
```cypher
CALL apoc.merge.node(['ontology'], {node_id: $id}, {name: $name, summary: $summary, ...})
```

**Batch Relation Creation**:
All ontology-to-ontology relations are stored with type `RELATED_TO`, with the semantic edge name stored as a property:
```cypher
MERGE (source)-[r:RELATED_TO]->(target)
SET r.type = "PAYS", r.summary = "Amazon pays $434,480/year"
```

### 2.6 Taxonomy ↔ Ontology Connection (INVOLVES Edges)

The `INVOLVES` relationship bridges taxonomy (documents) to ontology (facts):

```
Lease (AMAZON) ──INVOLVES──> Amazon.com Services LLC
Lease (AMAZON) ──INVOLVES──> Base Rent Years 1-5
Appraisal ──INVOLVES──> Market Value As Is
```

**Creation Logic** (`link_doc_to_ontology_nodes`):
- For each ontology node, check if its `chapter` list contains the document prefix
- Example: `chapter = ["Lease (AMAZON) | SECTION 2"]` → create `INVOLVES` edge from `Lease (AMAZON)` document node

**Why This Matters**:
- Enables document attribution in answers ("According to the Lease...")
- Merged nodes get linked to ALL documents they appeared in
- Supports cross-document queries

### 2.7 Recursive Summarization

Three-pass bottom-up summarization enriches taxonomy nodes:

**Pass 1 — Section Summaries**:
- Group ontology nodes by section within each document
- GPT-4o-mini summarizes each group (capped at 50 nodes per group)

**Pass 2 — Document Summaries**:
- Aggregate section summaries into a document-level summary
- Written back to the L2 taxonomy node

**Pass 3 — Deal Summary**:
- Aggregate all document summaries
- GPT-4o generates a comprehensive deal summary
- Written back to the L1 taxonomy node

### 2.8 Re-Embedding

After summarization completes, all ontology nodes are re-embedded with their (potentially enriched) summaries:

```python
all_nodes = await fetch_all_ontology_nodes(...)
for node in all_nodes:
    node.embedding = await generate_embedding(f"{node.name}: {node.summary}", client)

drop_embeddings_index(...)           # Remove old index
await update_node_embeddings(...)    # Batch update embeddings in Neo4j
create_embeddings_index(...)         # Rebuild vector index
```

---

## Phase 3: Retrieval & Q&A

### 3.1 Vector Search

The user's question is embedded and matched against ontology node embeddings using Neo4j's vector index:

```cypher
CALL db.index.vector.queryNodes('node_embeddings', $top_k, $question_embedding)
YIELD node, score
RETURN node.name, node.summary, node.chapter, score
```

Returns the top `TOP_K` (default: 50) most similar nodes ranked by cosine similarity.

### 3.2 Document Balancing

To prevent one document type from dominating the context, nodes are capped per document type:

```python
DOC_CAP = TOP_K  # Max nodes per document type
grouped = defaultdict(int)
balanced = []
for node in relevant_nodes:
    doc_type = extract_doc_type(node.chapter)  # "Lease (AMAZON)", "Appraisal", etc.
    if grouped[doc_type] < DOC_CAP:
        grouped[doc_type] += 1
        balanced.append(node)
```

### 3.3 Graph Expansion (1-Hop Neighbors)

The top `EXPAND_NODES` (default: 10) vector-search nodes are expanded by following their edges:

```cypher
MATCH (n:ontology)-[r]-(related:ontology)
WHERE n.node_id IN $node_ids
  AND NOT type(r) IN ['IS_PART_OF', 'INVOLVES']  # Exclude taxonomy edges
RETURN related.name, related.summary, type(r), r.summary
LIMIT $max_total
```

**Excluded Edges**: `IS_PART_OF` and `INVOLVES` are excluded because they would traverse back up to taxonomy nodes rather than discovering related facts.

**Deduplication**: Related nodes already in vector results are skipped.

### 3.4 Document Summary Retrieval

For all retrieved nodes (vector + expanded), fetch the parent document summaries via `INVOLVES` edges:

```cypher
MATCH (doc:taxonomy_l2)-[:INVOLVES]->(n:ontology)
WHERE n.node_id IN $node_ids
RETURN DISTINCT doc.name, doc.summary
```

### 3.5 Context Assembly

Three sources are combined into the LLM prompt:

1. **Document Summaries**: High-level overview of each relevant document
2. **Relevant Concepts**: Vector-search nodes with name, summary, source attribution, and relevance score
3. **Related Concepts**: Graph-expanded nodes with relation type and edge summary

### 3.6 LLM Answer Generation

GPT-4o-mini generates a grounded answer with document citations:

```python
system_prompt = "You are an expert real estate analyst..."
user_prompt = f"""
Based on the following information extracted from real estate documents:

{context}

Question: {question}

Instructions:
- Cite which document each fact comes from
- Be precise with numbers
- Note any discrepancies between documents
"""
```

---

## Key Files Reference

| File | Purpose |
|------|---------|
| `ingestion_v1.py` | PDF parsing, TOC extraction, chunking |
| `kg_generation_v1.py` | Node/relation extraction, merging, Neo4j storage, summarization |
| `qa.py` | CLI question answering |
| `api/qa_service.py` | Q&A with graph metadata for UI visualization |
| `shared/utils/databases.py` | Neo4j CRUD operations, vector search, index management |
| `shared/utils/llm.py` | Embedding generation, LLM calls, structured output parsing |
| `shared/utils/prompts.py` | Prompt templates for extraction and summarization |
| `shared/utils/entities.py` | Pydantic models for KGNode, KGRelation |

---

## Known Limitations & Potential Fixes

| Issue | Cause | Potential Fix |
|-------|-------|---------------|
| **Summary overwrites during merge** | `merge_nodes` keeps only first summary | Concatenate summaries or use LLM to synthesize |
| **Generic node names cause incorrect merging** | LLM extracts "Base Rent Years 1-5" for all tenants | Prompt LLM to include tenant prefix in node names |
| **Low-ranking relevant nodes** | Embedding semantic gap between query and node | Hybrid search (vector + keyword), increase TOP_K, or enrich node text with synonyms |
