# Real Estate Knowledge Graph Pipeline — Full Technical Explanation

---

## 1. Project Overview

This is a multi-document ingestion and question-answering pipeline purpose-built for real estate due diligence. It takes a folder of real estate PDFs — Appraisals, Leases, Offering Memoranda, Operating Statements — runs them through OCR and LLM extraction, and builds a structured Neo4j knowledge graph that supports cross-document questions.

The pipeline was tested on **74 Amity Street**, a four-story shell building in New Haven, CT. Six PDFs were ingested:

- `74 Amity Street - Appraisal.pdf` — formal MAI appraisal valuing the property at $1.9M
- `74 Amity Street - Lease - Amazon.pdf` — 15-year triple-net lease with Amazon.com Services LLC
- `74 Amity Street - Lease - DHL.pdf` — lease with DHL Express
- `74 Amity Street - Lease - FedEx.pdf` — "Absolute Net" lease with FedEx (50 articles across 14 pages)
- `74 Amity Street - Offering Memorandum.pdf` — offering memorandum with the $1.9M asking price
- `74 Amity Street - Operating Statement.pdf` — stabilized revenue projections

After ingestion, the pipeline can answer questions like "Which tenant offers the highest base rent, and how do their security deposits compare?" — synthesizing facts from all six documents in one coherent, source-attributed answer.

The four main scripts run in order:

```
python ingestion_v1.py        # Step 1: PDF -> chunked JSON intermediates
python kg_generation_v1.py    # Step 2: JSON -> Neo4j knowledge graph + embeddings
python qa.py                  # Step 3: Interactive Q&A against the graph
python eval_qa.py             # Step 4: Automated evaluation (15 questions, LLM judge)
```

---

## 2. Key Concepts

### Knowledge Graph

A knowledge graph stores information as nodes (things) and edges (relationships between things). In Neo4j, both nodes and edges can carry properties. In this pipeline the graph has two conceptually distinct layers: a taxonomy layer and an ontology layer.

### Taxonomy Layer

The taxonomy is the hand-structured skeleton of the graph. It is built deterministically from PDF filenames — no LLM is involved. Its job is to give the graph navigational structure: what collection does this belong to, what deal, what document type.

The hierarchy is three levels deep:

```
Portfolio  ->  Deal  ->  Document
```

The label names (Portfolio, Deal, Document) are configurable via environment variables `TAXONOMY_L0`, `TAXONOMY_L1`, `TAXONOMY_L2`. For the 74 Amity Street run they are exactly those three strings.

For the 74 Amity Street run the taxonomy looks like:

```
(Portfolio {name: "Real Estate Deal Pipeline"})
    -[:IS_PART_OF]->
(Deal {name: "74 Amity Street"})
    -[:IS_PART_OF]->
(Document {name: "Appraisal"})
(Document {name: "Lease (AMAZON)"})
(Document {name: "Lease (DHL)"})
(Document {name: "Lease (FEDEX)"})
(Document {name: "OM"})
(Document {name: "Operating Statement"})
```

Deal name is derived from the folder name `74_amity_street` by title-casing. Document labels are derived from PDF filename stems by `_derive_doc_label()`:
- Stems containing "appraisal" -> `"Appraisal"`
- Stems containing "offering" or " om" -> `"OM"`
- Stems containing "operating statement" -> `"Operating Statement"`
- Stems containing "lease" -> `"Lease"` or `"Lease (TENANT)"` for multi-tenant deals (e.g., "Lease - Amazon" -> `"Lease (AMAZON)"`, "Lease - FedEx" -> `"Lease (FEDEX)"`)
- Stems containing "memo" -> `"Memo"`
- Fallback: last segment after splitting on dashes/underscores, title-cased

### Ontology Layer

The ontology layer is the searchable detail layer. For every chunk of PDF text, GPT-4o-mini is called to extract named entities and relationships: parties, dollar amounts, lease clauses, dates, obligations, property attributes. Each extracted item becomes an ontology node.

Ontology nodes carry LLM-generated summaries, the document section they came from, their source text passages, and a 1536-dimensional embedding vector.

### Embeddings

Each ontology node gets a 1536-dimensional float vector computed by OpenAI's `text-embedding-3-small` model. The text encoded is `"{node_name}: {summary}"` — concatenating the entity name with its factual summary so the vector captures both what the entity is and what it means in context.

Embeddings are computed twice:
- Initially, right after LLM extraction, on raw extraction summaries.
- After bottom-up summarization runs and enriches those summaries, all embeddings are recomputed so vector search reflects the enriched semantic meaning.

### Vector Index

Neo4j's built-in vector index (`node_embeddings`) indexes all ontology node embeddings under cosine similarity. When a user asks a question, the question is embedded with the same model and the top-K nearest ontology nodes are retrieved. The index is created, dropped, and rebuilt as needed by `create_embeddings_index()` and `drop_embeddings_index()` in `databases.py`.

### Two-Layer Graph Architecture

The taxonomy gives structure and navigation (what document does this concept belong to?). The ontology gives searchable detail (what does this lease term actually say?). `INVOLVES` edges connect them: each Document node points to every ontology concept that appears anywhere in that document.

When a concept (like "74 Amity Street") appears in multiple documents (Lease, OM, Appraisal), after merging it becomes one node with a `chapter` list containing entries from all documents. The `link_doc_to_ontology_nodes()` function then creates INVOLVES edges from each matching Document node to that single merged concept node. This is what makes cross-document synthesis possible.

### Bottom-Up Summarization

After all ontology nodes are written to Neo4j, the pipeline runs a three-pass summarization:

- **Pass 1**: For each Document, group its INVOLVES-linked concepts by section (e.g., "Lease (FEDEX) | ARTICLE 6: NET LEASE"). For each section group (capped at 50 nodes), GPT-4o-mini synthesizes a paragraph.
- **Pass 2**: The section paragraphs for a Document are fed into GPT-4o-mini again to produce a single Document-level summary, which is written back to the Document node in Neo4j.
- **Pass 3**: All Document summaries for a Deal are fed into GPT-4o to produce a Deal-level summary, written to the Deal node.

This pyramid structure ensures that fine details (individual lease clauses) are preserved at the ontology level, while high-level context (what this whole document is about) is available on taxonomy nodes for Q&A context injection.

### Re-Embedding After Summarization

Initial embeddings are computed on raw extraction summaries like "Year 1-5: $434,480/year ($80/sf)". After summarization, the summary on that node may be enriched to "Base rent under the 15-year Amazon NNN lease starts at $434,480 per year ($80/sf) for years 1-5, escalating in five-year steps to $624,565 per year ($115/sf) for years 11-15." The enriched text better represents the concept's meaning in context.

After `run_summaries()` completes, all ontology nodes are fetched, their embeddings recomputed on the enriched summaries, the old vector index is dropped, embeddings are batch-written back to Neo4j, and the index is rebuilt. Vector search now reflects the enriched semantic meaning.

---

## 3. Architecture and Data Flow

```
data/74_amity_street/
    74 Amity Street - Appraisal.pdf
    74 Amity Street - Lease - Amazon.pdf
    74 Amity Street - Lease - DHL.pdf
    74 Amity Street - Lease - FedEx.pdf
    74 Amity Street - Offering Memorandum.pdf
    74 Amity Street - Operating Statement.pdf
        |
        v
ingestion_v1.py (per PDF)
    - render page images (pdf2image / pymupdf)
    - GPT-4o reads TOC pages -> section structure as JSON
    - partition_pdf(strategy="hi_res") -> elements (Title, Text, Image, Table)
    - extract_chapter_from_elements() -> page->section mapping (0 API calls)
    - GPT-4o describes images/tables
    - chunk_by_title(max_characters=1500, new_after_n_chars=500) -> chunks
    - Chunk-level chapter assignment: scan each chunk's text against TOC
      patterns, write matched chapter into chunk['metadata']['chapter']
        |
        v
data/intermediate/74_amity_street/
    74 Amity Street - Appraisal/
        chunks.json         (chunks with optional metadata.chapter)
        chapter_dict.json   {page_num: "SECTION NAME"}
        chapter_lo.json     (TOC structure)
        images/
    74 Amity Street - Lease - Amazon/
        chunks.json, chapter_dict.json, chapter_lo.json, images/
    74 Amity Street - Lease - DHL/
        ...
    74 Amity Street - Lease - FedEx/
        ...
    74 Amity Street - Offering Memorandum/
        ...
    74 Amity Street - Operating Statement/
        ...
    (~237 total chunks across 6 PDFs)
        |
        v
kg_generation_v1.py
    - _scan_intermediate_dirs() discovers deal-nested layout
    - _derive_doc_label() maps stems to "Appraisal", "Lease (AMAZON)",
      "Lease (DHL)", "Lease (FEDEX)", "OM", "Operating Statement"
    - stamps every chunk's chapter: if chunk has metadata.chapter from
      ingestion, use it; otherwise fall back to chapter_dict page lookup
    - Final stamp: "DocLabel | SECTION NAME"
    - build library_dict -> create_taxonomy_graph() -> 8 taxonomy nodes
    - process_chunk() x 237 (concurrency=50, model=gpt-4o-mini):
        -> raw ontology nodes extracted
    - merge_nodes(): deduplicate by lowercase name -> ~1239 unique concept nodes
    - batch_add_nodes_to_kg() -> write nodes to Neo4j
    - update_relation_references() + batch_add_relations_to_kg()
        -> concept-concept RELATED_TO edges
    - link_doc_to_ontology_nodes() x 6 documents
        -> INVOLVES edges (Document->concept)
    - create_embeddings_index(): vector index on 1239 x 1536 dims
    - create_recursive_summaries_direct():
        Pass 1: section-group summaries (gpt-4o-mini)
        Pass 2: document summaries (gpt-4o-mini) -> stored on Document nodes
        Pass 3: deal summary (gpt-4o) -> stored on Deal node
    - re-embed all 1239 nodes on enriched summaries
    - drop index -> batch write embeddings -> rebuild index
        |
        v
Neo4j (AuraDB):
    Taxonomy:   1 Portfolio + 1 Deal + 6 Document nodes   = 8 nodes
    Ontology:   ~1239 merged concept nodes
    Edges:      concept-concept (RELATED_TO)
                INVOLVES (Document->concept)
    Vector index: node_embeddings (cosine, 1536 dims)
        |
        v
qa.py
    - embed question -> vector search top-20 nodes
    - DOC_CAP=7: cap nodes per document type to prevent single-doc dominance
    - graph expansion: 1-hop traversal of top-10 nodes via typed edges
      (excludes IS_PART_OF / INVOLVES taxonomy edges)
    - retrieve Document summaries for matched + related nodes' parent Documents
    - build prompt: doc overviews + concept entries + related concepts
    - gpt-4o-mini -> cross-document answer with source citations
        |
        v
eval_qa.py
    - 15 ground-truth questions across 3 categories:
      Fact Retrieval (5), Cross-Document (5), Analytical (5)
    - runs each question through qa.py pipeline
    - batched LLM judge (gpt-4o-mini) scores PASS/PARTIAL/FAIL
    - prints scored table, saves eval_results.json
    - current score: 12.0/15 (80%)
```

---

## 4. Graph Schema — Exact Current State

### Taxonomy Nodes

These eight nodes form the skeleton. All are created by `create_taxonomy_graph()` using MERGE so they are idempotent.

```
(Portfolio {
    name: "Real Estate Deal Pipeline",
    node_type: "taxonomy",
    node_id: "<uuid>"
})
    -[:IS_PART_OF]->
(Deal {
    name: "74 Amity Street",
    node_type: "taxonomy",
    summary: "<GPT-4o-generated deal-level summary>",
    taxonomy_order: 0
})
    -[:IS_PART_OF]->
(Document {name: "Appraisal",            node_type: "taxonomy", summary: "..."})
(Document {name: "Lease (AMAZON)",        node_type: "taxonomy", summary: "..."})
(Document {name: "Lease (DHL)",           node_type: "taxonomy", summary: "..."})
(Document {name: "Lease (FEDEX)",         node_type: "taxonomy", summary: "..."})
(Document {name: "OM",                    node_type: "taxonomy", summary: "..."})
(Document {name: "Operating Statement",   node_type: "taxonomy", summary: "..."})
```

Note: Label names `Portfolio`, `Deal`, `Document` come from `TAXONOMY_L0`, `TAXONOMY_L1`, `TAXONOMY_L2` env vars respectively.

Every taxonomy node also gets an `ontology` label added by `add_node_type_as_label()` — this stamps each node's `node_type` string as a Neo4j label in addition to its structural label, so Cypher queries can filter by `:ontology`.

### Ontology Nodes

Ontology nodes carry the LLM-extracted knowledge. Example for Amazon:

```
(Party:ontology {
    name:      "Amazon.com Services LLC",
    summary:   "Tenant at 74 Amity Street; Delaware LLC obligated under a 15-year
                triple-net lease commencing January 1, 2024, with base rent starting
                at $434,480/year ($80/sf) escalating through year 15 to $624,565/year.",
    chapter:   ["Lease (AMAZON) | SECTION 1: PREMISES AND TERM",
                "Lease (AMAZON) | SECTION 2: RENT AND SECURITY",
                "OM | SECTION 1"],
    page_num:  2,
    documents: ["TENANT: Amazon.com Services LLC, a Delaware Limited Liability Company..."],
    embeddings: [0.023, -0.011, ...],   <- 1536 floats, recomputed after summarization
    node_type: "ontology",
    node_id:   "<uuid>"
})
```

The `chapter` field is a list because `merge_nodes()` accumulates all sections a concept appears in across every document. A concept seen once in the Lease and twice in the OM will have three entries.

The `label` field (Party, Amount, LeaseTerm, Property, Valuation, Date, Obligation, Condition, Zoning, Insurance, RentEscalation) comes from GPT-4o-mini at extraction time. It becomes a Neo4j node label via APOC's `apoc.merge.node()` call in `batch_add_nodes_to_kg()`.

### INVOLVES Edges

INVOLVES edges connect Document taxonomy nodes to ontology concept nodes. They are created by `link_doc_to_ontology_nodes()` using pure string matching — no LLM involved.

```
(Document {name: "Lease (AMAZON)"}) -[:INVOLVES]-> (Party {name: "Amazon.com Services LLC"})
(Document {name: "OM"})             -[:INVOLVES]-> (Party {name: "Amazon.com Services LLC"})
```

Matching rule: a concept is linked to Document `X` if any entry in its `chapter` list starts with `"X |"` or equals `"X"` exactly. Since the chapter stamp applied during chunk loading prefixes every section with the doc label ("Lease (AMAZON) | SECTION 2: RENT AND SECURITY"), this is deterministic and correct.

### Concept-Concept Edges

Within-chunk concept-concept relationships are extracted by GPT-4o-mini and stored as typed edges via APOC. The relationship type is sanitised from the extracted verb phrase. Example:

```
(Party {name: "Amazon.com Services LLC"})
    -[:PAYS {summary: "Amazon pays $434,480/year base rent for years 1-5"}]->
(LeaseTerm {name: "Base Rent Years 1-5"})
```

---

## 5. Step-by-Step Pipeline Walk-through with 74 Amity Street Examples

### Phase A: Ingestion (ingestion_v1.py)

**Step A1 — Discover deal folders.**
`main()` scans `DATA_DIR` (defaults to `./data`) for non-hidden subdirectories excluding `intermediate`. It finds `74_amity_street/` and collects its six PDFs.

**Step A2 — Per-PDF: extract page images.**
`get_and_resize_page_img()` renders each PDF page to a JPEG base64 string. If `MAX_PAGES > 0` (as set in .env), processing truncates to that many pages; `MAX_PAGES=0` means all pages.

**Step A3 — Extract table of contents.**
`get_table_of_content()` sends the TOC page images (configured by `TOC_PAGE_RANGE` in .env) to GPT-4o with `TOC_EXTRACT_TEMPLATE`. The model returns a JSON array of section dicts. For the FedEx lease this might look like:

```json
[
  {"ARTICLE 1: LEASED PREMISES": ["1.1 Location"]},
  {"ARTICLE 2: TERM": ["2.1 Commencement", "2.2 Early Possession"]},
  {"ARTICLE 6: NET LEASE": ["6.1 Absolute Net"]},
  {"ARTICLE 7: INSURANCE": ["7.1 Property Insurance"]},
  ...
]
```

If the TOC extraction fails for one page range, `get_table_of_content()` tries alternative ranges (0-3, 1-5, 3-8), then falls back to asking GPT-4o to infer a structure from the document title, then finally falls back to a minimal single-section TOC.

**Step A4 — Partition PDF (hi_res OCR).**
`partition_pdf()` from the `unstructured` library runs layout analysis using a HuggingFace hi-res model (authenticated via `HF_TOKEN`). It returns a flat list of elements: Title, NarrativeText, Table, Image, Header, etc.

**Step A5 — Build page-to-section mapping.**
`extract_chapter_from_elements()` scans all elements using a three-priority matching strategy against the TOC section names:

1. **Full normalized match**: the full chapter name (lowercased, punctuation removed) is a substring of the element text
2. **Prefix match**: "article 1" / "section 2" style prefix matched with word boundaries to avoid false matches on numbers like "$1.50"
3. **Tail match**: the descriptive part after the numbering (e.g., "leased premises" from "ARTICLE 1: LEASED PREMISES") found as substring in shorter elements

After matching, forward-fill -> neighbor-fill -> backfill remaining Nones with the first detected chapter so no page is ever unmapped.

For the FedEx lease, `chapter_dict.json` looks like:

```json
{
  "0": "ARTICLE 1: LEASED PREMISES",
  "1": "ARTICLE 1: LEASED PREMISES",
  "2": "ARTICLE 3: RENT",
  "5": "ARTICLE 6: NET LEASE",
  "7": "ARTICLE 10: REPAIRS AND MAINTENANCE"
}
```

**Step A6 — Describe images and tables.**
For each extracted Image element with resolution above 200px, GPT-4o is called with `BOOK_IMAGE_TO_TEXT_TEMPLATE`. The returned description is stored in the element's metadata so it becomes searchable text in the chunks.

**Step A7 — Chunk by title with heading-aware splitting.**
`chunk_by_title(elements, max_characters=1500, new_after_n_chars=500)` groups the flat element list into chunks. The two parameters work together:

- `new_after_n_chars=500`: starts a new chunk at the next Title element after the current chunk exceeds 500 characters. This is the **key parameter for dense documents** — it prevents multiple articles from being merged into one chunk.
- `max_characters=1500`: hard cap; if no Title element appears within 1500 characters, force-splits.

**Why this matters for FedEx**: The FedEx lease has 50 articles across 14 pages. With the old `max_characters=500` alone, articles 6+7 would merge into a single chunk, causing the LLM to drop detail from one — specifically Article 6 ("ABSOLUTE NET"), the $150K LOC, and the TPO roof spec. With `new_after_n_chars=500`, each article gets its own chunk because headings trigger splits once the 500-char threshold is crossed. Sparse documents (OM, Appraisal) are unaffected since they lack frequent headings.

**Step A8 — Chunk-level chapter assignment.**
After chunking, each chunk's text is scanned against the TOC patterns to assign the most specific chapter. This replaces the page-level `chapter_dict` lookup for cases where multiple sections appear on the same page. The matching uses the same `_normalize()` and pattern-matching logic as Step A5:

```python
toc_patterns = []
for chap in toc.keys():
    norm_full = _normalize(chap)
    prefix_re = ...  # "article 1" word-boundary regex
    tail_norm = ...  # descriptive tail after numbering
    toc_patterns.append((chap, norm_full, prefix_re, tail_norm))

for chunk in chunk_dicts:
    text_norm = _normalize(chunk['text'])
    for chap, norm_full, prefix_re, tail_norm in toc_patterns:
        if norm_full in text_norm: matched_chapter = chap
        elif prefix_re and prefix_re.search(text_norm): matched_chapter = chap
        elif tail_norm and tail_norm in text_norm: matched_chapter = chap
    if matched_chapter:
        chunk['metadata']['chapter'] = matched_chapter
```

For a FedEx chunk containing "ARTICLE 6: NET LEASE. This is an Absolute Net lease...", the chunk gets `metadata.chapter = "ARTICLE 6: NET LEASE"` directly from text matching, regardless of which page it's on.

**Step A9 — Write outputs.**
`chunks.json`, `chapter_dict.json`, `chapter_lo.json`, and extracted images are written to `data/intermediate/74_amity_street/<pdf_stem>/`. A `.last_output.json` manifest is written to `data/` for backward compatibility.

---

### Phase B: Taxonomy Creation (kg_generation_v1.py: create_taxonomy_graph)

`main()` in `kg_generation_v1.py` calls `_scan_intermediate_dirs()`, which detects the deal-nested layout (because the top-level dirs under `intermediate/` contain sub-directories with `chunks.json`, not `chunks.json` directly). It returns:

```python
[("74 Amity Street", [
    {"stem": "74 Amity Street - Appraisal",           "intermediate_dir": "...", "book_name": "..."},
    {"stem": "74 Amity Street - Lease - Amazon",       "intermediate_dir": "...", "book_name": "..."},
    {"stem": "74 Amity Street - Lease - DHL",          "intermediate_dir": "...", "book_name": "..."},
    {"stem": "74 Amity Street - Lease - FedEx",        "intermediate_dir": "...", "book_name": "..."},
    {"stem": "74 Amity Street - Offering Memorandum",  "intermediate_dir": "...", "book_name": "..."},
    {"stem": "74 Amity Street - Operating Statement",  "intermediate_dir": "...", "book_name": "..."},
])]
```

`_derive_doc_label()` maps each stem to its short label:
- `"74 Amity Street - Appraisal"` -> contains "appraisal" -> `"Appraisal"`
- `"74 Amity Street - Lease - Amazon"` -> contains "lease" + "amazon" -> `"Lease (AMAZON)"`
- `"74 Amity Street - Lease - DHL"` -> contains "lease" + "dhl" -> `"Lease (DHL)"`
- `"74 Amity Street - Lease - FedEx"` -> contains "lease" + "fedex" -> `"Lease (FEDEX)"`
- `"74 Amity Street - Offering Memorandum"` -> contains "offering" -> `"OM"`
- `"74 Amity Street - Operating Statement"` -> contains "operating statement" -> `"Operating Statement"`

The library dict assembled for `create_taxonomy_graph()` is:

```python
{
  "Real Estate Deal Pipeline": {
    "74 Amity Street": [
      "Appraisal", "Lease (AMAZON)", "Lease (DHL)",
      "Lease (FEDEX)", "OM", "Operating Statement"
    ]
  }
}
```

`create_taxonomy_graph()` uses synchronous Neo4j MERGE statements to write all taxonomy nodes and `IS_PART_OF` relationships.

---

### Phase C: Chunk Loading and Chapter Stamping

When loading chunks from disk, `kg_generation_v1.py` applies a two-tier chapter resolution:

```python
for chunk in chunks:
    if chunk['metadata'].get('chapter'):
        # Tier 1: use chunk-level chapter from ingestion's text-scanning
        raw_chapter = chunk['metadata']['chapter']
    else:
        # Tier 2: fall back to page-level chapter_dict lookup
        raw_chapter = chapter_dict.get(
            str(chunk['metadata']['page_number'] - 1), m["book_name"]
        )
    chunk['metadata']['chapter'] = f"{doc_label} | {raw_chapter}" if raw_chapter else doc_label
```

The final stamp is always `"{doc_label} | {raw_section_name}"`, e.g.:
- `"Appraisal | Four-Story Shell Building"`
- `"Lease (AMAZON) | SECTION 1: PREMISES AND TERM"`
- `"Lease (FEDEX) | ARTICLE 6: NET LEASE"`
- `"OM | SECTION 1"`
- `"Operating Statement | Revenue Projections"`

This two-tier approach ensures dense documents like the FedEx lease get accurate per-chunk chapter labels from the ingestion text-scanning, while sparser documents gracefully fall back to page-level mapping.

### Phase D: Chunk Processing (process_chunk)

All ~237 stamped chunks are dispatched as async tasks with a semaphore of 50 (safe for gpt-4o-mini's ~200K TPM rate limit).

For each chunk, `process_chunk()` fills `NODE_GENERATION_TEMPLATE`:

```
Document Section: Lease (FEDEX) | ARTICLE 6: NET LEASE
This is an Absolute Net lease. Tenant shall be responsible for all costs,
expenses, and obligations of every kind relating to the Premises...
```

GPT-4o-mini returns a JSON object matching the `NodesAndRels` Pydantic schema. Example output:

```json
{
  "nodes": [
    {"node_name": "Absolute Net Lease", "summary": "FedEx lease is Absolute Net — tenant assumes all structural maintenance including masonry walls and foundation", "label": "LeaseTerm"},
    {"node_name": "FedEx Ground Package System", "summary": "Tenant under the Absolute Net lease at 74 Amity Street", "label": "Party"},
    {"node_name": "Structural Maintenance", "summary": "Tenant responsible for all structural remediation including foundation stabilization", "label": "Obligation"}
  ],
  "relations": [
    {"source_node_name": "Absolute Net Lease", "target_node_name": "FedEx Ground Package System",
     "name": "OBLIGATES", "summary": "Absolute Net lease obligates FedEx to assume all property costs"},
    {"source_node_name": "FedEx Ground Package System", "target_node_name": "Structural Maintenance",
     "name": "MAINTAINS", "summary": "FedEx must perform all structural maintenance under the Absolute Net terms"}
  ]
}
```

For each returned node, `process_chunk()` creates a `KGNode` with `node_type="ontology"`, `chapter="Lease (FEDEX) | ARTICLE 6: NET LEASE"`, `documents=[chunk['text']]` (the raw source passage), and immediately computes a 1536-dim embedding on `f"{node_name}: {summary}"`.

---

### Phase E: merge_nodes

After all 237 chunks are processed, `merge_nodes()` deduplicates by lowercase node name. "74 Amity Street" is extracted many times across Appraisal, Lease, and OM chunks. After merging:

- The single surviving node keeps the `node_id` from the first occurrence.
- `documents` is a concatenation of all raw text passages where it appeared.
- `chapter` is a deduplicated list of all sections it appeared in: `["Appraisal | Four-Story Shell Building", "Lease (AMAZON) | SECTION 1: PREMISES AND TERM", "Lease (FEDEX) | ARTICLE 1: LEASED PREMISES", "OM | SECTION 1"]`.

This cross-document `chapter` list is the key to multi-document linking in Phase F.

The raw nodes merge down to ~1239 unique concept nodes. These are written to `nodes.json` in the first deal's first PDF intermediate dir for inspection.

---

### Phase F: link_doc_to_ontology_nodes

After the merged nodes are written to Neo4j, the code fetches the six Document nodes from the taxonomy and calls `link_doc_to_ontology_nodes(doc_node, merged_nodes)` for each.

For Document `"Lease (FEDEX)"`: scans all merged nodes for any whose `chapter` list contains an entry starting with `"Lease (FEDEX) |"`. Creates INVOLVES edges for each match.

For Document `"Lease (AMAZON)"`: finds nodes with `"Lease (AMAZON) |"` chapters -> creates INVOLVES edges.

A cross-document concept like "74 Amity Street" (with chapters from Appraisal, all three Leases, and OM) is linked to all five Document nodes. This cross-document linking is what later enables the Q&A system to synthesize facts from multiple documents about the same entity.

---

### Phase G: Three-Pass Summarization (create_recursive_summaries_direct)

After the vector index is created, `run_summaries()` calls `create_recursive_summaries_direct()`:

```
for deal_node in [Deal("74 Amity Street")]:
    for doc_node in [Document("Appraisal"), Document("Lease (AMAZON)"),
                     Document("Lease (DHL)"), Document("Lease (FEDEX)"),
                     Document("OM"), Document("Operating Statement")]:
        - fetch all ontology nodes linked to this Document via INVOLVES
        - group by first chapter entry (section name)
        - Pass 1: for each section group (cap 50 nodes):
            -> GPT-4o-mini synthesizes a section-level paragraph
        - Pass 2: feed section paragraphs into GPT-4o-mini
            -> one Document-level summary paragraph
            -> written back to Document node via update_node_summary()
    - Pass 3: feed Document summaries into GPT-4o
        -> one Deal-level summary
        -> written back to Deal node via update_node_summary()
```

---

### Phase H: Re-Embedding

After summarization writes enriched summaries, the pipeline re-embeds:

```python
all_ont_nodes = await fetch_all_ontology_nodes(...)   # ~1239 nodes
# for each node: text = f"{node.node_name}: {node.summary}"
# embed with text-embedding-3-small -> 1536-dim vector
drop_embeddings_index(...)
await update_node_embeddings(...)       # batch write new embeddings (batches of 200)
create_embeddings_index(...)            # rebuild cosine index
```

The semaphore for re-embedding is set to 20 to avoid rate-limiting the embedding API.

---

## 6. Q&A System (qa.py)

The Q&A system is a retrieval-augmented generation (RAG) loop. It maintains a running conversation history (capped at the last 10 messages) and queries Neo4j on every turn.

### Step-by-Step for a Question

**Step 1 — Embed the question.**
`generate_embedding(question, client)` calls `text-embedding-3-small` to get a 1536-dim query vector.

**Step 2 — Vector search.**
`query_with_string()` in `llm.py` runs:

```cypher
CALL db.index.vector.queryNodes('node_embeddings', 20, $embeddings)
YIELD node, score
RETURN node.name AS name, node.node_id AS id, node.summary AS summary,
       node.chapter AS chapter, node.documents AS documents, score
```

Returns the top-20 most semantically similar ontology nodes with their cosine similarity scores.

**Step 3 — Document balancing (DOC_CAP=7).**
Caps nodes per document type to prevent a single document from dominating. For each node, `_doc_type_from_chapter()` extracts the doc type prefix (e.g., `"Lease (FEDEX)"`) from its `chapter` field. Nodes are kept in order until a document type reaches its cap of 7.

Example: A structural maintenance question might return 12 FedEx nodes, 5 Amazon nodes, 3 Appraisal nodes. After balancing: 7 FedEx + 5 Amazon + 3 Appraisal = 15 nodes with better cross-document coverage.

**Step 4 — Graph expansion (1-hop related nodes).**
`retrieve_related_nodes()` in `databases.py` traverses 1-hop ontology neighbors for the top 10 vector-search nodes:

```cypher
MATCH (n:ontology)-[r]-(related:ontology)
WHERE n.node_id IN $node_ids
  AND NOT related.node_id IN $node_ids
  AND NOT type(r) IN ['IS_PART_OF', 'INVOLVES']
RETURN n.node_id AS source_id, n.name AS source_name,
       type(r) AS relation_type, r.summary AS relation_summary,
       related.node_id AS related_id, related.name AS related_name,
       related.summary AS related_summary, related.chapter AS related_chapter
LIMIT 30
```

Key: Uses `[r]` (wildcard) instead of `[r:RELATED_TO]` to traverse all APOC-created typed edges (`PAYS`, `OBLIGATES`, `MAINTAINS`, etc.). Uses `type(r)` (Neo4j function) to get the dynamic edge type name. Excludes `IS_PART_OF` and `INVOLVES` taxonomy edges. Results are deduplicated against the vector-search result set.

**Step 5 — Retrieve Document summaries.**
`retrieve_doc_summaries_for_nodes()` fetches Document-level summaries for the union of vector-search + graph-expanded node IDs. This ensures that documents relevant to the expanded context are also represented.

**Step 6 — Build context.**
The context block is assembled in order:

1. For each Document with a summary: `=== {doc_name} Document Overview ===\n{doc_summary}`
2. `=== Relevant Concepts ===`
3. For each balanced node: `**{name}** [{doc_type}] (relevance: {score:.2f})\n{summary}`
4. For the top 5 nodes only: up to 2 raw source passages, truncated to 300 chars each.
5. `=== Related Concepts (via graph relations) ===`
6. For each graph-expanded node: `**{related_name}** [{doc_type}] -- linked from **{source_name}** via {relation_type}\n{related_summary}`

The doc type attribution (`[Appraisal]`, `[Lease (FEDEX)]`, `[OM]`) is extracted from the first entry of the node's `chapter` list, splitting on `" |"`.

**Step 7 — Generate answer.**
gpt-4o-mini receives a system prompt establishing it as an expert real estate analyst for the collection, plus the full context block and user question. Temperature is 0.1 for factual precision.

---

## 7. Evaluation System (eval_qa.py)

The pipeline includes an automated evaluation harness with 15 ground-truth questions across three categories:

| Category | Count | Examples |
|---|---|---|
| **Fact Retrieval** (C1) | 5 | GBA/zoning, lease expiry dates, security deposits |
| **Cross-Document** (C2) | 5 | Comparing rents across tenants, tax consistency, roof maintenance differences |
| **Analytical** (C3) | 5 | Rent step-up analysis, credit risk from deposits, structural burden comparison |

**Evaluation flow:**
1. Each question is run through `answer_question()` from `qa.py` (no history).
2. All 15 question/expected/actual triples are batched into a single LLM judge call.
3. The judge (GPT-4o-mini, temperature=0, JSON response format) scores each:
   - **PASS** (1.0): All key facts correct and present
   - **PARTIAL** (0.5): Main conclusion correct but missing details
   - **FAIL** (0.0): Wrong conclusion or key facts missing
4. Results printed as a table and saved to `eval_results.json`.

Current score: **12.0/15 (80%)** — 10 PASS, 4 PARTIAL, 1 FAIL.

---

## 8. How to Run the Pipeline

### Prerequisites

```bash
pip install -r requirements.txt

# Neo4j AuraDB: create a free instance at console.neo4j.io
# Enable APOC plugin in the database settings

# Set up .env (see Section 10 for all variables)
cp .env.example .env
# Edit .env: fill in OPENAI_API_KEY, NEO4J_*, HF_TOKEN
```

### Run for 74 Amity Street (or any deal)

```bash
# 1. Place PDFs
mkdir -p data/74_amity_street/
# copy your PDFs into data/74_amity_street/

# 2. Ingest PDFs (~5-15 min per PDF depending on page count)
python ingestion_v1.py

# 3. Build knowledge graph + embeddings (~10-30 min total)
python kg_generation_v1.py

# 4. Run interactive Q&A
python qa.py

# 5. Run automated evaluation (optional)
python eval_qa.py
```

### Adding a New Deal

Create `data/<new_deal_name>/` with your PDFs and re-run steps 2-3. The pipeline auto-discovers all deal folders. If Neo4j already has a graph from a previous run, `kg_generation_v1.py` calls `clear_db()` at startup (controlled by `reset_db = True` in `main()`). Set it to `False` if you want to append rather than rebuild.

---

## 9. Test Questions and Responses (74 Amity Street)

### Question 1: Cross-Document Fact Retrieval

**"How do the maintenance responsibilities for the building's roof differ between the Amazon and FedEx leases?"**

**Answer:**

> **Amazon Lease**: The tenant is responsible for repair and replacement of the roof as part of the initial build-out obligations. The lease treats roof maintenance as part of the tenant's general NNN obligations.
>
> **FedEx Lease**: Article 10 specifically requires the tenant to replace the existing roof membrane with an FM Global-rated TPO (Thermoplastic Polyolefin) roofing system within the first 24 months of the lease term. This is a more prescriptive and costly obligation than Amazon's general roof maintenance duty.

This answer demonstrates cross-document synthesis across two separate lease PDFs, with attribution to each document.

### Question 2: Analytical Comparison

**"Based on the Security Deposit requirements, which tenant is perceived to have the lowest credit risk?"**

**Answer:**

> FedEx ($150,000 Letter of Credit) and Amazon ($217,240 Letter of Credit) both use irrevocable standby Letters of Credit from major U.S. financial institutions, indicating higher creditworthiness. DHL's $100,000 cash deposit suggests a lower perceived credit profile. The use of LOCs rather than cash deposits is typically associated with investment-grade tenants.

This answer synthesizes security deposit details from three separate lease documents and applies analytical reasoning.

---

## 10. Environment Variables (.env Reference)

| Variable | Example Value | Description |
|---|---|---|
| `DATA_DIR` | `./data` | Root directory for all PDFs and intermediates. Deal folders live directly under here. |
| `TAXONOMY_L0` | `Portfolio` | Neo4j label for the top-level collection node. |
| `TAXONOMY_L1` | `Deal` | Neo4j label for deal nodes (one per deal folder). |
| `TAXONOMY_L2` | `Document` | Neo4j label for document nodes (one per PDF). |
| `COLLECTION_NAME` | `Real Estate Deal Pipeline` | Name of the Portfolio node. Used as the root node name in the graph and in Q&A system prompt. |
| `DEAL_NAME` | `74 Amity Street` | Legacy env var. Currently only used as a fallback in flat-layout detection. Deal names are now derived from folder names automatically. |
| `TOC_PAGE_RANGE` | `16,16` | Comma-separated start,end page indices (0-indexed) to send to GPT-4o for TOC extraction. |
| `MAX_PAGES` | `0` | Max pages to ingest per PDF. `0` means all pages. |
| `HF_TOKEN` | `hf_...` | HuggingFace token used by `unstructured` for hi_res OCR model download. |
| `NEO4J_URI` | `neo4j+s://d7a4ebfa.databases.neo4j.io` | AuraDB URI. Uses `neo4j+s://` (TLS). |
| `NEO4J_USERNAME` | `d7a4ebfa` | Neo4j username. |
| `NEO4J_PASSWORD` | `YBZ7...` | Neo4j password. Do not commit to git. |
| `NEO4J_DBNAME` | `neo4j` | Database name within the AuraDB instance. |
| `OPENAI_API_KEY` | `sk-proj-...` | OpenAI API key. Used for both LLM completions and embeddings. |
| `DEBUG` | `True` | Enables verbose logging. |

---

## 11. Key Design Decisions

### Why `new_after_n_chars=500` with `max_characters=1500`?

Dense multi-article documents (like the FedEx lease with 50 articles in 14 pages) need aggressive chunk splitting at heading boundaries. With `max_characters=500` alone, the chunker would merge Articles 6+7 because both are short. The LLM would then drop detail from one — specifically losing "ABSOLUTE NET" and the $150K LOC.

`new_after_n_chars=500` tells the chunker: "once a chunk exceeds 500 characters, start a new chunk at the next Title element." This gives each article its own chunk. `max_characters=1500` provides a hard cap for sections that run long without any Title elements.

Sparse documents (Appraisal, OM) are unaffected because they lack frequent Title elements within 500-character spans.

### Why chunk-level chapter assignment (not just page-level)?

Page-level chapter mapping (`chapter_dict.json`) assigns one chapter per page. For dense documents where multiple articles appear on the same page, this is incorrect — chunks from Articles 6, 7, and 8 on page 5 would all get the same chapter label.

Chunk-level assignment scans each chunk's text against the TOC patterns and finds the specific article/section that chunk contains. This produces accurate attribution like "ARTICLE 6: NET LEASE" vs. "ARTICLE 7: INSURANCE" for chunks on the same page.

The chunk-level chapter is written during ingestion into `chunk['metadata']['chapter']`. At KG generation time, this is preferred over the page-level fallback, but the fallback still works for documents where chunk-level matching doesn't fire.

### Why multi-tenant doc labels?

With three separate lease PDFs, using just "Lease" for all three would merge all three leases' ontology nodes under a single Document node, making it impossible to distinguish which tenant a concept belongs to.

`_derive_doc_label()` detects known tenant names in the filename stem and produces distinct labels: "Lease (AMAZON)", "Lease (DHL)", "Lease (FEDEX)". Each gets its own Document taxonomy node and its own set of INVOLVES edges, enabling the Q&A system to correctly attribute facts like "FedEx's Absolute Net lease" vs. "Amazon's NNN lease."

### Why re-embed after summarization rather than before?

Initial embeddings are on raw, short summaries. After summarization enriches them with cross-section context, the re-embedded vector sits close to queries that the raw vector would miss. The two-step approach (embed -> summarize -> re-embed) ensures the final search index reflects the richest available knowledge.

### Why top_k=20 for Q&A?

Real estate due diligence questions are inherently cross-document. With 6 documents and 20 results, the vector search naturally surfaces nodes from multiple documents, enabling synthesis. With top_k=5, a FedEx-focused question might return only FedEx nodes and miss relevant Appraisal or OM context.

---

## Appendix: File Map

| File | Purpose |
|---|---|
| `ingestion_v1.py` | PDF OCR, TOC extraction, chunking with heading-aware splitting, chunk-level chapter assignment. Writes intermediates to `data/intermediate/`. |
| `kg_generation_v1.py` | Reads intermediates, stamps chapters (chunk-level preferred, page-level fallback), calls LLM per chunk, merges, writes to Neo4j, runs summarization, re-embeds. |
| `qa.py` | Vector search -> context assembly -> GPT-4o-mini answer. Interactive REPL. |
| `eval_qa.py` | 15-question automated evaluation with LLM judge. Prints scored table, saves `eval_results.json`. |
| `shared/utils/constants.py` | Model IDs, embedding dimensions, taxonomy label names (from env). |
| `shared/utils/entities.py` | Pydantic models: `Node`, `Relationship`, `NodesAndRels`, `KGNode`, `KGRelation`. Real-estate-specific template instances. |
| `shared/utils/databases.py` | All Neo4j I/O: add nodes/relations, retrieve taxonomy, vector index management, re-embedding. |
| `shared/utils/llm.py` | `generate_embedding`, `structured_output_at_home`, `summarize_nodes`, `query_with_string`. |
| `shared/utils/prompts.py` | All prompt templates: `NODE_GENERATION_TEMPLATE` (detailed extraction instructions), `TOC_EXTRACT_TEMPLATE`, summarization templates. |
| `shared/utils/imgs.py` | Image encoding helpers for GPT-4o vision calls. |
| `data/` | PDFs under `data/<deal_folder>/`; intermediates under `data/intermediate/<deal_folder>/<pdf_stem>/`. |
| `.env` | All secrets and configuration. See Section 10. |
