# KG-RAG Pipeline Guide

A walkthrough of the pipeline flow diagram (`pipeline_flow_diagram.html`), covering what each phase does and how the pieces connect. All examples use real data from the **74 Amity Street** deal.

---

## Phase 1 — Document Ingestion (`ingestion_v1.py`)

Takes raw PDFs and produces structured JSON intermediates.

### Input

```
data/74_amity_street/
  ├── 74 Amity Street - Appraisal.pdf
  ├── 74 Amity Street - Lease - Amazon.pdf
  ├── 74 Amity Street - Lease - DHL.pdf
  ├── 74 Amity Street - Lease - FedEx.pdf
  ├── 74 Amity Street - Offering Memorandum.pdf
  └── 74 Amity Street - Operating Statement.pdf
```

### Steps

1. **PDF Parsing** — Each PDF is processed two ways in parallel:
   - **Page Images**: Every page is rendered as a base64 image (used for TOC extraction)
   - **PDF Partition**: The `unstructured` library (hi_res strategy + OCR) extracts text elements, tables, and images

2. **TOC Extraction** — GPT-4o Vision reads the page images and outputs the TOC as JSON. For the Amazon lease, it produces:

   ```json
   {
     "SECTION 1: PREMISES AND TERM": ["1.1. Description of Premises", "1.2. Term", "1.3. Lease Year Defined", "1.4. Condition of Premises"],
     "SECTION 2: RENT AND SECURITY": ["2.1. Base Rent", "2.2. Rent Commencement Date", "2.3. Triple Net (NNN) Obligations", "2.4. Security Deposit"],
     "SECTION 3: USE AND OCCUPANCY": ["3.1. Permitted Use"]
   }
   ```

3. **Chapter Mapping** — Each page is assigned to a chapter using text-based pattern matching against the TOC. Zero API calls. The Amazon lease (25 pages) produces:

   ```json
   {"0": "SECTION 2: RENT AND SECURITY", "1": "SECTION 2: RENT AND SECURITY", "2": "SECTION 3: USE AND OCCUPANCY", ...}
   ```

4. **Image Processing** — Extracted images/tables are sent to GPT-4o Vision to generate text descriptions.

5. **Chunking** — Elements are grouped into chunks (max 1500 chars). Each chunk carries its chapter. The Amazon lease produces 45 chunks. Example chunk:

   > **Chunk 32** (page 18, SECTION 2: RENT AND SECURITY)
   >
   > *"3. Rent: The current annual Base Rent is $434,480.00. Rent has been paid through [Date]. No Rent has been paid more than one (1) month in advance. 4. Security Deposit: The Landlord holds a Security Deposit in the amount of $217,240.00 in the form of a Letter of Credit."*

### Output

Saved to `data/intermediate/74_amity_street/<pdf_stem>/`:

```
74 Amity Street - Lease - Amazon/
  ├── chapter_dict.json    ← page-to-chapter mapping
  ├── chapter_lo.json      ← TOC structure
  ├── chunks.json          ← 45 text chunks with metadata
  └── images/              ← extracted images
```

Each of the 6 PDFs gets its own intermediate directory.

---

## Phase 2 — Knowledge Graph Construction (`kg_generation_v1.py`)

Transforms chunks into a Neo4j knowledge graph. This is the largest phase with 7 sub-stages.

### 2a. Discovery
Scans `data/intermediate/74_amity_street/` and finds 6 ingested PDFs. Each chunk's chapter is prefixed with a document type label derived from the filename:

| PDF filename | Derived label | Chunk chapter (before → after) |
|---|---|---|
| `74 Amity Street - Appraisal.pdf` | `Appraisal` | `CERTIFICATION` → `Appraisal \| CERTIFICATION` |
| `74 Amity Street - Lease - Amazon.pdf` | `Lease (AMAZON)` | `SECTION 2: RENT AND SECURITY` → `Lease (AMAZON) \| SECTION 2: RENT AND SECURITY` |
| `74 Amity Street - Lease - FedEx.pdf` | `Lease (FEDEX)` | `ARTICLE 3: RENTAL PAYMENTS` → `Lease (FEDEX) \| ARTICLE 3: RENTAL PAYMENTS` |
| `74 Amity Street - Offering Memorandum.pdf` | `OM` | `SECTION 1: INTRODUCTION` → `OM \| SECTION 1: INTRODUCTION` |

This prefixing is how the system tracks which document a concept came from.

### 2b. Taxonomy Creation
Builds the structural skeleton of the graph for 74 Amity Street:

```
74 Amity Street Portfolio (L0)
  └── 74 Amity Street (L1)
        ├── Appraisal (L2)
        ├── Lease (AMAZON) (L2)
        ├── Lease (DHL) (L2)
        ├── Lease (FEDEX) (L2)
        ├── OM (L2)
        └── Operating Statement (L2)
```

All connected by `IS_PART_OF` edges. These are fixed hierarchy nodes created once.

### 2c. Ontology Extraction
For each text chunk (concurrency: 50), GPT-4o-mini extracts nodes and relations. For the Amazon lease chunk about rent:

**Input chunk** (from `chunks.json`):
> *"3. Rent: The current annual Base Rent is $434,480.00. Rent has been paid through [Date]. 4. Security Deposit: The Landlord holds a Security Deposit in the amount of $217,240.00 in the form of a Letter of Credit."*

**Extracted nodes:**

| node_name | label | summary |
|---|---|---|
| `Amazon.com Services LLC` | Party | Tenant, a Delaware LLC based at 410 Terry Ave. North, Seattle, WA 98109 |
| `Base Rent Years 1-5` | LeaseTerm | Tenant pays $434,480/year ($80.00/SF) for years 1-5 |
| `Security Deposit` | Amount | $217,240 irrevocable Letter of Credit, equivalent to 6 months of Year 1 Base Rent |

**Extracted relations:**

| source | edge | target | summary |
|---|---|---|---|
| `Amazon` | `PAYS` | `Base Rent Years 1-5` | Amazon pays $434,480/year base rent for years 1-5 |
| `Amazon` | `PAYS` | `Base Rent Years 6-10` | Amazon pays $515,945/year base rent for years 6-10 |
| `Security Deposit` | `SECURES` | `Base Rent Years 1-5` | The $217,240 Letter of Credit secures rent obligations |

Each node gets a 1536-dim embedding from `text-embedding-3-small` on `"Base Rent Years 1-5: Tenant pays $434,480/year..."`.

### 2d. Deduplication
The same concept often appears across many chunks and PDFs. The property "74 Amity Street" appears in 59 chunks across Appraisal, all Leases, OM, and Operating Statement. `merge_nodes` deduplicates by **case-insensitive name matching**:

**Real example — `74 Amity Street` node after merge:**

```
node_name: "74 Amity Street"
label: Property
documents: [59 source text passages from across all PDFs]
chapters: [
  "Appraisal | ADDENDA",
  "Appraisal | VALUATION PROCESS",
  "Appraisal | INTRODUCTION",
  "Lease (DHL) | ARTICLE 3: RENT AND SECURITY DEPOSIT",
  "Lease (FEDEX) | ARTICLE 5: USE AND INDEPENDENT CONTRACTOR OPERATIONS",
  "OM | SECTION 1: INTRODUCTION & EXECUTIVE SUMMARY",
  "Operating Statement | PROJECTED REVENUE (STABILIZED)",
  ... (12 chapters total)
]
```

89 nodes in total span multiple documents. The first occurrence's `node_id` is kept, and all relation references are remapped to the surviving merged IDs.

**Total after this phase: 1,239 merged ontology nodes, 1,253 relations.**

### 2e. Neo4j Storage
- **Batch Add Nodes** — All 1,239 merged nodes written via `APOC merge.node`
- **Batch Add Relations** — 1,253 relations created with dynamic edge types via `APOC create.relationship` (so `PAYS`, `SECURES`, `LOCATED_AT` are actual Neo4j edge type names)
- **INVOLVES Links** — Each Document node (L2) is linked to its ontology nodes. Example: `Appraisal --INVOLVES--> Market Value As Is October 1 2013`. Total: 1,318 INVOLVES relations

### 2f. Recursive Summarization
Three-pass bottom-up summarization:
1. **Sections** — GPT-4o-mini summarizes groups of ontology nodes per section (cap 50 nodes/group)
2. **Document** — Section summaries aggregated into a document-level summary
3. **Deal** — Document summaries aggregated into a deal-level summary (uses GPT-4o)

### 2g. Re-Embedding
After summarization, all 1,239 ontology nodes are re-embedded with their enriched summaries, and the Neo4j cosine vector index is rebuilt.

---

## Phase 3 — Retrieval-Augmented Q&A (`qa.py`)

Answers user questions using vector search + graph traversal + LLM generation.

### Example: "What is Amazon's annual rent?"

1. **Vector Search** — The question is embedded and the 20 closest ontology nodes are retrieved by cosine similarity. Top hits would include:
   - `Base Rent Years 1-5` (score: 0.91) — from `Lease (AMAZON)`
   - `Base Rent Years 6-10` (score: 0.88) — from `Lease (AMAZON)`
   - `Amazon.com Services LLC` (score: 0.85) — from `Lease (AMAZON)`
   - `Market Cap Rate Range` (score: 0.72) — from `OM`

2. **Document Balancing** — Results are grouped by doc type. Each type capped at `DOC_CAP=7` to prevent the Amazon Lease from taking all 20 slots and drowning out Appraisal/OM facts.

3. **Graph Expansion** — The top 10 nodes are expanded 1-hop. Starting from `Base Rent Years 1-5`, the system follows edges and discovers:
   - `Amazon` --PAYS--> `Base Rent Years 1-5` (already in results, skipped)
   - `Security Deposit` --SECURES--> `Base Rent Years 1-5` (new — pulled in)
   - `Late Charge` ← via Amazon's PAYS edge (new — pulled in)

   Structural edges (`IS_PART_OF`, `INVOLVES`) are excluded — they'd just traverse back up to the taxonomy level.

4. **Context Assembly** — Three sources combined into the prompt:
   - **Doc Summaries**: high-level overview of the Lease, Appraisal, OM
   - **Concept Nodes**: `Base Rent Years 1-5` with summary *"$434,480/year ($80.00/SF)"* + raw source passage
   - **Related Concepts**: `Security Deposit` linked via SECURES edge

5. **Answer Generation** — GPT-4o-mini (temp=0.1) produces:
   > *According to the Lease, Amazon's annual base rent is $434,480 ($80.00/SF) for Years 1-5, increasing to $515,945 for Years 6-10 and $624,565 for Years 11-15. The lease is structured as Triple Net (NNN), meaning Amazon also pays property taxes, insurance, and maintenance costs on top of base rent (Lease). The Appraisal values the property at $1,900,000 as of October 2013.*

---

## Graph Schema — How to Read It

The diagram shows the two layers of the graph, using 74 Amity Street as the real example:

### Taxonomy (upper box, purple/blue nodes)
The **organizational hierarchy** — structure, not knowledge:

```
74 Amity Street Portfolio                    ← L0: Portfolio
  └── 74 Amity Street                        ← L1: Deal
        ├── Appraisal                         ← L2: Document (Cushman & Wakefield report)
        ├── Lease (AMAZON)                    ← L2: Document (Amazon commercial lease)
        ├── Lease (DHL)                       ← L2: Document
        ├── Lease (FEDEX)                     ← L2: Document
        ├── OM                                ← L2: Document (Offering Memorandum)
        └── Operating Statement               ← L2: Document
```

All connected by `IS_PART_OF` edges. Created once during taxonomy creation.

### Ontology (lower box, teal nodes)
Where **actual extracted knowledge** lives — 1,239 concept nodes for this deal. Real examples:

| Node | Label | From Document(s) | Summary |
|---|---|---|---|
| `Amazon.com Services LLC` | Party | Lease (AMAZON) | Tenant, Delaware LLC, 410 Terry Ave. North, Seattle |
| `Market Value As Is October 1 2013` | Valuation | Appraisal | Fee Simple interest valued at $1,900,000 |
| `FedEx Ground Package System, Inc.` | Party | Lease (FEDEX) | Tenant, Delaware corp, 1000 FedEx Drive, Moon Township |
| `74 Amity Street` | Property | Appraisal, all Leases, OM, OpStatement (12 chapters) | Southeast corner of Amity and Hicks Streets |

**Concept-to-concept edges** (1,253 total) represent real relationships:
- `Amazon` --PAYS--> `Base Rent Years 1-5` — *"Amazon pays $434,480/year"*
- `Amazon` --PAYS--> `Base Rent Years 6-10` — *"Amazon pays $515,945/year"*
- `Cushman & Wakefield, Inc.` --APPRAISES--> `74 Amity Street` — *"prepared the appraisal report"*
- `Cozen O'Connor` --APPRAISES--> `74 Amity Street` — *"commissioned the appraisal"*

### The INVOLVES Bridge
The **dashed `INVOLVES` lines** (1,318 total) connect taxonomy to ontology, showing which document a concept came from:
- `Appraisal` --INVOLVES--> `Market Value As Is October 1 2013`
- `Lease (AMAZON)` --INVOLVES--> `Amazon.com Services LLC`
- `Lease (AMAZON)` --INVOLVES--> `Base Rent Years 1-5`
- `OM` --INVOLVES--> `Market Cap Rate Range`

The node `74 Amity Street` is linked via INVOLVES to **every document** (Appraisal, all Leases, OM, Operating Statement) — because it was mentioned in all of them and merged into a single node during deduplication. This cross-document linking is what enables questions like *"Compare the appraised value with the asking price in the OM"*.

### Why This Matters for Q&A
When a user asks *"Is the FedEx lease absolute net?"*:
1. Vector search finds `FedEx Ground Package System, Inc.` and `Absolute Net Lease` ontology nodes
2. Graph expansion follows edges like `FedEx` --LEASES_TO--> `Premises` to find related terms
3. The `INVOLVES` edges tell the system these facts came from `Lease (FEDEX)`, so the answer cites that document
4. `IS_PART_OF` and `INVOLVES` are excluded from expansion — they'd just go back up to the taxonomy
