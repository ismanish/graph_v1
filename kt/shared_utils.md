# shared/utils/ — Shared Utilities Reference

All modules live under `/Users/manishsingh/Desktop/miss/miss/graph_v1/shared/utils/`.

---

## constants.py

Centralises all model identifiers, embedding settings, and taxonomy configuration. Values are read from the environment at import time so `.env` overrides apply everywhere.

### Constants

| Constant | Value (from .env / default) | Purpose |
|---|---|---|
| `GPT4O` | `"gpt-4o"` | Vision and complex generation tasks: TOC extraction, image description, deal-level summarization |
| `GPT4O_MINI` | `"gpt-4o-mini"` | High-throughput tasks: KG concept extraction (`process_chunk`), section/document summarization, Q&A generation, eval judging |
| `EMBEDDING_MODEL` | `"text-embedding-3-small"` | OpenAI embedding model used for all node embeddings and query embeddings |
| `EMBEDDING_DIM` | `1536` | Output dimension of `text-embedding-3-small`; used when creating the Neo4j vector index |
| `TEMP_TEXT` | `0` | Temperature for text generation calls (deterministic output) |
| `TEMP_IMG` | `0.5` | Temperature for vision calls (slight creativity allowed for image description) |
| `TAXONOMY_L0` | `os.getenv("TAXONOMY_L0", "Book")` -> `"Portfolio"` | Neo4j label for the top-level taxonomy node |
| `TAXONOMY_L1` | `os.getenv("TAXONOMY_L1", "Chapter")` -> `"Deal"` | Neo4j label for the deal-level taxonomy node |
| `TAXONOMY_L2` | `os.getenv("TAXONOMY_L2", "LearningObjective")` -> `"Document"` | Neo4j label for the document-type taxonomy node |
| `TAXONOMY_SKIP_LABELS` | `[TAXONOMY_L0, TAXONOMY_L1, TAXONOMY_L2]` | List of taxonomy label strings (used to exclude taxonomy nodes from ontology queries) |
| `COLLECTION_NAME` | `os.getenv("COLLECTION_NAME", os.getenv("BOOK_NAME", "Knowledge Base"))` -> `"Real Estate Deal Pipeline"` | Portfolio name used as root node name in the graph and in Q&A system prompt |
| `DEAL_NAME` | `os.getenv("DEAL_NAME", COLLECTION_NAME)` -> `"74 Amity Street"` | Legacy variable; used as fallback deal name in flat intermediate layout detection |

The defaults (`"Book"`, `"Chapter"`, `"LearningObjective"`) preserve backward compatibility with the original educational content pipeline. The `.env` file overrides them with real estate taxonomy labels.

---

## entities.py

Defines all Pydantic data models for the pipeline. Models are used for LLM-structured output, in-memory graph representation, and Neo4j serialisation.

### `Node(BaseModel)`

Base model for a concept extracted by the LLM from a chunk.

| Field | Type | Description |
|---|---|---|
| `node_name` | `str` | Canonical entity name (e.g., `"Base Rent Years 1-5"`, `"Amazon.com Services LLC"`) |
| `summary` | `Optional[str]` | Brief factual description of the entity; defaults to `None` |
| `label` | `str` | Single-word entity type (e.g., `"Party"`, `"Property"`, `"Valuation"`, `"LeaseTerm"`, `"Amount"`, `"Obligation"`, `"Condition"`, `"Zoning"`, `"Insurance"`, `"RentEscalation"`) |

### `Relationship(BaseModel)`

Base model for a directed relationship between two concepts.

| Field | Type | Description |
|---|---|---|
| `source_node_name` | `str` | Exact name of the source node (must match a `Node.node_name`) |
| `target_node_name` | `str` | Exact name of the target node |
| `summary` | `str` | Subject-verb-object sentence describing the relationship |
| `name` | `str` | Specific verb phrase (1-3 words, e.g., `"PAYS"`, `"LEASES_TO"`, `"SECURES"`, `"OBLIGATES"`) — becomes the Neo4j relationship type |

### `NodesAndRels(BaseModel)`

Combined extraction output returned by `structured_output_at_home`. This is the type that the LLM fills in during `process_chunk`.

| Field | Type | Description |
|---|---|---|
| `nodes` | `list[Node]` | All concept nodes extracted from the chunk |
| `relations` | `Optional[list[Relationship]]` | All relationships between those nodes |

### `KGRelation(Relationship)`

Extends `Relationship` with IDs and metadata for Neo4j storage.

| Field | Type | Description |
|---|---|---|
| `relation_id` | `str` | UUID string assigned at construction |
| `source_node_id` | `str` | UUID of the source `KGNode` |
| `target_node_id` | `str` | UUID of the target `KGNode` |
| `metadata` | `dict` | Arbitrary metadata dict (usually `{}`) |

### `KGNode(Node)`

Extends `Node` with all graph-storage fields. The most important model in the pipeline.

| Field | Type | Description |
|---|---|---|
| `node_id` | `str` | UUID string; stable identifier used as the primary key in Neo4j |
| `node_type` | `Optional[str \| list]` | `"taxonomy"` for hierarchy nodes, `"ontology"` for concept nodes |
| `chapter` | `Optional[str \| list]` | Section label. **Is a `str` when first created; becomes a `list` after `merge_nodes()`** to hold all sections the concept appears in (e.g., `["Lease (AMAZON) | SECTION 1", "Lease (FEDEX) | ARTICLE 1", "OM | SECTION 1"]`) |
| `chunk_num` | `Optional[int \| list]` | Global chunk index (assigned in `main()`) |
| `page_num` | `Optional[int \| list]` | 1-indexed page number from `unstructured` metadata |
| `documents` | `Optional[list]` | Raw source text passages; accumulates across duplicates during `merge_nodes()` |
| `relations` | `Optional[list]` | List of `KGRelation` objects (or their IDs after serialisation); accumulates during `merge_nodes()` |
| `metadata` | `Optional[dict]` | Original `unstructured` metadata dict for the chunk |
| `embeddings` | `Optional[list]` | 1536-dim float list; initially set from `"name: summary"` text, later re-set from enriched post-summarization summary |
| `taxonomy_order` | `Optional[int]` | Integer position within parent; used to ORDER BY in taxonomy traversal queries |

**`__str__(self, full=False)`**: Used by `summarize_nodes()` when building summarization prompts. Returns:
```
-----------
 node_name=<name>, node_type=<type>)
 Summary: <summary>
-----------
```
With `full=True`, also appends the raw `documents` text. The `full` parameter is never passed as `True` in the current codebase.

**`__repr__`**: Same format but always includes documents and chapter/page fields.

### Template Instances (used by `structured_output_at_home`)

Real-estate-specific examples that guide the LLM's extraction output:

```python
EXAMPLE_NODE = Node(
    node_name="Base Rent Years 1-5",
    summary="Tenant pays $434,480 per year ($80.00/SF) for years 1 through 5 of the lease term.",
    label="LeaseTerm",
)

EXAMPLE_NODE_2 = Node(
    node_name="Amazon",
    summary="Amazon is the tenant leasing the premises at 74 Amity Street for warehouse and last-mile logistics use.",
    label="Party",
)

EXAMPLE_NODE_3 = Node(
    node_name="Security Deposit",
    summary="Tenant provides a $217,240 irrevocable standby Letter of Credit from a major US bank.",
    label="Amount",
)

EXAMPLE_REL = Relationship(
    source_node_name="Amazon",
    target_node_name="Base Rent Years 1-5",
    summary="Amazon pays $434,480/year base rent for years 1-5.",
    name="PAYS",
)

EXAMPLE_REL_2 = Relationship(
    source_node_name="Security Deposit",
    target_node_name="Base Rent Years 1-5",
    summary="The $217,240 Letter of Credit secures the tenant's rent obligations.",
    name="SECURES",
)

EXAMPLE_NODES_AND_RELS = NodesAndRels(
    nodes=[EXAMPLE_NODE, EXAMPLE_NODE_2, EXAMPLE_NODE_3],
    relations=[EXAMPLE_REL, EXAMPLE_REL_2],
)
```

`EXAMPLE_NODES_AND_RELS` is serialised via `model_dump_json()` and injected into the system prompt template so the LLM knows the exact JSON structure to output. The three nodes and two relations demonstrate the expected level of specificity (concrete names with dollar amounts, single-word labels, verb-phrase relationship names).

---

## databases.py

All Neo4j read/write operations. Uses `AsyncGraphDatabase` for async functions and `GraphDatabase` (synchronous) for simple DDL operations.

### `neo4j_node_to_kg_node(node) -> KGNode` *(async)*

Converts a raw Neo4j `node` object (from a Cypher `RETURN` clause) to a `KGNode` Pydantic model.

**Label resolution logic**: Prefers non-generic labels over the generic `"taxonomy"` / `"ontology"` labels. For example, a node with labels `["ontology", "Party"]` will get `label="Party"`.

**Field mapping**:
```python
KGNode(
    node_id    = node.get("node_id"),
    label      = <resolved label>,
    node_name  = node.get("name"),
    summary    = node.get("summary"),
    node_type  = node.get("type"),
    chapter    = node.get("chapter"),
    chunk_num  = node.get("chunk_num"),
    page_num   = node.get("page_num"),
    documents  = node.get("documents"),
    relations  = node.get("relations"),
    metadata   = ast.literal_eval(node.get("metadata")) if node.get("metadata") else None,
    embeddings = node.get("embeddings"),
    taxonomy_order = node.get("taxonomy_order"),
)
```

Note: `metadata` is stored as a string in Neo4j (via `str(node.metadata)` in `batch_add_nodes_to_kg`) and recovered with `ast.literal_eval`.

---

### `clear_db(uri, username, password)` *(sync)*

Wipes the entire database.

```cypher
MATCH (n) DETACH DELETE n
```

---

### `batch_add_nodes_to_kg(nodes, uri, username, password, debug=False)` *(async)*

Bulk-inserts a list of `KGNode` objects using APOC's `apoc.merge.node`.

```cypher
UNWIND $nodes AS row
CALL apoc.merge.node(
    [row.label],
    {node_id: row.node_id},
    {name: row.node_name, node_type: row.node_type, summary: row.summary,
     documents: row.documents, embeddings: row.embeddings, chapter: row.chapter,
     relations: row.relations, metadata: row.metadata, page_num: row.page_num, chunk_num: row.chunk_num}
)
YIELD node
RETURN COUNT(node);
```

Key serialisation details:
- `label` is sanitised: spaces and dashes replaced with underscores before use as the Neo4j node label.
- `relations` is stored as a list of `relation_id` strings (not full KGRelation objects).
- `metadata` is stored as `str(node.metadata)` (Python dict repr).

---

### `batch_add_relations_to_kg(relations, uri, username, password, debug=False)` *(async)*

**Note**: This is the `databases.py` version. It always creates the edge type as `RELATED_TO` and stores the actual relation type as a property `r.type`. The locally-defined version in `kg_generation_v1.py` uses APOC and creates typed edges. The local version is the one called in `main()`.

```cypher
UNWIND $relations AS relation
MATCH (source) WHERE source.node_id = relation.source_node_id
WITH source, relation
MATCH (target) WHERE target.node_id = relation.target_node_id
MERGE (source)-[r:RELATED_TO]->(target)
ON CREATE SET r.type = relation.type,
              r.source_node_name = relation.source_node_name,
              r.target_node_name = relation.target_node_name,
              r.summary = relation.summary
RETURN COUNT(r) as count
```

---

### `retrieve_all_chapters(book_name, uri, username, password, l0=None, l1=None) -> List[KGNode]` *(async)*

Returns all Deal nodes connected to the Portfolio node with the given name.

```cypher
MATCH (b:Portfolio)-[]-(m:Deal)
WHERE b.name = $book_name
RETURN m
ORDER BY m.taxonomy_order ASC
```

---

### `retrieve_lo_by_chapter(book_name, chapter_name, uri, username, password, l0=None, l1=None, l2=None) -> List[KGNode]` *(async)*

Returns all Document nodes connected to a specific Deal node.

```cypher
MATCH (b:Portfolio)-[r_0]-(m:Deal)-[r_1]-(n:Document)
WHERE m.name = $chapter_name AND b.name = $book_name
RETURN n
ORDER BY n.taxonomy_order ASC
```

For 74 Amity Street, returns 6 Document nodes: Appraisal, Lease (AMAZON), Lease (DHL), Lease (FEDEX), OM, Operating Statement.

---

### `retrieve_ont_nodes_by_lo(book_name, chapter_name, lo_name, uri, username, password, ...) -> Tuple[KGNode, List[KGNode]]` *(async)*

Returns the Document node and all ontology concept nodes connected to it via INVOLVES.

```cypher
MATCH (b:Portfolio)-[r_0]-(m:Deal)-[r_1]-(l:Document)-[r_2]-(e:ontology)
WHERE m.name = $chapter_name AND b.name = $book_name AND l.name = $lo_name
RETURN l, e
```

Returns `(lo_node, ontology_nodes)`. Used by `create_recursive_summaries_direct()` to get all concepts for a given document before section-level grouping.

---

### `update_node_summary(node_id, summary, uri, username, password)` *(async)*

Updates the `summary` property of a single node by `node_id`.

```cypher
MATCH (n) WHERE n.node_id = $node_id SET n.summary = $summary
```

Called after each pass in `create_recursive_summaries_direct()`.

---

### `fetch_all_ontology_nodes(uri, username, password) -> List[KGNode]` *(async)*

Lightweight fetch of all ontology nodes for the re-embedding step. Only reads `node_id`, `name`, and `summary`.

```cypher
MATCH (n:ontology) RETURN n.node_id AS node_id, n.name AS name, n.summary AS summary
```

Returns minimal `KGNode` objects. Used after summarization to re-embed nodes on enriched summaries.

---

### `update_node_embeddings(updates, uri, username, password)` *(async)*

Batch-updates `embeddings` property on nodes. Processes in batches of 200.

```cypher
UNWIND $updates AS row
MATCH (n) WHERE n.node_id = row.node_id
SET n.embeddings = row.embeddings
```

**Input format**: `[{"node_id": str, "embeddings": list[float]}, ...]`

---

### `retrieve_doc_summaries_for_nodes(node_ids, uri, username, password) -> list` *(async)*

Given a list of ontology `node_id` strings, returns the names and summaries of all Document nodes that have INVOLVES edges to at least one of those nodes.

```cypher
MATCH (doc:Document)-[:INVOLVES]->(n:ontology)
WHERE n.node_id IN $node_ids
  AND doc.summary IS NOT NULL AND doc.summary <> ''
RETURN DISTINCT doc.name AS doc_name, doc.summary AS doc_summary
ORDER BY doc.name
```

**Returns**: `list[{"doc_name": str, "doc_summary": str}]`. For a cross-document question, might return summaries for Appraisal, Lease (AMAZON), Lease (FEDEX), and OM.

---

### `retrieve_related_nodes(node_ids, uri, username, password, max_total=30) -> list` *(async)*

Given a list of ontology `node_id` strings, returns 1-hop ontology neighbors connected via any edge type **except** taxonomy edges (`IS_PART_OF`, `INVOLVES`).

```cypher
MATCH (n:ontology)-[r]-(related:ontology)
WHERE n.node_id IN $node_ids
  AND NOT related.node_id IN $node_ids
  AND NOT type(r) IN ['IS_PART_OF', 'INVOLVES']
RETURN n.node_id AS source_id,
       n.name AS source_name,
       type(r) AS relation_type,
       r.summary AS relation_summary,
       related.node_id AS related_id,
       related.name AS related_name,
       related.summary AS related_summary,
       related.chapter AS related_chapter
LIMIT $max_total
```

**Key design decisions**:
- Uses `[r]` (wildcard) instead of `[r:RELATED_TO]` so it traverses **all** edge types created by APOC (`PAYS`, `OBLIGATES`, `MAINTAINS`, etc.), not just the generic `RELATED_TO` fallback.
- Uses `type(r)` (Neo4j function) to get the dynamic edge type name, not `r.type` (which is a property that only exists on `RELATED_TO` edges).
- Excludes `IS_PART_OF` and `INVOLVES` to avoid returning taxonomy-layer nodes.
- `max_total` caps the result set to prevent context explosion.

**Returns**: `list[dict]` — each dict has keys `source_id`, `source_name`, `relation_type`, `relation_summary`, `related_id`, `related_name`, `related_summary`, `related_chapter`.

**Example**: For a question about FedEx's lease obligations, if the vector search returns "Absolute Net Lease" (node_id=X), this function traverses:
```
(Absolute Net Lease) -[:OBLIGATES]-> (FedEx Ground Package System)
(Absolute Net Lease) -[:REQUIRES]-> (Structural Maintenance)
(Absolute Net Lease) -[:COVERS]-> (Foundation Stabilization)
```
These related nodes provide additional context that wasn't directly matched by vector search but is semantically connected via the knowledge graph.

---

### `drop_embeddings_index(uri, username, password)` *(sync)*

```cypher
DROP INDEX node_embeddings IF EXISTS
```

---

### `add_node_type_as_label(uri, username, password)` *(sync)*

Uses APOC to add each node's `node_type` property value as an additional Neo4j label.

```cypher
MATCH (n)
CALL apoc.create.addLabels(n, [n.node_type]) YIELD node
RETURN node
```

Called twice in `main()`: once after `create_taxonomy_graph` (so taxonomy nodes get labels for queries) and once after all concept nodes are inserted.

---

### `create_embeddings_index(uri, username, password, embeddings_dim=1536)` *(sync)*

Creates the cosine-similarity vector index on ontology node embeddings.

```cypher
CREATE VECTOR INDEX `node_embeddings` IF NOT EXISTS
FOR (n: ontology) ON (n.embeddings)
OPTIONS {indexConfig: {
    `vector.dimensions`: 1536,
    `vector.similarity_function`: 'cosine'
}}
```

The index name `node_embeddings` is hardcoded and referenced by `query_with_string()` in `llm.py`.

---

## llm.py

All LLM and embedding utility functions. Imports `AsyncOpenAI`; all public functions are async.

### `generate_text(prompt, sys_prompt, client, model, debug=False) -> str` *(async)*

Single LLM call with optional system prompt.

```python
messages = []
if sys_prompt:
    messages.append({"role": "system", "content": sys_prompt})
messages.append({"role": "user", "content": prompt})
response = await client.chat.completions.create(
    model=model, messages=messages, max_tokens=5000, temperature=TEMP_TEXT
)
return response.choices[0].message.content
```

`TEMP_TEXT=0` means deterministic output for all text generation.

---

### `generate_embedding(text, embed_client) -> list` *(async)*

Calls the OpenAI embeddings API with the configured model.

```python
response = await embed_client.embeddings.create(input=text, model=EMBEDDING_MODEL)
return response.data[0].embedding
```

Returns a 1536-dim `list[float]`. The same `AsyncOpenAI` client is used for both generation and embedding calls.

---

### `extract_first_json(text) -> Any | None` *(async)*

Stack-based parser that scans through LLM response text to find and return the first valid JSON object or array. Handles nested braces/brackets correctly.

**Algorithm**:
1. Iterates character by character.
2. Tracks a stack of opening delimiters (`{` or `[`). Records `start_index` at the first opening delimiter.
3. On closing delimiters: pops the stack. If the stack empties, attempts `json.loads(text[start_index:i+1])`.
4. On a successful parse, returns the parsed Python object.
5. On a mismatched delimiter, clears the stack and resets.
6. Returns `None` if no valid JSON is found.

This correctly handles LLM responses that embed JSON inside prose or Markdown fences.

---

### `structured_output_at_home(prompt, client, model, output_type, max_retry=3, debug=False) -> BaseModel` *(async)*

Full structured-output pipeline: serialises a Pydantic template instance to JSON, injects it into the system prompt, calls the LLM, extracts JSON from the response, and deserialises back to a Pydantic object. Retries up to `max_retry` times on deserialisation failure.

**Parameters**:
- `prompt` (`str`) — user prompt (the chunk text + extraction instructions)
- `client` (`AsyncOpenAI`) — LLM client
- `model` (`str`) — model identifier
- `output_type` (`BaseModel`) — a **template instance** (not the class) whose JSON schema guides the LLM
- `max_retry` (`int`, default `3`) — retry count on deserialisation failure

**Flow**:
```python
json_str  = await serialize_pydantic_object(output_type)      # model_dump_json()
sys_prompt = SYSTEM_PROMPT_TEMPLATE.format(json_object_template=json_str)
response  = await generate_text(prompt, sys_prompt, client, model)
response  = await extract_first_json(response)                 # parse JSON from text
try:
    return await deserialize_pydantic_object(type(output_type), response)  # model_validate()
except Exception:
    if max_retry == 0:
        raise
    return await structured_output_at_home(..., max_retry - 1)  # retry
```

The system prompt tells the LLM: "Generate a JSON object that follows exactly the format as below" followed by the template's JSON (which includes the real-estate-specific examples with dollar amounts, parties, and lease terms).

---

### `wrapper_function_with_limit(sema, func, *args, **kwargs) -> Any` *(async)*

Semaphore-guarded async function call.

```python
async with sema:
    return await func(*args, **kwargs)
```

Used to throttle `process_chunk` calls: `wrapper_function_with_limit(sem, process_chunk, chunk, ...)`.

---

### `summarize_nodes(center_node, child_nodes, template, model, client) -> str` *(async)*

Formats a center node and a list of child nodes into a summarization prompt, then calls `generate_text`.

**Parameters**:
- `center_node` (`KGNode`) — the node being summarized (Document, Deal, or synthetic section KGNode)
- `child_nodes` (`List[KGNode]`) — nodes whose content feeds into the summary
- `template` (`str`) — one of `ONT_NODE_SUMMARIZATION_PROMPT_TEMPLATE` or `CH_SUMMARIZATION_PROMPT_TEMPLATE`
- `model` (`str`) — `GPT4O_MINI` for section/document summaries, `GPT4O` for deal summaries
- `client` (`AsyncOpenAI`) — defaults to a new client from env if `None`

**Prompt assembly**:
```python
prompt = template.format(
    center_node=str(center_node),      # KGNode.__str__() -> "name + summary" block
    concept_nodes="\n".join(str(node) for node in child_nodes),
)
```

If `child_nodes` is empty, returns `"No related concepts found."` without an API call.

---

### `query_with_string(uri, username, password, query_str, embed_client, top_k=20) -> list` *(async)*

Vector similarity search over the `node_embeddings` Neo4j index.

```python
embeddings = await generate_embedding(query_str, embed_client)
# Then runs:
CALL db.index.vector.queryNodes('node_embeddings', $top_k, $embeddings)
YIELD node, score
RETURN node.name AS name, node.node_id AS id, node.summary AS summary,
       node.chapter AS chapter, node.documents AS documents, score
```

**Returns**: `list[dict]` — each dict has keys `name`, `id`, `summary`, `chapter`, `documents`, `score`. Results ordered by cosine similarity (highest first). Called by `qa.py` with `top_k=20`.

---

## prompts.py

All LLM prompt templates. Uses `llama_index.core.PromptTemplate` for all templates (enabling `.format()` with named variables).

### `SYSTEM_PROMPT_TEMPLATE`

**Used by**: `structured_output_at_home()` in `llm.py`.

**Purpose**: Instructs the LLM to produce JSON output matching the supplied template.

**Template text**:
```
You should generate a JSON output that follows exactly the format as below.
You are also given descriptions of each field you are supposed to fill in.
Return a JSON object that can be directly parsed by a program.
Your JSON object should include the JSON block markers.
Make sure that you output the full JSON object. It may involve multiple fields and lists.
JSON object template:
```json{json_object_template}```
```

Variable: `{json_object_template}` — filled with `model_dump_json()` output of `EXAMPLE_NODES_AND_RELS` (3 nodes + 2 relations, all real-estate-specific).

---

### `SAMPLE_JSON`

Not a template — a Python list used as the sample output injected into `TOC_EXTRACT_TEMPLATE`:

```python
[
    {"SECTION 1: PROPERTY DESCRIPTION": ["1.1 Location", "1.2 Building Specs"]},
    {"SECTION 2: FINANCIAL TERMS":       ["2.1 Base Rent", "2.2 NNN Obligations"]},
]
```

---

### `TOC_EXTRACT_TEMPLATE`

**Used by**: `get_table_of_content()` in `ingestion_v1.py`.

**Purpose**: Instructs GPT-4o to extract a structured table of contents from real estate document page images.

**Template text** (abbreviated):
```
You are provided with several images of a real estate document's table of contents.
Your task is to generate a JSON-formatted table of contents.
The table of contents should be a list of dictionaries. Each key is a section name
and the value is a list of sub-section names within that section.
If there is a higher-level grouping (e.g. Part or Chapter above a section), ignore it
and only return the section level.
Only return the JSON and nothing else.
Sample output:
{sample_json}
```

Variable: `{sample_json}` — filled with `SAMPLE_JSON`.

---

### `BOOK_IMAGE_TO_TEXT_TEMPLATE`

**Used by**: `ingest_pdf()` in `ingestion_v1.py` for each extracted image/table element.

**Template text**:
```
You are a helpful assistant. Your task is to provide a detailed description of the image.
If the image contains text, please transcribe it and describe how the text is laid out in the image.
Please be succinct and describe the image in 1 paragraph.
```

No variables.

---

### `NODE_GENERATION_TEMPLATE`

**Used by**: `process_chunk()` in `kg_generation_v1.py`.

**Purpose**: Real estate analyst concept and relationship extraction prompt. The core extraction engine. This is the most detailed prompt in the pipeline.

**Template text**:
```
You are a real estate analyst extracting key concepts, facts, entities, and terms
from a real estate document.

NODES -- extract financially and legally significant entities:
  * Parties (landlord, tenant, guarantor, broker)
  * Property details (address, building area, zoning, lot size)
  * Financial terms (base rent, escalations, security deposits, CAM charges)
  * Dates and periods (commencement, expiration, renewal options)
  * Obligations and conditions (maintenance, insurance, permitted use)
  * Valuations and comparables

Each node name must be concrete and specific (e.g., 'Base Rent Years 1-5' not 'Rent').
Provide a brief factual summary with exact figures, dates, and dollar amounts.
Label should be a single word: Party, Property, Valuation, LeaseTerm, Obligation,
Date, Amount, Condition, Zoning, Insurance, or RentEscalation.

RELATIONSHIPS -- connect every pair of nodes that have a meaningful link.
Use the exact same names in relationships as in nodes.
Relationship name must be a specific verb phrase (1-3 words) such as:
  PAYS, LEASES_TO, REQUIRES, RESTRICTS, SECURES, COMMENCES_ON, EXPIRES_ON,
  ESCALATES_TO, COVERS, PERMITS, OBLIGATES, GUARANTEES, LOCATED_AT, RENEWS_FOR,
  INSURES, MAINTAINS, REPLACES, EXCEEDS, EQUALS, AMENDS
Do NOT use generic names like 'RELATES_TO' or 'ASSOCIATED_WITH'.
Provide a subject-verb-object summary for each relationship.
---------------------
Document Section: {chapter}
{text}
---------------------
```

Variables:
- `{chapter}` — the stamped section label, e.g., `"Lease (FEDEX) | ARTICLE 6: NET LEASE"`
- `{text}` — the chunk text from `chunks.json`

**Key design choices**:
- Lists specific entity types and label names to guide extraction
- Lists specific verb phrases to avoid generic relationships
- Requires concrete names with dollar amounts ("Base Rent Years 1-5" not "Rent")
- The `{chapter}` context helps the LLM calibrate extraction for the right document type

---

### `ONT_NODE_SUMMARIZATION_PROMPT_TEMPLATE`

**Used by**: `create_recursive_summaries_direct()` — Pass 1 (section-level).

**Template text** (with env values expanded):
```
You are a real estate analyst summarizing key facts from a section of a real estate document.
These concepts are all extracted from one section of a Document
in a real estate Deal.
Synthesize these into a coherent paragraph covering the financial, legal,
and operational details relevant to this section.
Document Section: {center_node}
Concept nodes: {concept_nodes}
```

---

### `CH_SUMMARIZATION_PROMPT_TEMPLATE`

**Used by**: `create_recursive_summaries_direct()` — Pass 2 (document-level) with `GPT4O_MINI` and Pass 3 (deal-level) with `GPT4O`.

**Template text** (with env values expanded):
```
You are a real estate analyst writing a summary of a Document
(document type) within a real estate Deal (deal).
You are given a list of section summaries from this Document.
Synthesize these into a single cohesive paragraph capturing the key
financial, legal, and operational information in this document.
Document: {center_node}
Section summaries: {concept_nodes}
```

---

## imgs.py

Provides PDF-to-image conversion and base64 image utilities. Only used by `ingestion_v1.py`.

### Functions

| Function | Signature | Description |
|---|---|---|
| `get_image_resolution(image_path)` | `(str) -> (int, int)` | Opens an image with Pillow and returns `(width, height)` in pixels. Used to filter out low-resolution extracted images (< 200px). |
| `encode_image(image_path)` | `async (str) -> str` | Reads an image file in binary mode and returns a base64-encoded string. Note: declared `async` but contains no `await` — uses synchronous file I/O. |
| `pdf_to_base64_images(pdf_path)` | `(str) -> list[str]` | Uses `pdf2image.convert_from_path` to render all PDF pages as JPEG images, then base64-encodes each. Returns a list of base64 strings. |
| `resize_base64_image(img_b64, max_size=2000)` | `(str, int) -> str` | Decodes a base64 image, resizes to fit within `max_size x max_size` pixels using Pillow's `LANCZOS` filter (preserving aspect ratio), and returns a new base64 string. |
| `get_and_resize_page_img(path, max_size=2000)` | `(str, int) -> list[str]` | Convenience wrapper: calls `pdf_to_base64_images` then resizes each page image. Primary entry point called by `ingest_pdf()`. |

**Dependencies**: `Pillow` (PIL), `pdf2image` (wraps `poppler`).
