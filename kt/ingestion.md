# ingestion_v1.py — PDF Ingestion

## Overview

`ingestion_v1.py` is the first stage of the pipeline. It accepts one or more real estate PDF files, converts them to structured text chunks, and writes three JSON intermediates per PDF that `kg_generation_v1.py` consumes. All PDF parsing is done locally with the `unstructured` library (hi_res OCR strategy via HuggingFace). LLM calls are made only for TOC extraction and image/table description.

---

## Data Flow

```
PDF file
 -> get_and_resize_page_img()   -> page_imgs (list of base64 JPEG strings, capped at MAX_PAGES)
 -> get_table_of_content()      -> toc dict  {"SECTION 1: ...": ["1.1 ...", "1.2 ..."], ...}
 -> partition_pdf(hi_res)       -> elements  (Title, Text, Table, Image unstructured objects)
 -> extract_chapter_from_elements() -> chapter_dict  {0: "SECTION 1: ...", 1: "SECTION 1: ...", ...}
 -> [for each USImage element]
     encode_image() + resize_base64_image()
     -> image_to_text()         -> text description written back to element.metadata.text
 -> chunk_by_title(max_characters=1500, new_after_n_chars=500)
     -> chunks (list of CompositeElement objects)
 -> Chunk-level chapter assignment: scan each chunk's text against TOC
    patterns, write matched chapter into chunk['metadata']['chapter']
 -> Output written to data/intermediate/<deal_folder>/<pdf_stem>/
     chunks.json        — serialised chunk list (with optional metadata.chapter)
     chapter_dict.json  — 0-indexed page -> section name
     chapter_lo.json    — raw TOC dict (section name -> sub-item list)
     images/            — extracted image/table files
 -> data/.last_output.json  — manifest pointing to the most recent run
```

**KEY FACT**: `chunks.json` now contains an optional `metadata.chapter` field per chunk, set by the chunk-level chapter assignment in Step A8. This is a more accurate chapter label than the page-level `chapter_dict.json` for dense multi-article documents. `kg_generation_v1.py` prefers chunk-level chapter when present, falling back to page-level.

**NOTE on `chapter_lo.json`**: This file is written to disk and holds the sub-item list for each TOC section (the values of the TOC dict). It is **not read** by the current `kg_generation_v1.py` pipeline.

---

## Module-Level Globals

| Name | Source | Value / Purpose |
|---|---|---|
| `DATA_DIR` | `.env` `DATA_DIR` | `"./data"` — root data directory |
| `HF_TOKEN` | `.env` `HF_TOKEN` | HuggingFace token for `unstructured` hi_res OCR model download |
| `TOC_PAGE_RANGE` | `.env` `TOC_PAGE_RANGE` | e.g. `[16, 16]` — first page range tried for TOC extraction |
| `MAX_PAGES` | `.env` `MAX_PAGES` | `0` = all pages; any positive int limits processing |
| `openai_client` | `AsyncOpenAI` | Shared async OpenAI client used for all LLM calls |

---

## Functions

### `_normalize(text)`

**Purpose**: Lowercases text, strips colons/punctuation/special characters, and collapses whitespace. Used for fuzzy string matching between TOC chapter names and element/chunk text.

**Parameters**:
- `text` (`str`) — raw text to normalize

**Returns**: `str` — cleaned, lowercase, single-spaced string.

**Key logic**:
```python
t = text.lower()
t = re.sub(r'[:\-\u2013\u2014,;.\'\"()]+', ' ', t)  # strip punctuation
return re.sub(r'\s+', ' ', t).strip()                  # collapse whitespace
```

**Example**:
```python
_normalize("ARTICLE 6: NET LEASE")  # -> "article 6 net lease"
_normalize("$150,000 Letter of Credit")  # -> "$150 000 letter of credit"
```

---

### `extract_chapter_from_elements(elements, toc_chapters, max_pages, fallback_chapter)`

**Purpose**: Builds a `{page_number -> chapter_name}` dictionary (0-indexed pages) by walking `unstructured` elements and matching them against the keys of the extracted TOC. Makes zero API calls — purely local string matching with three priority levels.

**Parameters**:
- `elements` (`list`) — raw `unstructured` element objects returned by `partition_pdf`
- `toc_chapters` (`dict`) — TOC dict with section names as keys
- `max_pages` (`int`) — total number of pages processed; controls the size of the filled list
- `fallback_chapter` (`str`, default `"General"`) — used to backfill any remaining unmapped pages

**Returns**: `dict[int, str]` — 0-indexed page number -> section name string. Every page is guaranteed to have a non-None value.

**Key logic — three-priority matching**:

For each TOC chapter name, pre-compute:
```python
norm_full = _normalize(chap)           # "article 6 net lease"
prefix_re = r'\barticle\s*6\b'        # word-boundary prefix match (if applicable)
tail_norm = _normalize("NET LEASE")    # descriptive tail after numbering (if > 5 chars)
```

Then for each element in the PDF:
1. **Priority 1 — Full normalized match**: `norm_full in el_norm` (e.g., "article 6 net lease" found in the element text)
2. **Priority 2 — Prefix with word boundaries**: `prefix_re.search(el_norm)` — matches "article 6" but NOT "article 60" or numbers inside dollar amounts like "$6.00"
3. **Priority 3 — Descriptive tail**: `tail_norm in el_norm` for shorter elements (< 200 chars) — catches headings that use the description without the numbering

After matching:
```python
filled = [chapter_dict.get(p) for p in range(max_pages)]
filled = ffill_list(filled)                # forward-fill Nones
filled = fill_from_above_and_below(filled) # neighbor-fill isolated Nones
# Backfill: any remaining Nones get fallback (never leave pages unmapped)
first_valid = next((v for v in filled if v is not None), fallback_chapter)
filled = [v if v is not None else first_valid for v in filled]
```

**Example for FedEx lease** (14 pages, 50 articles):
```json
{
  "0": "ARTICLE 1: LEASED PREMISES",
  "1": "ARTICLE 1: LEASED PREMISES",
  "2": "ARTICLE 3: RENT",
  "3": "ARTICLE 5: SECURITY DEPOSIT",
  "5": "ARTICLE 6: NET LEASE",
  "7": "ARTICLE 10: REPAIRS AND MAINTENANCE",
  "10": "ARTICLE 20: SUBORDINATION",
  "13": "ARTICLE 50: MISCELLANEOUS"
}
```

---

### `ffill_list(data)`

**Purpose**: Forward-fills `None` values in a list with the most recently seen non-`None` value.

**Parameters**:
- `data` (`list`) — input list with possible `None` gaps

**Returns**: `list` — same length, `None` values replaced by the last preceding non-`None` value (leading `None`s remain if no prior value exists).

**Key logic**: Single pass, tracking `last_valid`; replaces `data[i]` in-place on a copy.

---

### `fill_from_above_and_below(data)`

**Purpose**: Fills isolated `None` gaps where the element immediately above and below are identical.

**Parameters**:
- `data` (`list`) — list that may still have isolated `None`s after `ffill_list`

**Returns**: `list` — same list with qualifying `None` positions filled.

**Key logic**: For position `i`, checks `data[i-1]` and `data[i+1]`; if both are non-`None` and equal, sets `data[i] = data[i-1]`.

---

### `image_to_text(lst_base64_imgs, prompt, client, model, max_retries=4)`

**Purpose**: Sends a list of base64-encoded images plus a text prompt to a GPT-4o vision model and returns the model's text response. Used for both TOC extraction (page images) and image/table description (extracted image files).

**Parameters**:
- `lst_base64_imgs` (`list[str]`) — list of base64 JPEG strings; each is embedded as `data:image/jpeg;base64,...` in the OpenAI message
- `prompt` (`str`) — text instruction appended after all images in the content array
- `client` (`AsyncOpenAI`) — async OpenAI client
- `model` (`str`) — model identifier; always `GPT4O` ("gpt-4o") in practice
- `max_retries` (`int`, default `4`) — number of retry attempts on rate-limit errors

**Returns**: `str` — raw text response from the model.

**Key logic**:
1. Builds an OpenAI `content` list: one `image_url` entry per image, then a single `text` entry for the prompt.
2. Calls `client.chat.completions.create` with `max_tokens=10000` and `temperature=TEMP_IMG` (0.5).
3. On any exception containing `"rate_limit"` or `"429"`, waits `2^attempt * 3` seconds (3 -> 6 -> 12 -> 24 s) and retries.
4. All other exceptions are re-raised immediately.
5. Raises `RuntimeError` after exhausting all retries.

---

### `get_table_of_content(client, page_imgs, book_name)`

**Purpose**: Extracts a structured table of contents from a real estate PDF by sending page images to GPT-4o vision. Tries multiple page ranges in order; falls back to an LLM-inferred structure if all image-based attempts fail.

**Signature**: `async def get_table_of_content(client: AsyncOpenAI, page_imgs: list, book_name: str = "Book")`

**Parameters**:
- `client` (`AsyncOpenAI`) — async OpenAI client
- `page_imgs` (`list[str]`) — all page images as base64 strings (already capped to `MAX_PAGES`)
- `book_name` (`str`) — document display name; used only in the fallback prompt

**Returns**: `list[dict]` — list of single-key dicts, each mapping a section name to a list of sub-section names. Example:
```python
[
    {"ARTICLE 1: LEASED PREMISES": ["1.1 Location"]},
    {"ARTICLE 2: TERM": ["2.1 Commencement Date", "2.2 Early Possession"]},
    {"ARTICLE 6: NET LEASE": ["6.1 Absolute Net"]},
]
```

**Key logic**:
1. Builds `toc_extract_prompt` from `TOC_EXTRACT_TEMPLATE` with `SAMPLE_JSON` injected.
2. Tries four page ranges in order:
   - `(TOC_PAGE_RANGE[0], TOC_PAGE_RANGE[1])` — from `.env`
   - `(0, 3)`, `(1, 5)`, `(3, 8)` — progressively wider fallback windows
3. For each range: calls `image_to_text()`, then `extract_first_json(strip_json_markers(response))`.
4. If the parsed result is a non-empty list, returns it immediately.
5. If all image ranges fail, calls GPT-4o text-only to fabricate a plausible TOC for the document type.
6. Final fallback: returns `[{"General Content": ["Key Facts"]}]`.

---

### `strip_json_markers(json_string)`

**Purpose**: Removes Markdown code-fence markers (`` ```json `` at the start, `` ``` `` at the end) that GPT models often prepend/append to JSON responses.

**Parameters**:
- `json_string` (`str`) — raw LLM response

**Returns**: `str` — cleaned string with fences stripped and surrounding whitespace removed.

---

### `wrapper_with_sema(func, sem, **kwargs)`

**Purpose**: Thin semaphore wrapper. Acquires `sem`, calls `func(**kwargs)`, releases on completion. Used for throttling concurrent image description calls.

**Parameters**:
- `func` — async function to call
- `sem` (`asyncio.Semaphore`) — concurrency limiter
- `**kwargs` — forwarded to `func`

---

### `ingest_pdf(pdf_path, deal_folder=None)`

**Purpose**: Master ingestion function for one PDF file. Orchestrates TOC extraction, PDF partitioning, chapter mapping, image description, chunking, chunk-level chapter assignment, and writes all intermediate outputs to disk.

**Signature**: `async def ingest_pdf(pdf_path: Path, deal_folder: str = None)`

**Parameters**:
- `pdf_path` (`Path`) — absolute or relative path to the PDF file
- `deal_folder` (`str | None`) — name of the deal subfolder under `data/`; used to scope the intermediate directory. If `None`, intermediates land directly under `data/intermediate/<pdf_stem>/`

**Returns**: `dict` — manifest dict with keys `stem`, `intermediate_dir`, `book_name`, `pdf_path`.

**Key logic walkthrough**:

1. **Directory setup**: derives `pdf_stem` from filename; constructs `intermediate_dir` as `data/intermediate/<deal_folder>/<pdf_stem>/` (or without `deal_folder` for legacy layout). Creates `images/` subdirectory.

2. **Page image extraction**: calls `get_and_resize_page_img(pdf_path)` from `imgs.py` to convert all PDF pages to base64 JPEGs (max 2000x2000). If `MAX_PAGES > 0`, truncates the list.

3. **TOC extraction**: calls `get_table_of_content()`. Converts the returned list of dicts to a single flat dict: `toc = {k: v for d in toc for k, v in d.items()}`.

4. **PDF partitioning**: calls `partition_pdf()` with `strategy="hi_res"`. Key arguments:
   - `extract_images_in_pdf=True`, `extract_image_block_types=["Image", "Table"]` — saves images to `image_dir`
   - `extract_image_block_to_payload=False` — saves to files, not inline
   - `pages_to_process` — list `[1, 2, ..., MAX_PAGES]` (1-indexed)
   - `token=HF_TOKEN` — for HuggingFace OCR model download

5. **Chapter mapping**: calls `extract_chapter_from_elements(elements, toc, len(page_imgs), fallback_chapter=first_toc_key)`. Writes result to `chapter_dict.json`.

6. **TOC write**: writes the raw `toc` dict to `chapter_lo.json`.

7. **Image description**: filters `USImage` elements to those with `image_path` set and minimum resolution > 200px on either dimension. For each valid image:
   - `encode_image()` reads the file to base64
   - `resize_base64_image()` caps at 2000px
   - Calls `image_to_text()` via `wrapper_with_sema` (semaphore of 10 concurrent calls)
   - Writes the returned text back to `el.metadata.text`

8. **Chunking**: calls `chunk_by_title(elements, max_characters=1500, new_after_n_chars=500)`.
   - `new_after_n_chars=500`: starts a new chunk at the next Title element after 500 chars. **Critical for dense multi-article documents** — prevents merging Articles 6+7 in the FedEx lease.
   - `max_characters=1500`: hard cap; force-splits if no Title appears within 1500 chars.

9. **Chunk-level chapter assignment**: For each chunk, scans its text against the TOC patterns using the same `_normalize()` and three-priority matching as `extract_chapter_from_elements()`. If a match is found, writes it into `chunk['metadata']['chapter']`.

   ```python
   toc_patterns = []
   for chap in toc.keys():
       norm_full = _normalize(chap)
       prefix_re = re.compile(r'\barticle\s*6\b')  # example
       tail_norm = _normalize("NET LEASE")           # example
       toc_patterns.append((chap, norm_full, prefix_re, tail_norm))

   for chunk in chunk_dicts:
       text_norm = _normalize(chunk['text'])
       matched_chapter = None
       for chap, norm_full, prefix_re, tail_norm in toc_patterns:
           if norm_full in text_norm:
               matched_chapter = chap
           elif prefix_re and prefix_re.search(text_norm):
               matched_chapter = chap
           elif tail_norm and tail_norm in text_norm and len(text_norm) < 3000:
               matched_chapter = chap
       if matched_chapter:
           chunk['metadata']['chapter'] = matched_chapter
   ```

   For a FedEx chunk containing "ARTICLE 6: NET LEASE. This is an Absolute Net lease...", the chunk gets `metadata.chapter = "ARTICLE 6: NET LEASE"` regardless of which page it's on.

   **Note**: The last-match-wins approach in the loop means if a chunk mentions multiple articles, it gets the last one matched. In practice this is correct because chunks are small enough (500-1500 chars) to contain at most one article header.

10. **Write outputs**: Serialises chunk dicts and writes to `chunks.json`. Writes manifest to `data/.last_output.json`.

---

### `main()`

**Purpose**: Entry point. Discovers deal subdirectories under `DATA_DIR`, then ingests all PDFs found in each. Falls back to scanning the root `DATA_DIR` for PDFs if no subdirectories exist (legacy single-PDF mode).

**Key logic**:
1. Lists non-hidden, non-`intermediate` directories under `data/` as deal folders.
2. For each deal folder: `glob("*.pdf")`, then calls `ingest_pdf(pdf_path, deal_dir.name)` for each PDF.
3. If no deal folders exist: scans `data/` root for PDFs and calls `ingest_pdf(pdf_path)` (no `deal_folder`).

**Example output for 74 Amity Street**:
```
Found 1 deal folder(s): ['74_amity_street']
  Deal '74_amity_street': 6 PDF(s) -> ['74 Amity Street - Appraisal.pdf',
    '74 Amity Street - Lease - Amazon.pdf', '74 Amity Street - Lease - DHL.pdf',
    '74 Amity Street - Lease - FedEx.pdf', '74 Amity Street - Offering Memorandum.pdf',
    '74 Amity Street - Operating Statement.pdf']
```

---

## Intermediate File Formats

### `chunks.json`

A JSON array of serialised `unstructured` `CompositeElement` objects. Each entry is a dict with at least:

```json
{
  "type": "CompositeElement",
  "text": "ARTICLE 6: NET LEASE. This is an Absolute Net lease. Tenant shall be responsible for all costs...",
  "metadata": {
    "page_number": 5,
    "chunk_order": 23,
    "filename": "74 Amity Street - Lease - FedEx.pdf",
    "filetype": "application/pdf",
    "chapter": "ARTICLE 6: NET LEASE"
  }
}
```

**`metadata.chapter`** (optional): Set by the chunk-level chapter assignment in `ingest_pdf()`. Only present when the chunk's text matches a TOC pattern. `kg_generation_v1.py` checks for this field first; if absent, falls back to `chapter_dict.json` page-level lookup.

**`page_number`** is 1-indexed as returned by `unstructured`. `kg_generation_v1.py` looks up `str(page_number - 1)` (0-indexed) in `chapter_dict` for the page-level fallback.

**`chunk_order`** is re-assigned by `kg_generation_v1.py` when it loads all chunks across all PDFs and re-indexes them globally.

### `chapter_dict.json`

A JSON object mapping 0-indexed page number strings to section names:

```json
{
  "0": "ARTICLE 1: LEASED PREMISES",
  "1": "ARTICLE 1: LEASED PREMISES",
  "2": "ARTICLE 3: RENT",
  "5": "ARTICLE 6: NET LEASE",
  "7": "ARTICLE 10: REPAIRS AND MAINTENANCE"
}
```

All pages are guaranteed to have a non-None value due to the backfill logic.

### `chapter_lo.json`

The raw TOC dict as returned by GPT-4o (after list-to-dict flattening):

```json
{
  "ARTICLE 1: LEASED PREMISES": ["1.1 Location"],
  "ARTICLE 6: NET LEASE": ["6.1 Absolute Net"],
  "ARTICLE 7: INSURANCE": ["7.1 Property Insurance"]
}
```

Not consumed by `kg_generation_v1.py` in the current pipeline.

### `images/`

Directory of JPEG/PNG files for every Image and Table element extracted by `partition_pdf`. Descriptions generated by `image_to_text()` are written into each element's `metadata.text` before chunking, so they appear in `chunks.json`.

---

## Error Handling Notes

- Rate-limit errors on vision calls retry with exponential backoff (up to 4 attempts).
- Images below 200px on either dimension are silently skipped.
- TOC extraction degrades gracefully through four page ranges -> text-only fallback -> minimal single-section fallback.
- `extract_chapter_from_elements()` guarantees no None pages via backfill with `fallback_chapter`.
- `partition_pdf` errors will propagate as uncaught exceptions and abort the current PDF.
