import os
import tqdm
from tqdm.asyncio import tqdm_asyncio
import asyncio
import json
import re
import logging
from pathlib import Path
from rich.console import Console
from openai import AsyncOpenAI
from dotenv import load_dotenv
from unstructured.partition.pdf import partition_pdf
from unstructured.documents.elements import Image as USImage, Title as USTitle
from unstructured.chunking.title import chunk_by_title

from shared.utils.constants import TEMP_IMG, GPT4O
from shared.utils.prompts import (TOC_EXTRACT_TEMPLATE,
                                  BOOK_IMAGE_TO_TEXT_TEMPLATE,
                                  SAMPLE_JSON,
                                  )
from shared.utils.imgs import resize_base64_image, get_and_resize_page_img, get_image_resolution, encode_image
from shared.utils.llm import extract_first_json

load_dotenv()

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

console = Console()

DATA_DIR = os.getenv("DATA_DIR", "./data")
HF_TOKEN = os.getenv("HF_TOKEN")
TOC_PAGE_RANGE = list(map(int, os.getenv("TOC_PAGE_RANGE", "1,3").split(',')))
MAX_PAGES = int(os.getenv("MAX_PAGES", "40"))  # Limit pages processed to avoid rate limits

openai_client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))


async def image_to_text(lst_base64_imgs, prompt, client: AsyncOpenAI, model, max_retries=4):
    """Inputs a list of images in base64 format and a prompt.
    Returns the text output from the model. Retries on rate limit errors."""
    content = []
    for img in lst_base64_imgs:
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{img}"}
        })
    content.append({"type": "text", "text": prompt})
    for attempt in range(max_retries):
        try:
            response = await client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": content}],
                max_tokens=10000,
                temperature=TEMP_IMG,
            )
            return response.choices[0].message.content
        except Exception as e:
            if "rate_limit" in str(e).lower() or "429" in str(e):
                wait = 2 ** attempt * 3  # 3, 6, 12, 24 seconds
                logger.warning(f"Rate limit hit, waiting {wait}s (attempt {attempt+1}/{max_retries})")
                await asyncio.sleep(wait)
            else:
                raise
    raise RuntimeError(f"Failed after {max_retries} retries due to rate limits")


def _normalize(text: str) -> str:
    """Lowercase, strip colons/punctuation, collapse whitespace for fuzzy matching."""
    t = text.lower()
    t = re.sub(r'[:\-–—,;.\'\"()]+', ' ', t)
    return re.sub(r'\s+', ' ', t).strip()


def extract_chapter_from_elements(elements, toc_chapters: dict, max_pages: int,
                                  fallback_chapter: str = "General") -> dict:
    """Build page→chapter mapping from ALL elements. Zero API calls.

    Strategy (highest-priority match wins):
      1. Full normalized chapter name found as substring in element text.
      2. "article 1" / "section 2" style prefix matched with word boundaries
         so it won't false-trigger on "$1.50" or "21.5%".
      3. Significant-word match: the descriptive tail of the chapter name
         (e.g., "leased premises" from "ARTICLE 1: LEASED PREMISES") found
         as a substring — catches headings that omit the numbering.

    After matching, forward-fill → neighbor-fill → backfill remaining Nones
    with `fallback_chapter` so no page is ever None.
    """
    chapter_names = list(toc_chapters.keys())

    # Pre-compute match patterns per chapter
    chapter_patterns = []  # list of (chap_name, norm_full, prefix_regex, tail_norm)
    for chap in chapter_names:
        norm_full = _normalize(chap)

        # Regex for "article 1", "section 2" etc. with word boundaries
        prefix_re = None
        m = re.match(r'^(article|section|part|chapter)\s*(\d+)', chap.lower())
        if m:
            # Match "article 1" or "article1" but NOT inside "article 10" or "$1.50"
            prefix_re = re.compile(
                rf'\b{re.escape(m.group(1))}\s*{re.escape(m.group(2))}\b'
            )

        # Descriptive tail: everything after the first colon or number prefix
        tail = re.sub(r'^(article|section|part|chapter)\s*\d+\s*[:\-–—]?\s*', '', chap, flags=re.I).strip()
        tail_norm = _normalize(tail) if len(tail) > 5 else None  # ignore very short tails

        chapter_patterns.append((chap, norm_full, prefix_re, tail_norm))

    chapter_dict = {}
    current_chapter = None

    for el in elements:
        page_num = (el.metadata.page_number or 1) - 1  # 0-indexed
        el_text = el.text.strip() if hasattr(el, 'text') and el.text else ""

        if el_text:
            el_norm = _normalize(el_text)
            matched = False
            for chap, norm_full, prefix_re, tail_norm in chapter_patterns:
                # Priority 1: full normalized name
                if norm_full in el_norm:
                    current_chapter = chap
                    matched = True
                    break
                # Priority 2: prefix with word boundaries ("article 1")
                if prefix_re and prefix_re.search(el_norm):
                    current_chapter = chap
                    matched = True
                    break
                # Priority 3: descriptive tail ("leased premises")
                if tail_norm and tail_norm in el_norm and len(el_norm) < 200:
                    current_chapter = chap
                    matched = True
                    break

        if current_chapter is not None:
            chapter_dict[page_num] = current_chapter

    filled = [chapter_dict.get(p) for p in range(max_pages)]
    filled = ffill_list(filled)
    filled = fill_from_above_and_below(filled)

    # Backfill: any remaining Nones get the fallback (never leave pages unmapped)
    first_valid = next((v for v in filled if v is not None), fallback_chapter)
    filled = [v if v is not None else first_valid for v in filled]

    return {i: v for i, v in enumerate(filled)}


async def wrapper_with_sema(func, sem, **kwargs):
    async with sem:
        return await func(**kwargs)


def ffill_list(data: list) -> list:
    filled_data = data[:]
    last_valid = None
    for i, value in enumerate(filled_data):
        if value is not None:
            last_valid = value
        else:
            filled_data[i] = last_valid
    return filled_data


def fill_from_above_and_below(data: list) -> list:
    for i, value in enumerate(data):
        above = data[i-1] if i > 0 else None
        below = data[i+1] if i < len(data) - 1 else None
        if above is not None and below is not None and above == below:
            data[i] = above
    return data


async def get_table_of_content(client: AsyncOpenAI, page_imgs: list, book_name: str = "Book"):
    toc_extract_prompt = TOC_EXTRACT_TEMPLATE.format(sample_json=SAMPLE_JSON)
    # Try multiple page ranges to find the TOC
    for start, end in [(TOC_PAGE_RANGE[0], TOC_PAGE_RANGE[1]), (0, 3), (1, 5), (3, 8)]:
        if end > len(page_imgs):
            end = len(page_imgs)
        if start >= end:
            continue
        response = await image_to_text(
            lst_base64_imgs=page_imgs[start:end],
            prompt=toc_extract_prompt,
            client=client,
            model=GPT4O
        )
        parsed = await extract_first_json(strip_json_markers(response))
        if parsed and isinstance(parsed, list) and len(parsed) > 0:
            logger.info(f"Extracted TOC from pages {start}-{end}: {len(parsed)} chapters")
            return parsed
        logger.warning(f"TOC extraction failed for pages {start}-{end}, trying next range...")

    # Fallback: ask the model to infer a section structure from the document title
    logger.warning("Could not extract TOC from PDF images. Using LLM to infer structure from document title.")
    fallback_response = await client.chat.completions.create(
        model=GPT4O,
        messages=[{
            "role": "user",
            "content": f"Create a simple JSON table of contents for a real estate document titled '{book_name}'. "
                       f"Return a JSON array where each entry is a dict with section name as key and list of 2-3 sub-section names as value. "
                       f"Include 3-5 typical sections for this document type. Return only JSON, no explanation."
        }],
        max_tokens=1000,
        temperature=0,
    )
    fallback_text = fallback_response.choices[0].message.content
    parsed = await extract_first_json(strip_json_markers(fallback_text))
    if parsed:
        logger.info(f"Generated fallback TOC with {len(parsed)} sections")
        return parsed
    # Last resort: minimal single-section TOC
    logger.warning("Using minimal fallback TOC")
    return [{"General Content": ["Key Facts"]}]


def strip_json_markers(json_string):
    json_string = re.sub(r'^```json\s*', '', json_string)
    json_string = re.sub(r'```$', '', json_string)
    return json_string.strip()


async def ingest_pdf(pdf_path: Path, deal_folder: str = None):
    """Ingest a single PDF file. Uses the PDF stem as a deterministic intermediate dir name.
    If deal_folder is given, intermediate output is scoped under intermediate/<deal_folder>/<pdf_stem>/."""
    pdf_stem = pdf_path.stem
    book_name = pdf_stem.replace("_", " ").replace("-", " ").title()
    if deal_folder:
        intermediate_dir = os.path.join(DATA_DIR, "intermediate", deal_folder, pdf_stem)
    else:
        intermediate_dir = os.path.join(DATA_DIR, "intermediate", pdf_stem)
    image_dir = os.path.join(intermediate_dir, "images")

    os.makedirs(intermediate_dir, exist_ok=True)
    os.makedirs(image_dir, exist_ok=True)

    logger.info(f"=== Ingesting: {pdf_path.name} → '{book_name}' ===")
    logger.info(f"Intermediate dir: {intermediate_dir}")

    logger.info(f"Extracting page images...")
    page_imgs = get_and_resize_page_img(str(pdf_path))
    if MAX_PAGES and len(page_imgs) > MAX_PAGES:
        logger.info(f"Limiting to first {MAX_PAGES} pages (total: {len(page_imgs)})")
        page_imgs = page_imgs[:MAX_PAGES]
    logger.info(f"Processing {len(page_imgs)} pages")

    toc = await get_table_of_content(openai_client, page_imgs, book_name)
    toc = {k: v for d in toc for k, v in d.items()}
    logger.info(f"Extracted TOC with {len(toc)} chapters")

    num_pages = len(page_imgs)
    pages_to_process = list(range(1, num_pages + 1)) if not MAX_PAGES else list(range(1, MAX_PAGES + 1))
    logger.info(f"Starting PDF partitioning (hi_res strategy, {len(pages_to_process)} pages)...")
    elements = partition_pdf(
        filename=str(pdf_path),
        strategy="hi_res",
        extract_images_in_pdf=True,
        extract_image_block_types=["Image", "Table"],
        extract_image_block_to_payload=False,
        extract_image_block_output_dir=image_dir,
        url=None,
        max_partitions=None,
        starting_page_number=1,
        pages_to_process=pages_to_process,
        token=HF_TOKEN
    )
    logger.info(f"Partitioned PDF into {len(elements)} elements")

    page_chp = extract_chapter_from_elements(elements, toc, len(page_imgs),
                                              fallback_chapter=list(toc.keys())[0] if toc else book_name)
    mapped_count = len(set(page_chp.values()))
    logger.info(f"Completed page-chapter mapping (text-based, 0 API calls) — {mapped_count} unique chapters")

    with open(os.path.join(intermediate_dir, 'chapter_dict.json'), 'w') as f:
        json.dump(page_chp, f)
    with open(os.path.join(intermediate_dir, 'chapter_lo.json'), 'w') as f:
        json.dump(toc, f)

    # Generate text descriptions for extracted images/tables
    valid_images = []
    for el in elements:
        if isinstance(el, USImage) and el.metadata.image_path is not None:
            if min(get_image_resolution(el.metadata.image_path)) < 200:
                continue
            valid_images.append(el)
    logger.info(f"Found {len(valid_images)} valid images/tables to describe")

    if valid_images:
        semaphore = asyncio.Semaphore(10)
        tasks = []
        for el in tqdm.tqdm(valid_images, desc="Encoding images"):
            base64_img = await encode_image(el.metadata.image_path)
            resized = resize_base64_image(base64_img)
            tasks.append(wrapper_with_sema(
                image_to_text, semaphore,
                lst_base64_imgs=[resized],
                prompt=BOOK_IMAGE_TO_TEXT_TEMPLATE.format(),
                client=openai_client,
                model=GPT4O
            ))
        responses = await tqdm_asyncio.gather(*tasks, desc="Generating image descriptions")
        for el, txt in zip(valid_images, responses):
            el.metadata.text = txt
        logger.info("Generated text descriptions for all images/tables")

    chunks = chunk_by_title(elements, max_characters=1500, new_after_n_chars=500)

    # Assign chapter to each chunk by scanning its text against TOC patterns.
    # This replaces the page-level chapter_dict lookup for dense multi-article docs.
    toc_patterns = []
    for chap in toc.keys():
        norm_full = _normalize(chap)
        prefix_re = None
        m = re.match(r'^(article|section|part|chapter)\s*(\d+)', chap.lower())
        if m:
            prefix_re = re.compile(rf'\b{re.escape(m.group(1))}\s*{re.escape(m.group(2))}\b')
        tail = re.sub(r'^(article|section|part|chapter)\s*\d+\s*[:\-–—]?\s*', '', chap, flags=re.I).strip()
        tail_norm = _normalize(tail) if len(tail) > 5 else None
        toc_patterns.append((chap, norm_full, prefix_re, tail_norm))

    chunk_dicts = [el.to_dict() for el in chunks]
    for chunk in chunk_dicts:
        text = chunk.get('text', '')
        if not text:
            continue
        text_norm = _normalize(text)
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

    with open(os.path.join(intermediate_dir, 'chunks.json'), 'w') as f:
        json.dump(chunk_dicts, f)
    logger.info(f"Saved {len(chunk_dicts)} chunks")

    # Write manifest so kg_generation_v1.py can find this run
    manifest = {
        "stem": pdf_stem,
        "intermediate_dir": intermediate_dir,
        "book_name": book_name,
        "pdf_path": str(pdf_path),
    }
    with open(os.path.join(DATA_DIR, ".last_output.json"), 'w') as f:
        json.dump(manifest, f, indent=2)
    logger.info(f"Written manifest to {DATA_DIR}/.last_output.json")
    console.print(f"[green]✓ Ingestion complete:[/green] '{book_name}' → {intermediate_dir}")
    return manifest


async def main():
    data_path = Path(DATA_DIR)
    # Discover deal subfolders (non-hidden dirs, excluding 'intermediate')
    deal_dirs = sorted([
        d for d in data_path.iterdir()
        if d.is_dir() and not d.name.startswith('.') and d.name != 'intermediate'
    ])
    if deal_dirs:
        console.print(f"Found {len(deal_dirs)} deal folder(s): {[d.name for d in deal_dirs]}")
        for deal_dir in deal_dirs:
            pdf_files = sorted(deal_dir.glob("*.pdf"))
            if not pdf_files:
                console.print(f"[yellow]No PDFs in '{deal_dir.name}', skipping[/yellow]")
                continue
            console.print(f"  Deal '{deal_dir.name}': {len(pdf_files)} PDF(s) → {[p.name for p in pdf_files]}")
            for pdf_path in pdf_files:
                await ingest_pdf(pdf_path, deal_dir.name)
    else:
        # Fallback: scan DATA_DIR root for PDFs (legacy / backward compat)
        pdf_files = sorted(data_path.glob("*.pdf"))
        if not pdf_files:
            console.print(f"[red]No PDF files or deal folders found in {DATA_DIR}[/red]")
            return
        console.print(f"Found {len(pdf_files)} PDF(s) in root: {[p.name for p in pdf_files]}")
        for pdf_path in pdf_files:
            await ingest_pdf(pdf_path)


if __name__ == "__main__":
    asyncio.run(main())
