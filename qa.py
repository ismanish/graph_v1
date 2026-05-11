"""
Q&A interface for the real estate knowledge graph.
Usage: python qa.py
"""
import asyncio
import os
from collections import defaultdict
from openai import AsyncOpenAI
from dotenv import load_dotenv
from shared.utils.llm import query_with_string
from shared.utils.databases import retrieve_doc_summaries_for_nodes, retrieve_related_nodes
from shared.utils.constants import COLLECTION_NAME, GPT4O, GPT4O_MINI

load_dotenv()

# How many top nodes to retrieve; top PASSAGE_NODES of those also include raw source text
TOP_K = 50
PASSAGE_NODES = 5
EXPAND_NODES = 10    # Only expand the top N vector-search nodes
MAX_RELATED = 30     # Hard cap on total related nodes
DOC_CAP = TOP_K   #7          # Max vector-search nodes per document type


def _doc_type_from_chapter(chapter) -> str:
    """Extract the document type prefix from a chapter attribute (str or list)."""
    if isinstance(chapter, list):
        chapter = chapter[0] if chapter else ""
    if isinstance(chapter, str) and " |" in chapter:
        return chapter.split(" |")[0].strip()
    return "Document"


async def answer_question(
    question: str,
    client: AsyncOpenAI,
    neo4j_uri: str,
    neo4j_username: str,
    neo4j_password: str,
    history: list,
) -> str:
    """Retrieve relevant nodes from the knowledge graph and generate a grounded answer."""
    relevant_nodes = await query_with_string(
        neo4j_uri, neo4j_username, neo4j_password, question, client, top_k=TOP_K
    )

    if not relevant_nodes:
        return "I couldn't find relevant information in the deal documents to answer this question."

    # Cap nodes per document type to prevent one doc from dominating context
    grouped = defaultdict(int)
    balanced = []
    for node in relevant_nodes:
        doc = _doc_type_from_chapter(node.get("chapter", ""))
        if grouped[doc] < DOC_CAP:
            grouped[doc] += 1
            balanced.append(node)
    relevant_nodes = balanced

    # Collect node IDs for document-level context lookup
    node_ids = [n.get("id") for n in relevant_nodes if n.get("id")]

    # Graph expansion: retrieve 1-hop ontology neighbors for top vector-search nodes
    expand_ids = node_ids[:EXPAND_NODES]
    related_records = await retrieve_related_nodes(
        expand_ids, neo4j_uri, neo4j_username, neo4j_password, max_total=MAX_RELATED
    )

    # Deduplicate related nodes (by related_id, skip any already in vector results)
    vector_id_set = set(node_ids)
    seen_related = set()
    deduped_related = []
    for rec in related_records:
        rid = rec.get("related_id")
        if rid and rid not in vector_id_set and rid not in seen_related:
            seen_related.add(rid)
            deduped_related.append(rec)

    # Fetch doc summaries for union of vector-search + related node IDs
    all_node_ids = node_ids + [r["related_id"] for r in deduped_related]
    doc_summaries = await retrieve_doc_summaries_for_nodes(
        all_node_ids, neo4j_uri, neo4j_username, neo4j_password
    )

    context_parts = []

    # Document-level summaries as high-level background (prepended)
    if doc_summaries:
        for ds in doc_summaries:
            if ds.get("doc_summary"):
                context_parts.append(
                    f"=== {ds['doc_name']} Document Overview ===\n{ds['doc_summary']}"
                )

    # Concept-level nodes with source attribution
    context_parts.append("=== Relevant Concepts ===")
    for i, node in enumerate(relevant_nodes):
        name = node.get("name", "")
        summary = node.get("summary", "")
        score = node.get("score", 0)
        doc_type = _doc_type_from_chapter(node.get("chapter", ""))

        if not summary:
            continue

        entry = f"**{name}** [{doc_type}] (relevance: {score:.2f})\n{summary}"

        # For the top PASSAGE_NODES nodes, also include raw source passages
        if i < PASSAGE_NODES:
            raw_docs = node.get("documents") or []
            if raw_docs:
                # Include up to 2 raw passages, truncated to 300 chars each
                passages = [d[:300] for d in raw_docs[:2] if d]
                if passages:
                    entry += "\nSource passages:\n" + "\n---\n".join(passages)

        context_parts.append(entry)

    # Related concepts discovered via graph relations (1-hop expansion)
    if deduped_related:
        context_parts.append("=== Related Concepts (via graph relations) ===")
        for rec in deduped_related:
            related_name = rec.get("related_name", "")
            related_summary = rec.get("related_summary", "")
            source_name = rec.get("source_name", "")
            relation_summary = rec.get("relation_summary", "")
            doc_type = _doc_type_from_chapter(rec.get("related_chapter", ""))

            if not related_summary:
                continue

            relation_type = rec.get("relation_type", "RELATED_TO")
            link_desc = f"linked from **{source_name}** via {relation_type}"
            if relation_summary:
                link_desc += f" ({relation_summary})"

            entry = (
                f"**{related_name}** [{doc_type}] -- {link_desc}\n"
                f"{related_summary}"
            )
            context_parts.append(entry)

    if len(context_parts) <= 1:  # only the header, no actual content
        return "I found matching concepts but they don't have summaries yet. Run the full pipeline first."

    context = "\n\n".join(context_parts)

    prompt = f"""Based on the following information extracted from real estate documents, answer the question clearly and precisely.

{context}

Question: {question}

Instructions:
- Cite which document (Appraisal, Lease, or OM) each fact comes from.
- Be precise with numbers: prices, dates, square footage, rent amounts.
- If documents appear to give conflicting information, note the discrepancy.
- Answer based only on the provided context. If the context is insufficient, say so explicitly."""

    system_prompt = (
        f"You are an expert real estate analyst answering due-diligence questions about {COLLECTION_NAME}. "
        "You have access to extracted facts from Appraisals, Leases, and Offering Memoranda. "
        "Always state which document a fact comes from. "
        "Be precise with financial figures, dates, and legal terms. "
        "If information from multiple documents is relevant, synthesize it coherently."
    )

    messages = [{"role": "system", "content": system_prompt}]
    messages.extend(history)
    messages.append({"role": "user", "content": prompt})

    response = await client.chat.completions.create(
        model=GPT4O_MINI,
        messages=messages,
        max_tokens=1500,
        temperature=0.1,  # low temperature for factual precision
    )
    return response.choices[0].message.content


async def main():
    neo4j_uri = os.getenv("NEO4J_URI")
    neo4j_username = os.getenv("NEO4J_USERNAME")
    neo4j_password = os.getenv("NEO4J_PASSWORD")
    openai_api_key = os.getenv("OPENAI_API_KEY")

    if not all([neo4j_uri, neo4j_username, neo4j_password, openai_api_key]):
        print("Error: Missing required environment variables. Check your .env file.")
        return

    client = AsyncOpenAI(api_key=openai_api_key)

    print(f"Real Estate Q&A — '{COLLECTION_NAME}'")
    print("Type 'quit' to exit.\n")

    history = []

    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if question.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break
        if not question:
            continue

        print("Searching knowledge graph...")
        answer = await answer_question(
            question, client, neo4j_uri, neo4j_username, neo4j_password, history
        )

        history.append({"role": "user", "content": question})
        history.append({"role": "assistant", "content": answer})
        if len(history) > 10:
            history = history[-10:]

        print(f"\nAssistant: {answer}\n")


if __name__ == "__main__":
    asyncio.run(main())
