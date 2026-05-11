"""Wraps qa.py logic but returns structured metadata for the graph UI."""

from collections import defaultdict
from openai import AsyncOpenAI
from shared.utils.llm import query_with_string
from shared.utils.databases import retrieve_related_nodes, retrieve_doc_summaries_for_nodes
from shared.utils.constants import COLLECTION_NAME, GPT4O_MINI
from api.models import GraphNode, GraphEdge
from api.graph_queries import fetch_edges_between

TOP_K = 50
PASSAGE_NODES = 5
EXPAND_NODES = 10
MAX_RELATED = 30
DOC_CAP = TOP_K  # Match TOP_K to avoid filtering out relevant nodes


def _doc_type(chapter) -> str:
    if isinstance(chapter, list):
        chapter = chapter[0] if chapter else ""
    if isinstance(chapter, str) and " |" in chapter:
        return chapter.split(" |")[0].strip()
    return "Document"


def _chapter_str(chapter) -> str:
    if isinstance(chapter, list):
        return ", ".join(chapter[:3])
    return chapter or ""


async def answer_with_metadata(
    question: str,
    client: AsyncOpenAI,
    neo4j_uri: str,
    neo4j_username: str,
    neo4j_password: str,
    history: list,
):
    """Same as qa.answer_question but also returns vector/expanded node metadata."""

    relevant_nodes = await query_with_string(
        neo4j_uri, neo4j_username, neo4j_password, question, client, top_k=TOP_K
    )

    if not relevant_nodes:
        return {
            "answer": "I couldn't find relevant information to answer this question.",
            "vector_nodes": [],
            "expanded_nodes": [],
            "edges": [],
        }

    # Document balancing
    grouped = defaultdict(int)
    balanced = []
    for node in relevant_nodes:
        doc = _doc_type(node.get("chapter", ""))
        if grouped[doc] < DOC_CAP:
            grouped[doc] += 1
            balanced.append(node)
    relevant_nodes = balanced

    node_ids = [n.get("id") for n in relevant_nodes if n.get("id")]

    # Build vector node models
    vector_graph_nodes = []
    for n in relevant_nodes:
        if not n.get("id"):
            continue
        vector_graph_nodes.append(GraphNode(
            id=n["id"],
            name=n.get("name", ""),
            label="ontology",
            node_type="vector_hit",
            summary=n.get("summary", ""),
            chapter=_chapter_str(n.get("chapter", "")),
        ))

    # Graph expansion
    expand_ids = node_ids[:EXPAND_NODES]
    related_records = await retrieve_related_nodes(
        expand_ids, neo4j_uri, neo4j_username, neo4j_password, max_total=MAX_RELATED
    )

    # Dedup related
    vector_id_set = set(node_ids)
    seen_related = set()
    deduped_related = []
    for rec in related_records:
        rid = rec.get("related_id")
        if rid and rid not in vector_id_set and rid not in seen_related:
            seen_related.add(rid)
            deduped_related.append(rec)

    # Build expanded node models
    expanded_graph_nodes = []
    for rec in deduped_related:
        expanded_graph_nodes.append(GraphNode(
            id=rec["related_id"],
            name=rec.get("related_name", ""),
            label="ontology",
            node_type="expanded",
            summary=rec.get("related_summary", ""),
            chapter=_chapter_str(rec.get("related_chapter", "")),
        ))

    # Build edges: from expansion data + edges between vector nodes
    edges = []
    for rec in deduped_related:
        edges.append(GraphEdge(
            source=rec.get("source_id", ""),
            target=rec["related_id"],
            relation_type=rec.get("relation_type", "RELATED_TO"),
            summary=rec.get("relation_summary", ""),
        ))

    # Edges among vector-search nodes themselves
    vector_edges = await fetch_edges_between(
        node_ids, neo4j_uri, neo4j_username, neo4j_password
    )
    edges.extend(vector_edges)

    # Generate answer (same logic as qa.py)
    all_node_ids = node_ids + [r["related_id"] for r in deduped_related]
    doc_summaries = await retrieve_doc_summaries_for_nodes(
        all_node_ids, neo4j_uri, neo4j_username, neo4j_password
    )

    context_parts = []
    if doc_summaries:
        for ds in doc_summaries:
            if ds.get("doc_summary"):
                context_parts.append(
                    f"=== {ds['doc_name']} Document Overview ===\n{ds['doc_summary']}"
                )

    context_parts.append("=== Relevant Concepts ===")
    for i, node in enumerate(relevant_nodes):
        name = node.get("name", "")
        summary = node.get("summary", "")
        score = node.get("score", 0)
        doc_type = _doc_type(node.get("chapter", ""))
        if not summary:
            continue
        entry = f"**{name}** [{doc_type}] (relevance: {score:.2f})\n{summary}"
        if i < PASSAGE_NODES:
            raw_docs = node.get("documents") or []
            if raw_docs:
                passages = [d[:300] for d in raw_docs[:2] if d]
                if passages:
                    entry += "\nSource passages:\n" + "\n---\n".join(passages)
        context_parts.append(entry)

    if deduped_related:
        context_parts.append("=== Related Concepts (via graph relations) ===")
        for rec in deduped_related:
            rname = rec.get("related_name", "")
            rsummary = rec.get("related_summary", "")
            sname = rec.get("source_name", "")
            rel_summary = rec.get("relation_summary", "")
            doc_type = _doc_type(rec.get("related_chapter", ""))
            if not rsummary:
                continue
            rtype = rec.get("relation_type", "RELATED_TO")
            link = f"linked from **{sname}** via {rtype}"
            if rel_summary:
                link += f" ({rel_summary})"
            context_parts.append(f"**{rname}** [{doc_type}] -- {link}\n{rsummary}")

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
        temperature=0.1,
    )
    answer = response.choices[0].message.content

    return {
        "answer": answer,
        "vector_nodes": vector_graph_nodes,
        "expanded_nodes": expanded_graph_nodes,
        "edges": edges,
    }
