import json
import os
import ast
from neo4j import GraphDatabase, AsyncGraphDatabase
from typing import List, Tuple, Optional
from shared.utils.entities import KGNode, KGRelation
from shared.utils.constants import TAXONOMY_L0, TAXONOMY_L1, TAXONOMY_L2
from dotenv import load_dotenv

load_dotenv()


async def neo4j_node_to_kg_node(node) -> KGNode:
    """Convert a raw Neo4j node to a KGNode."""
    label = None
    if hasattr(node, "labels"):
        labels = list(node.labels) if node.labels else []
        # Prefer taxonomy/ontology-specific labels over generic "taxonomy"/"ontology" labels
        generic_labels = {"taxonomy", "ontology"}
        specific = [l for l in labels if l not in generic_labels]
        label = specific[0] if specific else (labels[0] if labels else None)

    return KGNode(
        node_id=node.get("node_id"),
        label=label if label else node.get("label", "Unknown"),
        node_name=node.get("name"),
        summary=node.get("summary"),
        node_type=node.get("type"),
        chapter=node.get("chapter"),
        chunk_num=node.get("chunk_num"),
        page_num=node.get("page_num"),
        documents=node.get("documents"),
        relations=node.get("relations"),
        metadata=ast.literal_eval(node.get("metadata")) if node.get("metadata") else None,
        embeddings=node.get("embeddings"),
        taxonomy_order=node.get("taxonomy_order"),
    )


def clear_db(uri, username, password):
    with GraphDatabase.driver(uri, auth=(username, password)) as driver:
        with driver.session() as session:
            session.run("MATCH (n) DETACH DELETE n")


async def batch_add_nodes_to_kg(nodes: list[KGNode], uri: str, username: str, password: str, debug=False):
    """Add a list of KGNode objects to Neo4j in a single batch using APOC."""
    driver = AsyncGraphDatabase.driver(uri, auth=(username, password))
    try:
        async with driver.session() as session:
            record = await session.run(
                """
                UNWIND $nodes AS row
                CALL apoc.merge.node(
                    [row.label],
                    {node_id: row.node_id},
                    {
                        name: row.node_name,
                        node_type: row.node_type,
                        summary: row.summary,
                        documents: row.documents,
                        embeddings: row.embeddings,
                        chapter: row.chapter,
                        relations: row.relations,
                        metadata: row.metadata,
                        page_num: row.page_num,
                        chunk_num: row.chunk_num
                    }
                )
                YIELD node
                RETURN COUNT(node);
                """,
                nodes=[
                    {
                        "label": node.label.replace(" ", "_"),
                        "node_id": node.node_id,
                        "node_name": node.node_name,
                        "node_type": node.node_type,
                        "summary": node.summary,
                        "documents": node.documents,
                        "embeddings": node.embeddings,
                        "chapter": node.chapter,
                        "relations": [rel.relation_id for rel in node.relations],
                        "metadata": str(node.metadata),
                        "page_num": node.page_num,
                        "chunk_num": node.chunk_num
                    }
                    for node in nodes
                ]
            )
            if debug:
                async for result in record:
                    print(result)
    except Exception as e:
        print(e)
    finally:
        await driver.close()


async def batch_add_relations_to_kg(relations: list[KGRelation], uri: str, username: str, password: str, debug=False):
    """Add a list of KGRelation objects to Neo4j in a single batch."""
    if not relations:
        return

    import re
    driver = AsyncGraphDatabase.driver(uri, auth=(username, password))
    try:
        async with driver.session() as session:
            record = await session.run(
                """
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
                """,
                relations=[
                    {
                        "type": re.sub(r'[^a-zA-Z0-9_]', '_', rel.name).upper(),
                        "source_node_id": rel.source_node_id,
                        "target_node_id": rel.target_node_id,
                        "source_node_name": rel.source_node_name,
                        "target_node_name": rel.target_node_name,
                        "summary": rel.summary,
                    }
                    for rel in relations
                ]
            )
            if debug:
                async for result in record:
                    print(result)
    except Exception as e:
        print(f"Error in batch_add_relations_to_kg: {e}")
    finally:
        await driver.close()


async def retrieve_all_chapters(book_name: str, uri: str, username: str, password: str,
                               l0: str = None, l1: str = None) -> List[KGNode]:
    if l0 is None:
        l0 = TAXONOMY_L0
    if l1 is None:
        l1 = TAXONOMY_L1
    async with AsyncGraphDatabase.driver(uri, auth=(username, password)) as driver:
        async with driver.session() as session:
            result = await session.run(
                f"""
                MATCH (b:{l0})-[]-(m:{l1})
                WHERE b.name = $book_name
                RETURN m
                ORDER BY m.taxonomy_order ASC
                """,
                book_name=book_name,
            )
            chapter_nodes = []
            async for record in result:
                chapter_nodes.append(await neo4j_node_to_kg_node(record["m"]))
    return chapter_nodes


async def retrieve_lo_by_chapter(
    book_name: str, chapter_name: str, uri: str, username: str, password: str,
    l0: str = None, l1: str = None, l2: str = None,
) -> List[KGNode]:
    if l0 is None:
        l0 = TAXONOMY_L0
    if l1 is None:
        l1 = TAXONOMY_L1
    if l2 is None:
        l2 = TAXONOMY_L2
    async with AsyncGraphDatabase.driver(uri, auth=(username, password)) as driver:
        async with driver.session() as session:
            result = await session.run(
                f"""
                MATCH (b:{l0})-[r_0]-(m:{l1})-[r_1]-(n:{l2})
                WHERE m.name = $chapter_name AND b.name = $book_name
                RETURN n
                ORDER BY n.taxonomy_order ASC
                """,
                chapter_name=chapter_name,
                book_name=book_name,
            )
            lo_nodes = []
            async for record in result:
                lo_nodes.append(await neo4j_node_to_kg_node(record["n"]))
    return lo_nodes


async def retrieve_ont_nodes_by_lo(
    book_name: str, chapter_name: str, lo_name: str, uri: str, username: str, password: str,
    l0: str = None, l1: str = None, l2: str = None,
) -> Tuple[KGNode, List[KGNode]]:
    if l0 is None:
        l0 = TAXONOMY_L0
    if l1 is None:
        l1 = TAXONOMY_L1
    if l2 is None:
        l2 = TAXONOMY_L2
    async with AsyncGraphDatabase.driver(uri, auth=(username, password)) as driver:
        async with driver.session() as session:
            result = await session.run(
                f"""
                MATCH (b:{l0})-[r_0]-(m:{l1})-[r_1]-(l:{l2})-[r_2]-(e:ontology)
                WHERE m.name = $chapter_name AND b.name = $book_name AND l.name = $lo_name
                RETURN l, e
                """,
                chapter_name=chapter_name,
                book_name=book_name,
                lo_name=lo_name,
            )
            lo_node: Optional[KGNode] = None
            ontology_nodes = []
            async for record in result:
                if lo_node is None:
                    lo_node = await neo4j_node_to_kg_node(record["l"])
                ontology_nodes.append(await neo4j_node_to_kg_node(record["e"]))
    return lo_node, ontology_nodes


async def update_node_summary(node_id: str, summary: str, uri: str, username: str, password: str):
    async with AsyncGraphDatabase.driver(uri, auth=(username, password)) as driver:
        async with driver.session() as session:
            await session.run(
                "MATCH (n) WHERE n.node_id = $node_id SET n.summary = $summary",
                node_id=node_id,
                summary=summary,
            )


async def fetch_all_ontology_nodes(uri: str, username: str, password: str) -> List[KGNode]:
    """Fetch all ontology nodes (lightweight) for re-embedding after summarization."""
    async with AsyncGraphDatabase.driver(uri, auth=(username, password)) as driver:
        async with driver.session() as session:
            result = await session.run(
                "MATCH (n:ontology) RETURN n.node_id AS node_id, n.name AS name, n.summary AS summary"
            )
            records = await result.data()
    return [
        KGNode(
            node_id=r["node_id"],
            node_name=r["name"] or "",
            summary=r["summary"] or "",
            node_type="ontology",
            label="ontology",
        )
        for r in records
        if r.get("node_id")
    ]


async def update_node_embeddings(updates: list, uri: str, username: str, password: str):
    """Batch-update node embeddings by node_id.

    updates: list of {"node_id": str, "embeddings": list[float]}
    """
    driver = AsyncGraphDatabase.driver(uri, auth=(username, password))
    try:
        async with driver.session() as session:
            batch_size = 200
            for i in range(0, len(updates), batch_size):
                batch = updates[i:i + batch_size]
                await session.run(
                    """
                    UNWIND $updates AS row
                    MATCH (n) WHERE n.node_id = row.node_id
                    SET n.embeddings = row.embeddings
                    """,
                    updates=batch
                )
    finally:
        await driver.close()


async def retrieve_doc_summaries_for_nodes(node_ids: list, uri: str, username: str, password: str) -> list:
    """Given ontology node_ids, return their parent Document (L2) names and summaries."""
    if not node_ids:
        return []
    async with AsyncGraphDatabase.driver(uri, auth=(username, password)) as driver:
        async with driver.session() as session:
            result = await session.run(
                f"""
                MATCH (doc:{TAXONOMY_L2})-[:INVOLVES]->(n:ontology)
                WHERE n.node_id IN $node_ids
                  AND doc.summary IS NOT NULL AND doc.summary <> ''
                RETURN DISTINCT doc.name AS doc_name, doc.summary AS doc_summary
                ORDER BY doc.name
                """,
                node_ids=node_ids
            )
            records = await result.data()
    return records


async def retrieve_related_nodes(
    node_ids: list,
    uri: str,
    username: str,
    password: str,
    max_total: int = 30,
) -> list:
    """Given ontology node_ids, return 1-hop ontology neighbors via typed edges."""
    if not node_ids:
        return []
    async with AsyncGraphDatabase.driver(uri, auth=(username, password)) as driver:
        async with driver.session() as session:
            result = await session.run(
                """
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
                """,
                node_ids=node_ids,
                max_total=max_total,
            )
            records = await result.data()
    return records


def drop_embeddings_index(uri: str, username: str, password: str):
    """Drop the node_embeddings vector index if it exists (before recreating)."""
    with GraphDatabase.driver(uri, auth=(username, password)) as driver:
        with driver.session() as session:
            session.run("DROP INDEX node_embeddings IF EXISTS")


def add_node_type_as_label(uri, username, password):
    """Add each node's node_type value as a Neo4j label."""
    with GraphDatabase.driver(uri, auth=(username, password)) as driver:
        with driver.session() as session:
            session.run(
                """
                MATCH (n)
                CALL apoc.create.addLabels(n, [n.node_type]) YIELD node
                RETURN node
                """
            )


def create_embeddings_index(uri, username, password, embeddings_dim=1536):
    """Create a cosine-similarity vector index on ontology node embeddings."""
    with GraphDatabase.driver(uri, auth=(username, password)) as driver:
        with driver.session() as session:
            session.run(
                f"""
                CREATE VECTOR INDEX `node_embeddings` IF NOT EXISTS
                FOR (n: ontology) ON (n.embeddings)
                OPTIONS {{indexConfig: {{
                    `vector.dimensions`: {embeddings_dim},
                    `vector.similarity_function`: 'cosine'
                }}}};
                """
            )
