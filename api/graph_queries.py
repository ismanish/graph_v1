"""Neo4j queries for the graph visualization API."""

from neo4j import AsyncGraphDatabase
from api.models import GraphNode, GraphEdge


async def fetch_taxonomy_graph(uri: str, username: str, password: str):
    """Return the full taxonomy skeleton: Portfolio -> Deal -> Document nodes + IS_PART_OF edges."""
    nodes, edges = [], []
    seen_ids = set()

    async with AsyncGraphDatabase.driver(uri, auth=(username, password)) as driver:
        async with driver.session() as session:
            result = await session.run(
                """
                MATCH (a)-[r:IS_PART_OF]->(b)
                RETURN a.node_id AS a_id, a.name AS a_name, labels(a) AS a_labels, a.node_type AS a_type,
                       a.summary AS a_summary,
                       b.node_id AS b_id, b.name AS b_name, labels(b) AS b_labels, b.node_type AS b_type,
                       b.summary AS b_summary
                """
            )
            records = await result.data()

    for rec in records:
        for prefix in ("a", "b"):
            nid = rec[f"{prefix}_id"]
            if nid and nid not in seen_ids:
                seen_ids.add(nid)
                labels = rec[f"{prefix}_labels"] or []
                label = next((l for l in labels if l not in ("taxonomy", "ontology")), labels[0] if labels else "Unknown")
                nodes.append(GraphNode(
                    id=nid,
                    name=rec[f"{prefix}_name"] or "",
                    label=label,
                    node_type=rec[f"{prefix}_type"] or "taxonomy",
                    summary=rec[f"{prefix}_summary"] or "",
                ))
        if rec["a_id"] and rec["b_id"]:
            edges.append(GraphEdge(
                source=rec["a_id"], target=rec["b_id"],
                relation_type="IS_PART_OF",
            ))

    return nodes, edges


async def fetch_sampled_ontology(uri: str, username: str, password: str, limit: int = 120):
    """Return the most-connected ontology nodes and their inter-edges."""
    async with AsyncGraphDatabase.driver(uri, auth=(username, password)) as driver:
        async with driver.session() as session:
            # Get top nodes by connectivity
            result = await session.run(
                """
                MATCH (n:ontology)-[r]-(m:ontology)
                WHERE NOT type(r) IN ['IS_PART_OF', 'INVOLVES']
                WITH n, count(r) AS degree ORDER BY degree DESC LIMIT $limit
                RETURN n.node_id AS id, n.name AS name, n.node_type AS node_type,
                       n.summary AS summary, n.chapter AS chapter,
                       labels(n) AS labels
                """,
                limit=limit,
            )
            node_records = await result.data()

            top_ids = [r["id"] for r in node_records if r["id"]]

            # Get edges among those nodes
            result2 = await session.run(
                """
                MATCH (a:ontology)-[r]-(b:ontology)
                WHERE a.node_id IN $ids AND b.node_id IN $ids
                  AND id(a) < id(b)
                  AND NOT type(r) IN ['IS_PART_OF', 'INVOLVES']
                RETURN a.node_id AS source, b.node_id AS target,
                       type(r) AS relation_type, r.summary AS summary
                """,
                ids=top_ids,
            )
            edge_records = await result2.data()

    nodes = []
    for r in node_records:
        if not r["id"]:
            continue
        labels = r.get("labels") or []
        label = next((l for l in labels if l not in ("taxonomy", "ontology")), labels[0] if labels else "Unknown")
        ch = r.get("chapter") or ""
        if isinstance(ch, list):
            ch = ", ".join(ch[:3])
        nodes.append(GraphNode(
            id=r["id"], name=r["name"] or "", label=label,
            node_type="ontology", summary=r["summary"] or "", chapter=ch,
        ))

    edges = [
        GraphEdge(
            source=r["source"], target=r["target"],
            relation_type=r["relation_type"] or "RELATED_TO",
            summary=r["summary"] or "",
        )
        for r in edge_records
        if r["source"] and r["target"]
    ]

    return nodes, edges


async def fetch_involves_edges(tax_ids: list, ont_ids: list, uri: str, username: str, password: str):
    """Return INVOLVES edges connecting taxonomy section nodes to ontology concept nodes."""
    if not tax_ids or not ont_ids:
        return []
    async with AsyncGraphDatabase.driver(uri, auth=(username, password)) as driver:
        async with driver.session() as session:
            result = await session.run(
                """
                MATCH (t:taxonomy)-[r:INVOLVES]->(n:ontology)
                WHERE t.node_id IN $tax_ids AND n.node_id IN $ont_ids
                RETURN t.node_id AS source, n.node_id AS target,
                       type(r) AS relation_type, r.summary AS summary
                """,
                tax_ids=tax_ids,
                ont_ids=ont_ids,
            )
            records = await result.data()
    return [
        GraphEdge(
            source=r["source"], target=r["target"],
            relation_type=r["relation_type"] or "INVOLVES",
            summary=r.get("summary") or "",
        )
        for r in records if r["source"] and r["target"]
    ]


async def fetch_graph_stats(uri: str, username: str, password: str):
    """Return total node and edge counts across the entire graph."""
    async with AsyncGraphDatabase.driver(uri, auth=(username, password)) as driver:
        async with driver.session() as session:
            result = await session.run(
                """
                MATCH (n) WITH count(n) AS total_nodes
                MATCH ()-[r]->() RETURN total_nodes, count(r) AS total_edges
                """
            )
            record = await result.single()
    return record["total_nodes"], record["total_edges"]


async def fetch_edges_between(node_ids: list, uri: str, username: str, password: str):
    """Return edges between a given set of node IDs."""
    if not node_ids:
        return []
    async with AsyncGraphDatabase.driver(uri, auth=(username, password)) as driver:
        async with driver.session() as session:
            result = await session.run(
                """
                MATCH (a:ontology)-[r]-(b:ontology)
                WHERE a.node_id IN $ids AND b.node_id IN $ids
                  AND id(a) < id(b)
                  AND NOT type(r) IN ['IS_PART_OF', 'INVOLVES']
                RETURN a.node_id AS source, b.node_id AS target,
                       type(r) AS relation_type, r.summary AS summary
                """,
                ids=node_ids,
            )
            records = await result.data()
    return [
        GraphEdge(
            source=r["source"], target=r["target"],
            relation_type=r["relation_type"] or "RELATED_TO",
            summary=r["summary"] or "",
        )
        for r in records if r["source"] and r["target"]
    ]
