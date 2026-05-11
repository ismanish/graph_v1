import os
import uuid
import asyncio
from tqdm.asyncio import tqdm_asyncio
import json
from typing import List
import logging
from dotenv import load_dotenv
from neo4j import GraphDatabase, AsyncGraphDatabase
import re

from openai import AsyncOpenAI

from shared.utils.databases import (
    clear_db, batch_add_nodes_to_kg,
    retrieve_all_chapters, retrieve_lo_by_chapter, retrieve_ont_nodes_by_lo,
    add_node_type_as_label, create_embeddings_index,
    fetch_all_ontology_nodes, update_node_embeddings, drop_embeddings_index,
)
from shared.utils.constants import (
    GPT4O, GPT4O_MINI, EMBEDDING_DIM,
    TAXONOMY_L0, TAXONOMY_L1, TAXONOMY_L2, TAXONOMY_SKIP_LABELS, COLLECTION_NAME, DEAL_NAME,
)
from shared.utils.entities import (
    Node, Relationship,
    NodesAndRels, KGRelation, KGNode,
    EXAMPLE_NODE, EXAMPLE_REL, EXAMPLE_NODES_AND_RELS
)
from shared.utils.llm import (
    generate_embedding, structured_output_at_home, wrapper_function_with_limit, summarize_nodes
)
from shared.utils.prompts import (
    SYSTEM_PROMPT_TEMPLATE, NODE_GENERATION_TEMPLATE,
    ONT_NODE_SUMMARIZATION_PROMPT_TEMPLATE, CH_SUMMARIZATION_PROMPT_TEMPLATE
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

load_dotenv()

# Neo4j configuration
NEO4J_URI = os.getenv("NEO4J_URI")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")
NEO4J_DBNAME = os.getenv("NEO4J_DBNAME")

# Read intermediate dir and book name from ingestion manifest
DATA_DIR = os.getenv("DATA_DIR", "./data")
_manifest_path = os.path.join(DATA_DIR, ".last_output.json")
try:
    with open(_manifest_path) as _f:
        _manifest = json.load(_f)
    logger.info(f"Loaded manifest: {_manifest.get('book_name', '?')}")
except FileNotFoundError:
    _manifest = None
    logger.info("No .last_output.json manifest found — will scan intermediate dirs directly.")


def create_taxonomy_graph(library_dict, uri, username, password):
    """
    Given a dictionary of the form:
    
        {
          "Book Title": {
              "Chapter Title": {
                  "LO Name": "LO Description",
                  ...
              },
              ...
          },
          ...
        }

    This function will:
      1. Create a Book -> Chapter -> LearningObjective hierarchy in Neo4j
      2. Use pydantic KGNode and KGRelation classes
      3. Set node_type='taxonomy' on all nodes
    """

    driver = GraphDatabase.driver(uri, auth=(username, password))
    
    with driver.session() as session:
        for book_name, chapters in library_dict.items():
            # Create a KGNode for the Book
            book_node = KGNode(
                node_id=str(uuid.uuid4()),
                node_name=book_name,
                node_type='taxonomy',
                summary="",  # or add any summary if you have it
                chapter="",
                label=TAXONOMY_L0
            )

            # Merge the Book node with the extra properties
            session.run(
                f"""
                MERGE (b:{TAXONOMY_L0} {{name: $book_name}})
                SET b.node_id    = $node_id,
                              b.node_type  = $node_type,
                              b.summary    = $summary
                """,
                book_name=book_node.node_name,
                node_id=book_node.node_id,
                node_type=book_node.node_type,
                summary=book_node.summary
            )

            # For each Chapter in the Book
            for i, chapter_data in enumerate(chapters):
                # Handle both dictionary and string cases
                if isinstance(chapter_data, dict):
                    chapter_name = list(chapter_data.keys())[0]
                    lo_lst = list(chapter_data.values())[0]
                elif isinstance(chapter_data, list):
                    # If it's a list of items, treat the first item as chapter name
                    chapter_name = chapter_data[0] if chapter_data else f"Chapter {i}"
                    lo_lst = chapter_data[1:] if len(chapter_data) > 1 else []
                else:
                    # If chapter_data is a string, use it directly as the chapter name
                    chapter_name = chapter_data
                    # Get LO list from a different source if needed
                    lo_lst = chapters.get(chapter_name, []) if isinstance(chapters, dict) else []
                
                # Create a KGNode for the Chapter
                chapter_node = KGNode(
                    node_id=str(uuid.uuid4()),
                    node_name=chapter_name,
                    node_type='taxonomy',
                    summary="",  # or fill in summary if available
                    chapter="",
                    label=TAXONOMY_L1,
                    taxonomy_order=i,
                )

                # Merge the Chapter node
                session.run(
                    f"""
                    MERGE (c:{TAXONOMY_L1} {{name: $chapter_name}})
                    SET c.node_id    = $node_id,
                                  c.node_type  = $node_type,
                                  c.summary    = $summary,
                                  c.taxonomy_order = $taxonomy_order
                    """,
                    chapter_name=chapter_node.node_name,
                    node_id=chapter_node.node_id,
                    node_type=chapter_node.node_type,
                    summary=chapter_node.summary,
                    taxonomy_order=chapter_node.taxonomy_order
                )
                
                # Create a KGRelation for the Book -> Chapter relationship
                book_chapter_rel = KGRelation(
                    relation_id=str(uuid.uuid4()),
                    source_node_name=book_node.node_name,
                    source_node_id=book_node.node_id,
                    target_node_name=chapter_node.node_name,
                    target_node_id=chapter_node.node_id,
                    name="IS_PART_OF",
                    summary="",
                    metadata={}
                )
                
                # Merge the L0 -> L1 relationship
                session.run(
                    f"""
                    MATCH (b:{TAXONOMY_L0} {{name: $source_node_name}})
                    MATCH (c:{TAXONOMY_L1} {{name: $target_node_name}})
                    MERGE (b)-[r:IS_PART_OF]->(c)
                    SET r.relation_id     = $relation_id,
                                  r.source_node_id  = $source_node_id,
                                  r.target_node_id  = $target_node_id,
                                  r.name            = $name,
                                  r.summary         = $summary
                    """,
                    source_node_name=book_chapter_rel.source_node_name,
                    target_node_name=book_chapter_rel.target_node_name,
                    relation_id=book_chapter_rel.relation_id,
                    source_node_id=book_chapter_rel.source_node_id,
                    target_node_id=book_chapter_rel.target_node_id,
                    name=book_chapter_rel.name,
                    summary=book_chapter_rel.summary
                )
                
                # For each Learning Objective in the Chapter
                # lo_lst is now defined earlier to handle both dictionary and string cases
                for lo_no, lo_description in enumerate(lo_lst):
                    # Create a KGNode for the Learning Objective
                    lo_node = KGNode(
                        node_id=str(uuid.uuid4()),
                        node_name=lo_description,
                        node_type='taxonomy',
                        summary=lo_description,
                        chapter=chapter_name,
                        label=TAXONOMY_L2,
                        taxonomy_order=lo_no,
                    )

                    # Merge the L2 node
                    session.run(
                        f"""
                        MERGE (lo:{TAXONOMY_L2} {{name: $lo_name}})
                        SET lo.node_id   = $node_id,
                                      lo.node_type = $node_type,
                                      lo.summary   = $summary,
                                      lo.chapter   = $chapter,
                                      lo.taxonomy_order = $taxonomy_order
                        """,
                        lo_name=lo_node.node_name,
                        node_id=lo_node.node_id,
                        node_type=lo_node.node_type,
                        summary=lo_node.summary,
                        chapter=lo_node.chapter,
                        taxonomy_order=lo_node.taxonomy_order,
                    )
                    
                    # Create the Chapter -> LO relationship
                    chapter_lo_rel = KGRelation(
                        relation_id=str(uuid.uuid4()),
                        source_node_name=chapter_node.node_name,
                        source_node_id=chapter_node.node_id,
                        target_node_name=lo_node.node_name,
                        target_node_id=lo_node.node_id,
                        name="IS_PART_OF",
                        summary="",
                        metadata={}
                    )
                    
                    # Merge L1 -> L2 relationship
                    session.run(
                        f"""
                        MATCH (c:{TAXONOMY_L1} {{name: $source_node_name}})
                        MATCH (lo:{TAXONOMY_L2} {{name: $target_node_name}})
                        MERGE (c)-[r:IS_PART_OF]->(lo)
                        SET r.relation_id     = $relation_id,
                                      r.source_node_id  = $source_node_id,
                                      r.target_node_id  = $target_node_id,
                                      r.name            = $name,
                                      r.summary         = $summary
                        """,
                        source_node_name=chapter_lo_rel.source_node_name,
                        target_node_name=chapter_lo_rel.target_node_name,
                        relation_id=chapter_lo_rel.relation_id,
                        source_node_id=chapter_lo_rel.source_node_id,
                        target_node_id=chapter_lo_rel.target_node_id,
                        name=chapter_lo_rel.name,
                        summary=chapter_lo_rel.summary
                    )
    driver.close()


def merge_nodes(nodes):
    """Merge nodes with the same name, accumulating chapters, documents, and relations."""
    merged_nodes = {}
    for node in nodes:
        node_name = node.node_name.lower()
        if node_name not in merged_nodes:
            merged_nodes[node_name] = node
            # Normalise chapter to a list so we can accumulate across PDFs
            if isinstance(node.chapter, str):
                node.chapter = [node.chapter] if node.chapter else []
            elif node.chapter is None:
                node.chapter = []
        else:
            merged = merged_nodes[node_name]
            # Accumulate documents and relations
            if node.documents:
                merged.documents = (merged.documents or []) + node.documents
            if node.relations:
                merged.relations = (merged.relations or []) + node.relations
            # Accumulate unique chapters (a concept can appear in Appraisal AND Lease)
            new_chapters = node.chapter if isinstance(node.chapter, list) else (
                [node.chapter] if isinstance(node.chapter, str) and node.chapter else []
            )
            existing = merged.chapter or []
            for ch in new_chapters:
                if ch not in existing:
                    existing.append(ch)
            merged.chapter = existing
    return list(merged_nodes.values())


async def process_chunk(chunk, llm_client, embedding_model, timeout=150):
    """Processes a single chunk with a timeout.

    Args:
        chunk (dict): The chunk containing text and metadata.
        llm_client: The LLM client or session.
        embedding_model: The embedding model or function.
        timeout (int): Time (in seconds) after which we fail and return.

    Returns:
        tuple: (list_of_output_nodes, list_of_output_relations)
    """
    prompt = NODE_GENERATION_TEMPLATE.format(
        text=chunk['text'], 
        chapter=chunk['metadata']['chapter']
    )
    try:
        # Wrap the call with `asyncio.wait_for` to enforce a timeout.
        nodes_and_rels = await asyncio.wait_for(
            structured_output_at_home(
                prompt=prompt,
                client=llm_client,
                model=GPT4O_MINI,
                output_type=EXAMPLE_NODES_AND_RELS
            ),
            timeout=timeout
        )
    except asyncio.TimeoutError:
        logger.warning("Timeout: failed to generate nodes and relations in time.")
        return [], []
    except Exception as e:
        logger.warning(f"Error generating nodes and relations: {e}")
        return [], []
# This part remains the same - extracting nodes from the LLM output
    output_nodes = []
    metadata = chunk['metadata']

    for node in nodes_and_rels.nodes:
        kg_node = KGNode(
            node_name=node.node_name,
            chapter=chunk['metadata']['chapter'],
            page_num=chunk['metadata']['page_number'],
            chunk_num=chunk['metadata']['chunk_order'],
            node_id=str(uuid.uuid4()),
            summary=node.summary,
            node_type='ontology',
            documents=[chunk['text']],
            metadata=metadata,
            label=node.label
        )
        embed_text = f"{kg_node.node_name}: {kg_node.summary}" if kg_node.summary else kg_node.node_name
        kg_node.embeddings = await generate_embedding(embed_text, embedding_model)
        
        # Initialize the relations attribute
        kg_node.relations = []
        output_nodes.append(kg_node)

    # Now process the relationships with proper error handling
    output_rels = []
    for rel in nodes_and_rels.relations:
        # Find the source and target nodes by name
        left_node = None
        right_node = None
        
        for node in output_nodes:
            if node.node_name == rel.source_node_name:
                left_node = node
            if node.node_name == rel.target_node_name:
                right_node = node
        
        # Skip this relation if either node wasn't found
        if left_node is None or right_node is None:
            continue
        
        # Create the relationship
        kg_rel = KGRelation(
            source_node_id=left_node.node_id,
            target_node_id=right_node.node_id,
            relation_id=str(uuid.uuid4()),
            source_node_name=left_node.node_name,
            target_node_name=right_node.node_name,
            summary=rel.summary,
            name=rel.name,
            metadata={},
        )
        
        # Add to output list
        output_rels.append(kg_rel)
        
        # Now safely append to both nodes' relations lists
        left_node.relations.append(kg_rel)
        right_node.relations.append(kg_rel)
    
    return output_nodes, output_rels


def link_doc_to_ontology_nodes(doc_node: KGNode, ontology_nodes: List[KGNode]) -> List[KGRelation]:
    """Link a Document (L2) node to ALL ontology nodes from that document.

    Matching: any of the node's chapters starts with "<doc_name> |" or equals doc_name.
    Because merge_nodes now accumulates all chapters as a list, a concept that appears
    in both the Lease and the Appraisal will be linked to BOTH Document nodes.
    """
    doc_name = doc_node.node_name  # e.g., "Lease"
    prefix = doc_name + " |"
    relations = []
    for ont_node in ontology_nodes:
        chapters = ont_node.chapter
        if isinstance(chapters, str):
            chapters = [chapters]
        elif not isinstance(chapters, list):
            chapters = []

        matched = any(
            (isinstance(ch, str) and (ch.startswith(prefix) or ch == doc_name))
            for ch in chapters
        )
        if matched:
            rel = KGRelation(
                source_node_id=doc_node.node_id,
                target_node_id=ont_node.node_id,
                relation_id=str(uuid.uuid4()),
                source_node_name=doc_node.node_name,
                target_node_name=ont_node.node_name,
                summary=f"Document {doc_node.node_name} involves concept {ont_node.node_name}",
                name="INVOLVES",
                metadata={},
            )
            relations.append(rel)
    logger.info(f"Document '{doc_name}': linked {len(relations)} ontology nodes")
    return relations


async def batch_add_relations_to_kg(relations, uri, username, password, debug=False):
    """Add relationships to Neo4j, but only between nodes that already exist in the database.
    This avoids cartesian products and doesn't create placeholder nodes."""
    if not relations:
        logger.info("No relations to add")
        return
    
    # First, collect all unique node IDs from the relations
    unique_source_ids = set(rel.source_node_id for rel in relations)
    unique_target_ids = set(rel.target_node_id for rel in relations)
    all_node_ids = list(unique_source_ids.union(unique_target_ids))
    
    # Create driver and session
    driver = AsyncGraphDatabase.driver(uri, auth=(username, password))
    try:
        # First, check which nodes actually exist in the database
        async with driver.session() as session:
            # Check existence of nodes in batches
            node_batch_size = 100
            existing_node_ids = set()
            
            for i in range(0, len(all_node_ids), node_batch_size):
                batch_ids = all_node_ids[i:i+node_batch_size]
                result = await session.run(
                    """MATCH (n) WHERE n.node_id IN $ids RETURN n.node_id AS id""",
                    ids=batch_ids
                )
                data = await result.data()
                existing_node_ids.update([record["id"] for record in data])
            
            logger.info(f"Found {len(existing_node_ids)} existing nodes out of {len(all_node_ids)} unique node IDs")
            
            # Filter to only valid relations (where both source and target nodes exist)
            valid_relations = [rel for rel in relations 
                              if rel.source_node_id in existing_node_ids 
                              and rel.target_node_id in existing_node_ids]
            
            logger.info(f"Processing {len(valid_relations)} valid relations out of {len(relations)} total")
            
            if not valid_relations:
                logger.warning("No valid relations found - all relations reference at least one non-existent node")
                return
                
            # Process valid relations in small batches
            batch_size = 50
            total_created = 0
            
            for i in range(0, len(valid_relations), batch_size):
                batch = valid_relations[i:i+batch_size]
                logger.info(f"Processing batch {i//batch_size + 1} of {(len(valid_relations)-1)//batch_size + 1}")
                
                for rel in batch:
                    # Clean the relationship type for Neo4j compatibility
                    rel_type = re.sub(r'[^a-zA-Z0-9_]', '_', rel.name).upper()
                    try:
                        # Use APOC procedure to dynamically create typed relationships
                        # This avoids issues with string interpolation in Cypher
                        result = await session.run(
                            """
                            MATCH (source) WHERE source.node_id = $source_id
                            WITH source
                            MATCH (target) WHERE target.node_id = $target_id 
                            WITH source, target
                            CALL apoc.create.relationship(source, $rel_type, {
                                source_node_name: $source_name,
                                target_node_name: $target_name,
                                summary: $summary
                            }, target) YIELD rel
                            RETURN count(rel) as count
                            """,
                            source_id=rel.source_node_id,
                            target_id=rel.target_node_id,
                            rel_type=rel_type,
                            source_name=rel.source_node_name,
                            target_name=rel.target_node_name,
                            summary=rel.summary
                        )
                        data = await result.data()
                        if data and data[0]["count"] > 0:
                            total_created += 1
                    except Exception as e:
                        logger.error(f"Error adding relation '{rel_type}' from {rel.source_node_name} to {rel.target_node_name}: {e}")
            
            logger.info(f"Successfully created {total_created} relationships in total")
    except Exception as e:
        logger.error(f"Error in relationship creation: {e}")
    finally:
        await driver.close()


def update_relation_references(relations, original_nodes, merged_nodes):
    """Update relations to point to new node IDs after merging"""
    # Build mapping of original node_id to merged node_id
    node_id_mapping = {}
    
    # Map node names to their IDs before and after merging
    original_name_to_id = {node.node_name.lower(): node.node_id for node in original_nodes}
    merged_name_to_id = {node.node_name.lower(): node.node_id for node in merged_nodes}
    
    # For each original node, find its merged equivalent by name
    for node in original_nodes:
        lower_name = node.node_name.lower()
        if lower_name in merged_name_to_id and node.node_id != merged_name_to_id[lower_name]:
            # Map the original ID to the new merged ID
            node_id_mapping[node.node_id] = merged_name_to_id[lower_name]
    
    # Update relations to use the new IDs
    updated_relations = []
    for rel in relations:
        # Update source node ID if it was merged
        if rel.source_node_id in node_id_mapping:
            rel.source_node_id = node_id_mapping[rel.source_node_id]
            
        # Update target node ID if it was merged
        if rel.target_node_id in node_id_mapping:
            rel.target_node_id = node_id_mapping[rel.target_node_id]
            
        updated_relations.append(rel)
    
    logger.info(f"Updated {len(node_id_mapping)} node ID references in relations")
    return updated_relations


async def create_recursive_summaries_direct(book_name, neo4j_uri, neo4j_username, neo4j_password, anthropic_client):
    """Two-pass summarization: section groups → Document summary → Deal summary."""
    from shared.utils.llm import update_node_summary
    sema = asyncio.Semaphore(10)
    deal_nodes = await retrieve_all_chapters(book_name, neo4j_uri, neo4j_username, neo4j_password)

    for deal_node in deal_nodes:
        doc_nodes = await retrieve_lo_by_chapter(
            book_name, deal_node.node_name, neo4j_uri, neo4j_username, neo4j_password
        )
        doc_summary_inputs = []

        for doc_node in doc_nodes:
            _, ont_nodes = await retrieve_ont_nodes_by_lo(
                book_name, deal_node.node_name, doc_node.node_name,
                neo4j_uri, neo4j_username, neo4j_password
            )
            if not ont_nodes:
                doc_summary_inputs.append(f"{doc_node.node_name}: No concepts extracted.")
                continue

            # Group ontology nodes by their section (chapter attribute)
            section_groups: dict = {}
            for n in ont_nodes:
                sec = n.chapter if isinstance(n.chapter, str) else (n.chapter[0] if n.chapter else "Unknown")
                section_groups.setdefault(sec, []).append(n)

            # Pass 1: summarize each section group (cap at 50 nodes per group)
            section_tasks = []
            section_keys = list(section_groups.keys())
            for sec_name in section_keys:
                sec_nodes = section_groups[sec_name][:50]
                section_center = KGNode(
                    node_id="", node_name=sec_name, node_type="section",
                    label="section", summary="", chapter=sec_name
                )
                section_tasks.append(
                    wrapper_function_with_limit(
                        sema, summarize_nodes, section_center, sec_nodes,
                        ONT_NODE_SUMMARIZATION_PROMPT_TEMPLATE, GPT4O_MINI, anthropic_client
                    )
                )

            section_results = await tqdm_asyncio.gather(*section_tasks)

            # Pass 2: aggregate section summaries → Document summary
            section_summary_nodes = [
                KGNode(node_id="", node_name=k, node_type="section",
                       label="section", summary=v, chapter=k)
                for k, v in zip(section_keys, section_results)
            ]
            doc_summary = await summarize_nodes(
                doc_node, section_summary_nodes,
                CH_SUMMARIZATION_PROMPT_TEMPLATE, GPT4O_MINI, anthropic_client
            )
            await update_node_summary(doc_node.node_id, doc_summary, neo4j_uri, neo4j_username, neo4j_password)
            doc_summary_inputs.append(f"{doc_node.node_name}: {doc_summary}")

        # Aggregate Document summaries → Deal summary
        doc_summary_nodes = [
            KGNode(node_id="", node_name=s.split(":")[0], node_type="document",
                   label="document", summary=s, chapter="")
            for s in doc_summary_inputs
        ]
        deal_summary = await summarize_nodes(
            deal_node, doc_summary_nodes,
            CH_SUMMARIZATION_PROMPT_TEMPLATE, GPT4O, anthropic_client
        )
        await update_node_summary(deal_node.node_id, deal_summary, neo4j_uri, neo4j_username, neo4j_password)

    return {}

# Runner function
async def run_summaries(anthropic_client):
    logger.info(f"Generating recursive summaries for {COLLECTION_NAME}... This may take a while.")
    await create_recursive_summaries_direct(COLLECTION_NAME, NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD, anthropic_client=anthropic_client)
    logger.info("Generated recursive summaries")


def _folder_to_deal_name(folder_name: str) -> str:
    """Convert a folder name like '74_amity_street' to a display name '74 Amity Street'."""
    return folder_name.replace("_", " ").replace("-", " ").title()


def _scan_intermediate_dirs(data_dir: str):
    """Scan the intermediate directory and return a list of (deal_name, [pdf_manifests]).

    Supports two layouts:
    - Deal-nested (new):  intermediate/<deal_folder>/<pdf_stem>/chunks.json
    - Flat / legacy:      intermediate/<pdf_stem>/chunks.json  (treated as one deal)
    """
    intermediate_base = os.path.join(data_dir, "intermediate")
    if not os.path.exists(intermediate_base):
        return []

    top_dirs = sorted([d for d in os.scandir(intermediate_base) if d.is_dir()], key=lambda d: d.name)
    if not top_dirs:
        return []

    # Detect layout: if any top-level dir directly contains chunks.json → flat/legacy
    is_flat = any(os.path.exists(os.path.join(d.path, 'chunks.json')) for d in top_dirs)

    if is_flat:
        # Legacy flat layout: all dirs are PDF dirs belonging to one deal
        deal_name = os.getenv("DEAL_NAME", os.getenv("COLLECTION_NAME", "Knowledge Base"))
        pdf_manifests = [
            {
                "stem": d.name,
                "intermediate_dir": d.path,
                "book_name": d.name.replace("_", " ").replace("-", " ").title(),
            }
            for d in top_dirs
            if os.path.exists(os.path.join(d.path, 'chunks.json'))
        ]
        return [(deal_name, pdf_manifests)] if pdf_manifests else []
    else:
        # Deal-nested layout: each top-level dir is a deal folder
        deals = []
        for deal_dir in top_dirs:
            deal_name = _folder_to_deal_name(deal_dir.name)
            pdf_dirs = sorted(
                [d for d in os.scandir(deal_dir.path) if d.is_dir()], key=lambda d: d.name
            )
            pdf_manifests = [
                {
                    "stem": d.name,
                    "intermediate_dir": d.path,
                    "book_name": d.name.replace("_", " ").replace("-", " ").title(),
                }
                for d in pdf_dirs
                if os.path.exists(os.path.join(d.path, 'chunks.json'))
            ]
            if pdf_manifests:
                deals.append((deal_name, pdf_manifests))
        return deals


def _derive_doc_label(stem: str) -> str:
    """Derive short doc-type label from PDF filename stem for Section prefixing."""
    s = stem.lower()
    if "appraisal" in s:
        return "Appraisal"
    if "offering" in s or " om" in s:
        return "OM"
    if "operating statement" in s or "operating_statement" in s:
        return "Operating Statement"
    if "lease" in s:
        # Distinguish multi-tenant deals: "Lease - Amazon" → "Lease (AMAZON)"
        for tenant in ["amazon", "dhl", "fedex", "ups", "usps"]:
            if tenant in s:
                return f"Lease ({tenant.upper()})"
        return "Lease"
    if "memo" in s:
        return "Memo"
    # Fallback: last non-empty part after splitting on dash/underscore
    parts = [p.strip() for p in re.split(r"[-_]", stem) if p.strip()]
    return parts[-1].title() if parts else stem.title()


async def main():
    """Main function to orchestrate the knowledge graph generation process"""
    # Initialize clients
    anthropic_client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    embed_model = anthropic_client  # same client for embeddings

    # Reset database if needed
    reset_db = True
    if reset_db:
        clear_db(NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD)

    # Discover all deals and their ingested PDF intermediate dirs
    all_deals = _scan_intermediate_dirs(DATA_DIR)
    if not all_deals:
        raise RuntimeError(
            f"No ingested PDFs found under {DATA_DIR}/intermediate/. Run ingestion_v1.py first."
        )
    logger.info(f"Found {len(all_deals)} deal(s): {[d for d, _ in all_deals]}")

    # Load chunks from every deal/PDF, always prefixing chapter with doc label
    all_chunks = []
    for deal_name, pdf_manifests in all_deals:
        for m in pdf_manifests:
            idir = m["intermediate_dir"]
            chunks = json.load(open(os.path.join(idir, 'chunks.json'), 'r'))
            chapter_dict = json.load(open(os.path.join(idir, 'chapter_dict.json'), 'r'))
            doc_label = _derive_doc_label(m["stem"])   # always derive, always prefix
            for chunk in chunks:
                if chunk['metadata'].get('chapter'):
                    raw_chapter = chunk['metadata']['chapter']
                else:
                    raw_chapter = chapter_dict.get(
                        str(chunk['metadata']['page_number'] - 1), m["book_name"]
                    )
                chunk['metadata']['chapter'] = f"{doc_label} | {raw_chapter}" if raw_chapter else doc_label
            all_chunks.extend(chunks)
    for i, chunk in enumerate(all_chunks):
        chunk['metadata']['chunk_order'] = i
    chunks = all_chunks

    # Build library_dict: { Portfolio → { Deal → [doc_labels] } }
    # L2 = Document type (one node per PDF), no sub-sections
    deal_library = {}
    for deal_name, pdf_manifests in all_deals:
        doc_labels = []
        for m in pdf_manifests:
            doc_label = _derive_doc_label(m["stem"])
            if doc_label not in doc_labels:
                doc_labels.append(doc_label)
        deal_library[deal_name] = doc_labels
    library_dict = {COLLECTION_NAME: deal_library}

    # Create taxonomy graph and immediately apply node type labels so LO queries work
    create_taxonomy_graph(library_dict, NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD)
    add_node_type_as_label(NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD)
    logger.info("Created taxonomy graph for books")
    sem = asyncio.Semaphore(50)  # gpt-4.1-mini has much higher TPM (~200K+)
    tasks = [wrapper_function_with_limit(sem, process_chunk, chunk, anthropic_client, embed_model) for chunk in chunks]
    logger.info(f"Created {len(tasks)} tasks for processing chunks")


    # Run summaries
    results = await tqdm_asyncio.gather(*tasks, desc="Processing chunks")

    nodes = []
    relations = []
    for result in results:
        nodes.extend(result[0])
        relations.extend(result[1])
    logger.debug(f"Processed {len(results)} chunks, generated {len(nodes)} nodes, {len(relations)} relations")
    merged_nodes = merge_nodes(nodes)
    logger.debug(f"Merged {len(nodes)} nodes into {len(merged_nodes)} nodes")

    for node in merged_nodes:
        node.label = node.label.replace(" ", "_")
        node.label = node.label.replace("-", "_")
    for rel in relations:
        rel.name = rel.name.replace(" ", "_")
        rel.name = rel.name.replace("-", "_")
    # store nodes and rels (write to first deal's first PDF intermediate dir)
    output_dir = all_deals[0][1][0]["intermediate_dir"]
    logger.info(f"Storing {len(merged_nodes)} nodes and {len(relations)} relations")
    json.dump([node.model_dump() for node in merged_nodes], open(os.path.join(output_dir, 'nodes.json'), 'w'))
    json.dump([rel.model_dump() for rel in relations], open(os.path.join(output_dir, 'relations.json'), 'w'))

    await batch_add_nodes_to_kg(merged_nodes, NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD)
    original_nodes = nodes.copy()

    logger.debug(f"Merged {len(nodes)} nodes into {len(merged_nodes)} nodes")

    # Update relations to point to merged nodes
    relations = update_relation_references(relations, original_nodes, merged_nodes)

    await batch_add_relations_to_kg(relations, NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD)

    # Link Document (L2) nodes to all their ontology nodes (no cap, no LLM)
    chapter_nodes = await retrieve_all_chapters(COLLECTION_NAME, NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD)
    doc_relations = []
    for chapter_node in chapter_nodes:   # chapter_node = Deal node
        doc_nodes = await retrieve_lo_by_chapter(
            COLLECTION_NAME, chapter_node.node_name, NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD
        )
        for doc_node in doc_nodes:       # doc_node = Document node (Appraisal, Lease, OM)
            doc_rels = link_doc_to_ontology_nodes(doc_node, merged_nodes)
            doc_relations.extend(doc_rels)

    logger.info(f"Created {len(doc_relations)} Document→ontology INVOLVES relations")
    json.dump(
        [rel.model_dump() for rel in doc_relations],
        open(os.path.join(output_dir, 'lo_relations.json'), 'w')
    )
    await batch_add_relations_to_kg(doc_relations, NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD)
    add_node_type_as_label(NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD)
    create_embeddings_index(NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD, EMBEDDING_DIM)
    logger.info("Created embeddings index")
    await run_summaries(anthropic_client)

    # Re-embed all ontology nodes using their enriched summaries
    # (initial embeddings were on raw extraction summaries; after run_summaries they are richer)
    logger.info("Re-embedding ontology nodes with enriched summaries...")
    all_ont_nodes = await fetch_all_ontology_nodes(NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD)
    embed_sema = asyncio.Semaphore(20)

    async def _reembed(node: KGNode) -> dict:
        async with embed_sema:
            text = f"{node.node_name}: {node.summary}" if node.summary else node.node_name
            emb = await generate_embedding(text, anthropic_client)
            return {"node_id": node.node_id, "embeddings": emb}

    embed_updates = await tqdm_asyncio.gather(
        *[_reembed(n) for n in all_ont_nodes], desc="Re-embedding nodes"
    )
    drop_embeddings_index(NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD)
    await update_node_embeddings(embed_updates, NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD)
    create_embeddings_index(NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD, EMBEDDING_DIM)
    logger.info(f"Re-embedded {len(embed_updates)} ontology nodes — index rebuilt")

if __name__ == "__main__":
    # Run the main async function
    asyncio.run(main())