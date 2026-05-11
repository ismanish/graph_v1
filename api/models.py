from pydantic import BaseModel
from typing import Optional


class GraphNode(BaseModel):
    id: str
    name: str
    label: str
    node_type: str  # "ontology" or "taxonomy"
    summary: str = ""
    chapter: str = ""


class GraphEdge(BaseModel):
    source: str
    target: str
    relation_type: str
    summary: str = ""


class GraphResponse(BaseModel):
    nodes: list[GraphNode]
    edges: list[GraphEdge]
    total_nodes: int = 0
    total_edges: int = 0


class AskRequest(BaseModel):
    question: str
    session_id: Optional[str] = None


class AskResponse(BaseModel):
    answer: str
    vector_nodes: list[GraphNode]
    expanded_nodes: list[GraphNode]
    edges: list[GraphEdge]
