from pydantic import BaseModel
from typing import Optional, List


# ---------------------------------------------------------------------------
# Core knowledge-graph entities
# ---------------------------------------------------------------------------

class Node(BaseModel):
    node_name: str
    summary: Optional[str] = None
    label: str


class Relationship(BaseModel):
    source_node_name: str
    target_node_name: str
    summary: str
    name: str


class NodesAndRels(BaseModel):
    nodes: list[Node]
    relations: Optional[list[Relationship]]


class KGRelation(Relationship):
    relation_id: str
    source_node_id: str
    target_node_id: str
    metadata: dict


class KGNode(Node):
    node_id: str
    node_type: Optional[str | list] = None
    chapter: Optional[str | list] = None
    chunk_num: Optional[int | list] = None
    page_num: Optional[int | list] = None
    documents: Optional[list] = None
    relations: Optional[list] = None
    metadata: Optional[dict] = None
    embeddings: Optional[list] = None
    taxonomy_order: Optional[int] = None

    def __repr__(self, full=False):
        return (
            f'-----------\n'
            f' node_name={self.node_name}, node_type={self.node_type})\n'
            f' Summary: {self.summary}\n'
            f'-----------\nText: {self.documents}\n'
            f'Chapter: {self.chapter} Page: {self.page_num}\n'
        )

    def __str__(self, full=False):
        out = (
            f'-----------\n'
            f' node_name={self.node_name}, node_type={self.node_type})\n'
            f' Summary: {self.summary}\n'
        )
        if full:
            out += f'-----------\nText: {self.documents}\n'
        return out


# ---------------------------------------------------------------------------
# Example instances used as structured-output templates in LLM calls
# ---------------------------------------------------------------------------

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
