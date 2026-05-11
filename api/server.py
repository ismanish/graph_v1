"""FastAPI server for the KG-RAG visualization UI."""

import os
import uuid
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from openai import AsyncOpenAI

from api.models import AskRequest, AskResponse, GraphResponse
from api.graph_queries import fetch_taxonomy_graph, fetch_sampled_ontology, fetch_involves_edges, fetch_graph_stats
from api.qa_service import answer_with_metadata

load_dotenv()

# Globals initialized at startup
openai_client: AsyncOpenAI = None
NEO4J_URI = os.getenv("NEO4J_URI")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")

# In-memory session store: session_id -> message history
sessions: dict[str, list] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    global openai_client
    openai_client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    yield


app = FastAPI(title="KG-RAG Visualization API", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/graph", response_model=GraphResponse)
async def get_graph():
    """Return taxonomy skeleton + top ontology nodes for initial graph view."""
    tax_nodes, tax_edges = await fetch_taxonomy_graph(NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD)
    ont_nodes, ont_edges = await fetch_sampled_ontology(NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD, limit=500)
    tax_ids = [n.id for n in tax_nodes]
    ont_ids = [n.id for n in ont_nodes]
    inv_edges = await fetch_involves_edges(tax_ids, ont_ids, NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD)
    total_nodes, total_edges = await fetch_graph_stats(NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD)
    return GraphResponse(
        nodes=tax_nodes + ont_nodes,
        edges=tax_edges + ont_edges + inv_edges,
        total_nodes=total_nodes,
        total_edges=total_edges,
    )


@app.post("/api/ask", response_model=AskResponse)
async def ask_question(req: AskRequest):
    """Answer a question and return graph metadata for visualization."""
    sid = req.session_id or str(uuid.uuid4())
    history = sessions.get(sid, [])

    result = await answer_with_metadata(
        question=req.question,
        client=openai_client,
        neo4j_uri=NEO4J_URI,
        neo4j_username=NEO4J_USERNAME,
        neo4j_password=NEO4J_PASSWORD,
        history=history,
    )

    # Update session history
    history.append({"role": "user", "content": req.question})
    history.append({"role": "assistant", "content": result["answer"]})
    if len(history) > 10:
        history = history[-10:]
    sessions[sid] = history

    return AskResponse(
        answer=result["answer"],
        vector_nodes=result["vector_nodes"],
        expanded_nodes=result["expanded_nodes"],
        edges=result["edges"],
    )
