from openai import AsyncOpenAI
import asyncio
import os
import json
import regex
import tiktoken
import logging
from typing import List, Any, Optional, Type, Callable
from pydantic import BaseModel
from neo4j import AsyncGraphDatabase
from shared.utils.constants import *
from shared.utils.databases import (
    retrieve_ont_nodes_by_lo,
    retrieve_lo_by_chapter,
    retrieve_all_chapters,
    update_node_summary,
)
from shared.utils.prompts import (
    SYSTEM_PROMPT_TEMPLATE,
    ONT_NODE_SUMMARIZATION_PROMPT_TEMPLATE,
    CH_SUMMARIZATION_PROMPT_TEMPLATE,
)
from shared.utils.entities import KGNode

logger = logging.getLogger(__name__)
logger.setLevel(logging.WARNING)


async def generate_text(prompt: str, sys_prompt: Optional[str], client: AsyncOpenAI, model: str, debug=False) -> str:
    messages = []
    if sys_prompt:
        messages.append({"role": "system", "content": sys_prompt})
    messages.append({"role": "user", "content": prompt})
    response = await client.chat.completions.create(
        model=model,
        messages=messages,
        max_tokens=5000,
        temperature=TEMP_TEXT,
    )
    return response.choices[0].message.content


async def generate_embedding(text: str, embed_client: AsyncOpenAI) -> list:
    """Generate an embedding for the given text using OpenAI."""
    response = await embed_client.embeddings.create(input=text, model=EMBEDDING_MODEL)
    return response.data[0].embedding


async def serialize_pydantic_object(obj: BaseModel) -> str:
    return obj.model_dump_json()


async def extract_first_json(text: str):
    """Scans text for the first valid JSON object or array and returns it parsed, or None."""
    stack = []
    start_index = None

    for i, char in enumerate(text):
        if char in ('{', '['):
            stack.append(char)
            if start_index is None:
                start_index = i
        elif char in ('}', ']'):
            if not stack:
                start_index = None
                continue
            top = stack[-1]
            if (top == '{' and char == '}') or (top == '[' and char == ']'):
                stack.pop()
                if not stack and start_index is not None:
                    possible_json = text[start_index:i+1]
                    try:
                        return json.loads(possible_json)
                    except json.JSONDecodeError:
                        pass
                    start_index = None
            else:
                stack.clear()
                start_index = None

    return None


async def deserialize_pydantic_object(model_cls: Type[BaseModel], json_dict: dict) -> BaseModel:
    return model_cls.model_validate(json_dict)


async def structured_output_at_home(
    prompt: str,
    client: AsyncOpenAI,
    model: str,
    output_type: BaseModel,
    max_retry: int = 3,
    debug: bool = False
) -> BaseModel:
    json_str = await serialize_pydantic_object(output_type)
    sys_prompt = SYSTEM_PROMPT_TEMPLATE.format(json_object_template=json_str)
    response = await generate_text(prompt, sys_prompt, client, model)
    response = await extract_first_json(response)
    try:
        return await deserialize_pydantic_object(type(output_type), response)
    except Exception as e:
        logger.warning(f"Error deserializing: {e}\n Rerunning model generation")
        if max_retry == 0:
            raise Exception(f"Max retry reached! Final output: {response}")
        return await structured_output_at_home(prompt, client, model, output_type, max_retry - 1)


async def wrapper_function_with_limit(
    sema: asyncio.Semaphore,
    func: Callable[..., Any],
    *args,
    **kwargs
) -> Any:
    async with sema:
        return await func(*args, **kwargs)


async def summarize_nodes(
    center_node: KGNode,
    child_nodes: List[KGNode],
    template: str,
    model: str,
    client: AsyncOpenAI = None
) -> str:
    if len(child_nodes) == 0:
        return "No related concepts found."
    elif len(child_nodes) == 1:
        prompt = template.format(
            center_node=str(center_node),
            concept_nodes=str(child_nodes[0]),
        )
    else:
        prompt = template.format(
            center_node=str(center_node),
            concept_nodes="\n".join(str(node) for node in child_nodes),
        )

    if client is None:
        client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    return await generate_text(prompt, "", client, model)


async def query_with_string(uri, username, password, query_str, embed_client: AsyncOpenAI, top_k: int = 20):
    """Vector similarity search: returns top matching ontology nodes from Neo4j."""
    embeddings = await generate_embedding(query_str, embed_client)

    async with AsyncGraphDatabase.driver(uri, auth=(username, password)) as driver:
        async with driver.session() as session:
            result = await session.run(
                """
                CALL db.index.vector.queryNodes('node_embeddings', $top_k, $embeddings)
                YIELD node, score
                RETURN node.name AS name, node.node_id AS id, node.summary AS summary,
                       node.chapter AS chapter, node.documents AS documents, score
                """,
                embeddings=embeddings,
                top_k=top_k
            )
            records = await result.data()

    return records
