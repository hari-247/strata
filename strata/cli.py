"""Terminal interface for the local LangGraph MCP book agent."""
import argparse
import asyncio
import base64
import json
import os
from pathlib import Path
import sys
from urllib.parse import urlsplit

import httpx

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools

from strata.book_server import ROOT
from strata.graph import build_graph, evidence


def build_model(args, http_client, http_async_client):
    if args.provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(model=args.model, base_url=args.endpoint, temperature=0,
                          reasoning=False, num_predict=256, client_kwargs={"timeout": 120.0, "trust_env": False})
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(model=args.model, base_url=args.endpoint, api_key="local",
                      temperature=0, max_tokens=256, timeout=120, max_retries=0,
                      http_client=http_client, http_async_client=http_async_client)


async def ask(graph, question, model_name, trace, image_dir):
    state = await graph.ainvoke({"messages": [HumanMessage(content=question)]})
    sources, images = evidence(state["messages"])
    result = state["result"] | {"model": model_name}
    if trace:
        result["trace"] = [
            {"tool": call["name"], "arguments": call["args"]}
            for message in state["messages"] for call in getattr(message, "tool_calls", [])
        ]
        result["tool_errors"] = [
            message.name for message in state["messages"]
            if isinstance(message, ToolMessage) and message.status == "error"
        ]
        result["retrieved_ids"] = list(sources)
        result["text_retrieval_modes"] = [
            (message.artifact or {}).get("structured_content", {}).get("retrieval")
            for message in state["messages"]
            if isinstance(message, ToolMessage) and message.name == "search_passages" and message.status != "error"
        ]
        if result["answer"] is None and isinstance(state["messages"][-1], AIMessage):
            result["withheld_draft"] = state["messages"][-1].text or None
    if image_dir and result["status"] == "grounded":
        for source in result["citations"]:
            ident = source["id"]
            if ident in images:
                image_dir.mkdir(parents=True, exist_ok=True)
                path = image_dir / f"{ident}.png"
                path.write_bytes(base64.b64decode(images[ident]["base64"], validate=True))
                source["image_file"] = str(path)
    print(json.dumps(result, ensure_ascii=False, indent=2))


async def run(args):
    client = MultiServerMCPClient({"book": {
        "transport": "stdio", "command": sys.executable,
        "args": ["-m", "strata.book_server"], "cwd": str(ROOT),
        "env": {key: os.environ[key] for key in (
            "STRATA_DATABASE_URL", "STRATA_PDF", "STRATA_FIGURE_EMBEDDINGS", "STRATA_OLLAMA_ORIGIN"
        ) if key in os.environ},
    }})
    with httpx.Client(trust_env=False) as http:
        async with httpx.AsyncClient(trust_env=False) as async_http, client.session("book") as session:
            tools = await load_mcp_tools(session)
            graph = build_graph(build_model(args, http, async_http), tools, args.model)
            if args.question:
                await ask(graph, args.question, args.model, args.trace, args.image_dir)
            else:
                while True:
                    try:
                        question = input("Ask> ").strip()
                    except EOFError:
                        break
                    if question in ("/quit", "/exit"):
                        break
                    if question:
                        await ask(graph, question, args.model, args.trace, args.image_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question", nargs="?")
    parser.add_argument("--pdf", type=Path)
    parser.add_argument("--figure-embeddings", type=Path)
    parser.add_argument("--provider", choices=("ollama", "openai-compatible"), default="ollama")
    parser.add_argument("--model")
    parser.add_argument("--endpoint")
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--image-dir", type=Path, help="Save cited source crops to this directory.")
    args = parser.parse_args()
    args.model = args.model or ("qwen3.5:2b" if args.provider == "ollama" else "book-vision")
    args.endpoint = args.endpoint or ("http://127.0.0.1:11434" if args.provider == "ollama" else "http://127.0.0.1:37931/v1")
    endpoint = urlsplit(args.endpoint)
    if endpoint.scheme != "http" or endpoint.hostname not in ("127.0.0.1", "localhost", "::1") or endpoint.username:
        parser.error("--endpoint must point to a local HTTP model server")
    if args.pdf:
        os.environ["STRATA_PDF"] = str(args.pdf.resolve())
    if args.figure_embeddings:
        os.environ["STRATA_FIGURE_EMBEDDINGS"] = str(args.figure_embeddings.resolve())
    try:
        asyncio.run(run(args))
    except KeyboardInterrupt:
        sys.exit(130)
    except Exception as error:
        sys.exit(f"Agent could not complete the request: {error!r}")


if __name__ == "__main__":
    main()
