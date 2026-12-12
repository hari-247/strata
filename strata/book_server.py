"""The Strata MCP server. The model can discover these four read-only tools."""
import argparse
import base64
import json
import os
import re
from pathlib import Path
from typing import Literal

from mcp.server.fastmcp import FastMCP
from mcp.types import ImageContent, TextContent
from pydantic import Field
from typing_extensions import Annotated, NotRequired, TypedDict

from .pdf_index import REFERENCE
from .store import PostgresStore

ROOT = Path(__file__).resolve().parents[1]


class Source(TypedDict):
    id: str
    page: int
    excerpt: NotRequired[str | None]
    caption: NotRequired[str | None]
    label: NotRequired[str | None]
    chapter: NotRequired[int | None]
    rank: NotRequired[int | None]


class SearchResult(TypedDict):
    sources: list[Source]
    retrieval: NotRequired[str | None]
    value: NotRequired[str | None]


def make_server(store):
    server = FastMCP("Strata")

    @server.tool(structured_output=True)
    def get_book_info(field: Literal["title", "author", "contents", "scope"]) -> SearchResult:
        """Read title, author, contents or scope from the indexed book's front matter."""
        pages = [2] if field in ("title", "author") else [3] if field == "contents" else [2, 3, 38]
        sources = store.overview(pages)
        result = {"sources": sources}
        if field in ("title", "author") and sources:
            title, delimiter, _ = sources[0]["excerpt"].partition(" Upinder Singh")
            if delimiter:
                result["value"] = title if field == "title" else "Upinder Singh"
        return result

    @server.tool(structured_output=True)
    def search_passages(
        query: Annotated[str, Field(min_length=1, max_length=1000)],
        chapter: Annotated[int | None, Field(ge=1, le=10)] = None,
        limit: Annotated[int, Field(ge=1, le=8)] = 4,
        original_question: Annotated[str | None, Field(max_length=1000)] = None,
    ) -> SearchResult:
        """Find passages for a focused historical question. Supply chapter only if known."""
        mode, sources = store.passages(query, original_question, chapter, limit)
        return {"retrieval": mode, "sources": sources}

    @server.tool(structured_output=True)
    def search_figures(
        query: Annotated[str, Field(min_length=1, max_length=1000)],
        figure_number: Annotated[str | None, Field(min_length=1, max_length=40)] = None,
        limit: Annotated[int, Field(ge=1, le=5)] = 3,
    ) -> SearchResult:
        """Find figures by number or subject. Call get_figure to open the original crop."""
        if figure_number and not REFERENCE.fullmatch(figure_number):
            raise ValueError("Use a numbered reference such as Figure 4.7.")
        return {"sources": store.figures(figure_number or query, limit)}

    @server.tool(structured_output=False)
    def get_figure(figure_id: Annotated[str, Field(min_length=1, max_length=40)]) -> list[TextContent | ImageContent]:
        """Open the original crop by indexed ID such as V273-1 or exact label such as Figure 4.7."""
        if re.fullmatch(r"[0-9]+\.[0-9]+", figure_id):
            figure_id = "Figure " + figure_id
        if REFERENCE.fullmatch(figure_id):
            figures = store.figures(figure_id, 2)
            if len(figures) != 1:
                raise ValueError("This label did not resolve to a unique figure. Use search_figures.")
            figure_id = figures[0]["id"]
        elif not re.fullmatch(r"V[0-9]+-[0-9]+", figure_id):
            raise ValueError("Use an indexed ID or a numbered figure label.")
        row, png = store.figure(figure_id)
        return [
            TextContent(type="text", text=json.dumps({"sources": [{**row, "pixels": True}]})),
            ImageContent(type="image", mimeType="image/png", data=base64.b64encode(png).decode()),
        ]

    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path, default=Path(os.getenv("STRATA_PDF", str(ROOT/"data/book.pdf"))))
    parser.add_argument("--figure-embeddings", type=Path,
                        default=Path(os.getenv("STRATA_FIGURE_EMBEDDINGS", str(ROOT/"models/bge"))))
    args = parser.parse_args()
    make_server(PostgresStore(args.pdf, args.figure_embeddings)).run(transport="stdio")


if __name__ == "__main__":
    main()
