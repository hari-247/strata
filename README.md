# Strata

A local, multimodal RAG agent for Upinder Singh’s *A History of Ancient and Early Medieval India*. Ask a question in the terminal. The model can look up book metadata, retrieve a passage, find a figure by its caption or number, or open its original PDF crop. Book answers include PDF-page citations.

## Example

**Input**

> What were the three parts of Dholavira? Retrieve the book passage and open the original Figure 4.7 plan to include it alongside the answer. Cite both sources.

The answer names the citadel, middle town, and lower town. The passage is on PDF page 258, and the Dholavira plan is on page 273. The report below is from a live local run with Qwen3.5 2B and Postgres-backed retrieval.

![Strata answer report showing the cited Dholavira passage and the original plan crop](docs/demo.png)

## Quick start

You need Python 3.13, Docker Compose, Poppler (`pdftotext`), Tesseract with English data, and [Ollama](https://ollama.com). Supply your own PDF of the **1,094-page edition** at `data/book.pdf`. The repository contains no book PDF, complete index, or model weights.

```sh
git clone https://github.com/hari-247/strata.git
cd strata

python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

cp .env.example .env
# Replace STRATA_DB_PASSWORD in .env with an alphanumeric or hex password.
set -a
. ./.env
set +a
docker compose up -d --wait
export STRATA_DATABASE_URL="postgresql://strata:${STRATA_DB_PASSWORD}@127.0.0.1:${STRATA_DB_PORT}/strata"
```

Open Ollama or run `ollama serve` in another terminal, then build the index:

```sh
ollama pull qwen3.5:2b
ollama pull bge-m3
python -m strata.stage_models models --bge-only
python -m strata.index --pdf data/book.pdf --figure-embeddings models/bge
```

### Import from the existing Mac reader

If you already have the SQLite text and visual indexes from the Harappan pilot, use this **instead of rebuilding**. It copies the existing vectors and IDs and validates that both indexes match the PDF. Copy or symlink the matching BGE figure embedding directory to `models/bge`, or pass it with `--figure-embeddings` when starting the CLI.

```sh
python -m strata.index \
  --pdf ../harappan-rag-pilot/data/book.pdf \
  --text-sqlite ../harappan-rag-pilot/data/book.sqlite \
  --figure-sqlite ../harappan-rag-companion/reader/book-visual.sqlite

export STRATA_PDF="$(cd ../harappan-rag-pilot/data && pwd)/book.pdf"
export STRATA_FIGURE_EMBEDDINGS="$(cd ../harappan-rag-companion/reader/models/bge && pwd)"
```

### Ask a question

```sh
python -m strata.cli --trace "What is the name of the book?"

python -m strata.cli --trace --image-dir data/cited-crops \
  "What were the three parts of Dholavira? Retrieve the book passage and open the original Figure 4.7 plan to include it alongside the answer. Cite both sources." \
  > data/example.json

python -m strata.report data/example.json \
  --question "What were the three parts of Dholavira? Show Figure 4.7." \
  --output data/example.html
```

Open `data/example.html` for the answer and crop together. The renderer expects a grounded result with cited sources. Omit the positional question to enter the `Ask>` prompt, then use `/quit` to exit. Each question starts a fresh agent turn. If Ollama cannot embed a text query, the tool reports `keyword_fallback` in the trace.

## Architecture

```mermaid
flowchart LR
    U["Terminal"] --> A["LangGraph agent"]
    A <-->|"Native tool calls"| L["Local Ollama"]
    A <-->|"MCP stdio"| M["Book tools"]
    M --> P["Postgres + pgvector"]
    M --> D["Edition-matched PDF"]
```

- **Agent.** LangGraph bounds the number of native tool calls. The model chooses among `get_book_info`, `search_passages`, `search_figures`, and `get_figure`. The server returns stable IDs, page numbers, excerpts, and, when requested, image bytes. The agent checks citation IDs against tool results and uses a second model pass to assess relevance and support. The model check can still miss errors.
- **Search.** PostgreSQL full-text matching with BM25-style lexical ranking and exact pgvector cosine search contribute candidates. Reciprocal rank fusion combines the candidate lists. Text search retains the original question alongside a model rewrite, and chapters are optional query filters. Exact figure numbers use label lookup.
- **Visual evidence.** Figure vectors encode captions and selected OCR text. Geometry points to the PDF crop. `get_figure` renders that crop on demand and supplies the pixels to the model when it opens the figure.
- **Storage and deployment.** Separate 1,024- and 384-dimensional columns keep text and figure vectors in their own spaces. An import runs in one transaction with an advisory lock. The reader opens read-only transactions with a statement timeout and checks the PDF and figure model digests. The schema targets one edition per database. The bundled Compose setup binds Postgres to localhost for development.

## Tests and release checks

```sh
python -m unittest discover -s tests -v
python -m strata.benchmark --pdf data/book.pdf --figure-embeddings models/bge
```

The SQL integration test requires `STRATA_TEST_DATABASE_URL` pointing to a **disposable test database**. It recreates the Strata test tables. CI configures a dedicated pgvector service for it.

To compare Postgres against the original SQLite baseline, supply
`--sqlite-pilot ../harappan-rag-pilot --sqlite-reader ../harappan-rag-companion/reader`
to the benchmark. It reports source hit counts at four for text and at three
for figures, plus retrieval latency. Latency includes query embedding.

The imported edition has 5,861 passage vectors and 436 figure vectors. The figure extractor still leaves 88 eligible image regions unpaired. Before serving shared traffic, provision a separate SELECT-only role for MCP, keep importer credentials separate, and run quality and load tests on the intended deployment. The local development profile uses one database account.

See [retrieval validation](docs/retrieval-validation.md) for the SQLite/Postgres
comparison and the limits of the current test run.

### Optional read-only runtime role

For a shared database, have the database owner run these commands **after** the
initial import. Run `\password strata_reader` in psql to set its password, then
use that role in the MCP server's `STRATA_DATABASE_URL`. Continue indexing with
the owner or importer role.

```sql
CREATE ROLE strata_reader LOGIN;
GRANT CONNECT ON DATABASE strata TO strata_reader;
GRANT USAGE ON SCHEMA public TO strata_reader;
GRANT SELECT ON strata_edition, strata_passage, strata_frontmatter,
  strata_figure, strata_lexical_stats TO strata_reader;
```
