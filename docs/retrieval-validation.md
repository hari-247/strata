# Retrieval validation

The migration imported the existing edition's 5,861 passage vectors and 436
figure vectors from read-only SQLite snapshots. Both indexes and the original
PDF were checked against the same SHA-256. Eighty-eight eligible figure regions
remain unpaired, and no figure pixel embeddings were imported.

| Backend | Text evidence hit@4 | Text rank 1 | Figure hit@3 | Figure rank 1 |
|---|---:|---:|---:|---:|
| Original SQLite hybrid | 29/30 | 18/30 | 12/12 | 12/12 |
| Initial Postgres full-text plus vector search | 24/30 | 19/30 | 12/12 | 11/12 |
| Postgres after lexical ranking changes | 29/30 | 18/30 | 12/12 | 11/12 |

The tuned query uses the Postgres inverted index to find lexical candidates,
BM25-style term-frequency and document-frequency scoring to rank them, and
reciprocal rank fusion with exact vector candidates. The text miss shared
by both backends is a map caption question. Numbered maps have a separate
figure lookup. In the figure set, the Pallava coin was ranked second on
Postgres and first on SQLite.

The checks used real query embeddings from Ollama, the identical stored
vectors and source IDs, and the same labeled questions. These questions are
development regressions used during tuning. The PostgreSQL-compatible
SQL path was exercised through PGlite with the pgvector extension. Desktop
Docker access and native Postgres shared memory were unavailable in the
testing session. Use the CI job and repeat the benchmarks on the intended
deployment before treating these results as a production qualification.
