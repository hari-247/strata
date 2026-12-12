"""Import verified Mac indexes or build a fresh Postgres index from the PDF."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import sys
from tempfile import TemporaryDirectory

import numpy as np
from psycopg.types.json import Jsonb
import pymupdf

from .embeddings import embed, extract
from .pdf_index import build as build_figures
from .pdf_index import sha
from .store import chapter_for, connection, vector_literal

SCHEMA = Path(__file__).with_name("schema.sql")


def sqlite_reader(path):
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)


def figure_records(db):
    return [(ident, page, caption, label, ocr, json.loads(box),
             vector_literal(np.frombuffer(vector, dtype="<f4"), 384) if vector else None)
            for ident, page, caption, label, ocr, box, vector in db.execute(
                "SELECT id,page,caption,label,ocr,box,vector FROM visual ORDER BY id")]


def import_rows(figures_db, text_db, pdf_digest):
    with closing(sqlite_reader(figures_db)) as figures:
        info = {k: json.loads(v) for k, v in figures.execute("SELECT k,v FROM meta")}
        if info["pdf_sha256"] != pdf_digest or info["pdf_pages"] != 1094:
            raise ValueError("The figure index belongs to a different PDF edition.")
        front = figures.execute(
            "SELECT id,page,body FROM text_search WHERE id IN ('T2-0','T3-0','T38-0') ORDER BY page"
        ).fetchall()
        records = figure_records(figures)
    with closing(sqlite_reader(text_db)) as text:
        if text.execute("SELECT sha256 FROM source_identity").fetchone() != (pdf_digest,):
            raise ValueError("The text index belongs to a different PDF edition.")
        model, = text.execute("SELECT model FROM metadata").fetchone()
        passages = [(f"P{ident}", page, chapter_for(page), kind, source,
                     vector_literal(json.loads(embedding), 1024) if embedding else None)
                    for ident, page, kind, source, embedding in text.execute("""
                        SELECT p.rowid,p.page,p.kind,p.source,v.embedding FROM passages p
                        LEFT JOIN vectors v ON p.rowid=v.id ORDER BY p.rowid
                    """)]
    return info, model, front, records, passages


def fresh_rows(pdf, embedding_dir, keyword_only):
    with pymupdf.open(pdf) as doc:
        if len(doc) != 1094 or "UPINDER SINGH" not in doc[1].get_text().upper():
            raise ValueError("Chapter and front-matter mappings require the 1,094-page Upinder Singh edition.")
    chunks = list(extract(pdf, 1, 1094))
    model = None if keyword_only else "bge-m3"
    vectors = [None] * len(chunks)
    if model:
        for start in range(0, len(chunks), 16):
            batch = chunks[start:start+16]
            vectors[start:start+len(batch)] = [
                vector_literal(row, 1024) for row in embed([item[3] for item in batch], model)
            ]
            if start % 320 == 0:
                print(f"Embedded {start+len(batch)}/{len(chunks)} passages", file=sys.stderr, flush=True)
    passages = [(f"P{i}", page, chapter_for(page), kind, source, vector)
                for i, ((page, kind, source, _), vector) in enumerate(zip(chunks, vectors), 1)]
    with TemporaryDirectory() as directory:
        path = Path(directory)/"figures.sqlite"
        build_figures(pdf, path, embedding_dir)
        with closing(sqlite_reader(path)) as db:
            info = {k: json.loads(v) for k, v in db.execute("SELECT k,v FROM meta")}
            front = db.execute(
                "SELECT id,page,body FROM text_search WHERE id IN ('T2-0','T3-0','T38-0') ORDER BY page"
            ).fetchall()
            records = figure_records(db)
    return info, model, front, records, passages


def install(rows):
    info, text_model, front, figures, passages = rows
    if {row[1] for row in front} != {2, 3, 38} or not passages or not figures:
        raise ValueError("Incomplete index. No data was installed.")
    if text_model and any(row[-1] is None for row in passages):
        raise ValueError("The dense text index is incomplete.")
    if info.get("embedding_digest") and any(row[-1] is None for row in figures):
        raise ValueError("The dense figure index is incomplete.")
    with connection() as db:
        db.execute(SCHEMA.read_text())
        db.execute("SELECT pg_advisory_xact_lock(247014)")
        previous = db.execute("SELECT sha256 FROM strata_edition").fetchone()
        if previous and previous["sha256"] != info["pdf_sha256"]:
            raise ValueError("This database already holds another edition. Use a separate database.")
        db.execute("DELETE FROM strata_passage")
        db.execute("DELETE FROM strata_frontmatter")
        db.execute("DELETE FROM strata_figure")
        with db.cursor() as cursor:
            cursor.executemany("INSERT INTO strata_passage(id,page,chapter,kind,excerpt,embedding) VALUES(%s,%s,%s,%s,%s,%s::vector)", passages)
            cursor.executemany("INSERT INTO strata_frontmatter(id,page,excerpt) VALUES(%s,%s,%s)", front)
            cursor.executemany("INSERT INTO strata_figure(id,page,caption,label,ocr,box,embedding) VALUES(%s,%s,%s,%s,%s,%s,%s::vector)", figures)
        db.execute("DELETE FROM strata_lexical_stats")
        db.execute("INSERT INTO strata_lexical_stats SELECT word, ndoc FROM ts_stat('SELECT search FROM strata_passage')")
        db.execute("""
            INSERT INTO strata_edition(sha256,pages,text_model,figure_embedding_digest,coverage)
            VALUES(%s,%s,%s,%s,%s) ON CONFLICT(singleton) DO UPDATE SET
            sha256=excluded.sha256,pages=excluded.pages,text_model=excluded.text_model,
            figure_embedding_digest=excluded.figure_embedding_digest,coverage=excluded.coverage,indexed_at=now()
            """, (info["pdf_sha256"],info["pdf_pages"],text_model,info["embedding_digest"],Jsonb(info)))
    print(json.dumps({"passages": len(passages), "text_vectors": sum(p[-1] is not None for p in passages),
                      "figures": len(figures), "figure_vectors": sum(f[-1] is not None for f in figures),
                      "unpaired_figures": info["unpaired_eligible_regions"]}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path, required=True)
    parser.add_argument("--text-sqlite", type=Path)
    parser.add_argument("--figure-sqlite", type=Path)
    parser.add_argument("--figure-embeddings", type=Path)
    parser.add_argument("--keyword-only", action="store_true")
    args = parser.parse_args()
    if bool(args.text_sqlite) != bool(args.figure_sqlite):
        parser.error("Provide both SQLite snapshots for an import.")
    if args.text_sqlite and (args.figure_embeddings or args.keyword_only):
        parser.error("Import preserves the stored vectors. Use build options without SQLite snapshots.")
    digest = sha(args.pdf)
    rows = (import_rows(args.figure_sqlite, args.text_sqlite, digest) if args.text_sqlite
            else fresh_rows(args.pdf, args.figure_embeddings, args.keyword_only))
    if rows[0]["pdf_sha256"] != digest or sha(args.pdf) != digest:
        raise ValueError("The source PDF changed during indexing.")
    install(rows)


if __name__ == "__main__":
    main()
