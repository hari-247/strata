"""Postgres retrieval and edition-bound PDF crops."""
from collections import defaultdict
from pathlib import Path
import os
import re
from urllib.error import URLError

import numpy as np
import psycopg
from psycopg.rows import dict_row
import pymupdf

from .embeddings import embed
from .pdf_index import Embedder, REFERENCE, alias, expand_visual, sha, terms

CHAPTER_STARTS = (60, 128, 183, 236, 319, 430, 519, 592, 759, 875, 1044)
PASSAGE_COLUMNS = "id, page, chapter, excerpt"
FIGURE_COLUMNS = "id, page, caption, label"


def chapter_for(page):
    return next((n for n, (first, end) in enumerate(zip(CHAPTER_STARTS, CHAPTER_STARTS[1:]), 1)
                 if first <= page < end), None)


def vector_literal(values, size):
    array = np.asarray(values, dtype=np.float32)
    if array.shape != (size,) or not np.isfinite(array).all() or not np.any(array):
        raise ValueError(f"Expected a finite, nonzero {size}-dimensional embedding.")
    return "[" + ",".join(map(str, array)) + "]"


def fuse(rankings, limit):
    scores, rows = defaultdict(float), {}
    for weight, candidates in rankings:
        for rank, row in enumerate(candidates, 1):
            ident = row["id"]
            scores[ident] += weight / (60 + rank)
            rows[ident] = row
    return [dict(rows[ident], rank=n) for n, ident in
            enumerate(sorted(scores, key=lambda key: (-scores[key], key))[:limit], 1)]


def connection():
    dsn = os.environ.get("STRATA_DATABASE_URL")
    if not dsn:
        raise ValueError("Set STRATA_DATABASE_URL to your Postgres connection string.")
    return psycopg.connect(dsn, connect_timeout=5, row_factory=dict_row, prepare_threshold=None)


def text_terms(question):
    stop = {"a", "an", "are", "did", "do", "does", "how", "in", "is", "of", "the",
            "was", "were", "what", "when", "where", "which", "who", "why"}
    return list(dict.fromkeys(w for w in re.findall(r"[^\W_]+", question.casefold()) if w not in stop))


def subject_filter(question, words):
    if "divided" in words and len(words) > 1:
        subject = "&".join(word for word in words if word != "divided")
        return subject+"&(divided|consisted|parts)"
    intents = {"dimensions": "measures|depth|width", "birthplace": "born|birthplace",
               "ritual": "ritual|ceremonial"}
    intent = next((intents[word] for word in words if word in intents), None)
    if not intent:
        return None
    names = re.findall(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b", question)
    if not names:
        names = [name for name in re.findall(r"\b[A-Z][a-z]+\b", question) if name.casefold() in words]
    return ("("+"<->".join(names[0].casefold().split())+")&("+intent+")") if names else None


class PostgresStore:
    def __init__(self, pdf, figure_embeddings):
        self.pdf = Path(pdf).resolve()
        with self.connect() as db:
            meta = db.execute("SELECT * FROM strata_edition").fetchone()
            self.counts = db.execute("SELECT count(*) AS n, avg(token_count)::float AS avg_len FROM strata_passage").fetchone()
        if not meta or meta["sha256"] != sha(self.pdf):
            raise ValueError("The PDF does not match the indexed edition. Rebuild or import the matching index.")
        self.meta = meta
        self.figure_embedder = Embedder(figure_embeddings) if meta["figure_embedding_digest"] else None
        if self.figure_embedder and self.figure_embedder.digest != meta["figure_embedding_digest"]:
            raise ValueError("The configured figure model does not match the stored embeddings.")

    @staticmethod
    def connect():
        db = connection()
        db.read_only = True
        try:
            db.execute("SET LOCAL statement_timeout = '8s'")
        except BaseException:
            db.close()
            raise
        return db

    def overview(self, pages):
        with self.connect() as db:
            return db.execute("SELECT id,page,excerpt FROM strata_frontmatter WHERE page = ANY(%s) ORDER BY page",
                              (pages,)).fetchall()

    def passages(self, query, original_question, chapter, limit):
        queries = list(dict.fromkeys(q.strip() for q in (original_question, query) if q and q.strip()))
        if not queries:
            raise ValueError("A search query is required.")
        depth = max(20, limit * 3)
        embeddings = []
        mode = "keyword"
        if self.meta["text_model"]:
            try:
                embeddings = [vector_literal(row, 1024) for row in embed(queries, self.meta["text_model"])]
                mode = "hybrid"
            except (URLError, TimeoutError):
                mode = "keyword_fallback"
        rankings = []
        with self.connect() as db:
            for index, question in enumerate(queries):
                words = text_terms(question)
                lexical = " | ".join(words)
                weight = 2 if index == 0 and len(queries) > 1 else 1
                focus = subject_filter(question, words)
                if focus:
                    lexical = f"({lexical}) | ({focus})"
                candidates = db.execute("""
                    WITH matched AS (
                        SELECT id,page,chapter,excerpt,token_count,search,
                               coalesce(search @@ to_tsquery('simple',nullif(%s,'')),false) AS focused
                        FROM strata_passage
                        WHERE kind = 'text' AND search @@ to_tsquery('simple',%s)
                          AND (%s::int IS NULL OR chapter = %s)
                    )
                    SELECT p.id,p.page,p.chapter,p.excerpt FROM matched AS p
                    LEFT JOIN LATERAL (
                        SELECT sum(greatest(0.000001, ln((%s - d.documents + .5)/(d.documents + .5)))
                               * (2.2 * cardinality(t.positions))
                               / (cardinality(t.positions) + 1.2*(.25 + .75*p.token_count/%s))) AS score
                        FROM unnest(p.search) AS t
                        JOIN strata_lexical_stats AS d ON t.lexeme = d.term
                        WHERE t.lexeme = ANY(%s)
                    ) AS scoring ON true
                    ORDER BY focused DESC, scoring.score DESC NULLS LAST, substring(p.id from 2)::int LIMIT %s
                    """, (focus or "", lexical, chapter, chapter, self.counts["n"],
                          self.counts["avg_len"], words, depth)).fetchall() if lexical else []
                rankings.append((weight, candidates))
                if embeddings:
                    dense = db.execute(f"""
                        SELECT {PASSAGE_COLUMNS} FROM strata_passage
                        WHERE kind = 'text' AND embedding IS NOT NULL AND (%s::int IS NULL OR chapter = %s)
                        ORDER BY embedding <=> %s::vector, id LIMIT %s
                        """, (chapter, chapter, embeddings[index], depth)).fetchall()
                    rankings.append((weight, dense))
        return mode, fuse(rankings, limit)

    def figures(self, query, limit):
        refs = [alias(*m.groups()) for m in REFERENCE.finditer(query)]
        if refs:
            with self.connect() as db:
                rows = db.execute(f"SELECT {FIGURE_COLUMNS} FROM strata_figure WHERE label = ANY(%s) ORDER BY page,id LIMIT %s",
                                  (refs, limit)).fetchall()
            return fuse([(1, rows)], limit)
        parts = re.split(r",\s*not\s+|\brather than\s+", query, maxsplit=1, flags=re.I)
        text = expand_visual(parts[0])
        positive = terms(text)
        excluded = set(terms(parts[1])) - set(positive) if len(parts) > 1 else set()
        lexical = " | ".join(positive)
        if not lexical:
            return []
        vector = vector_literal(self.figure_embedder.encode([text], query=True)[0], 384) if self.figure_embedder else None
        with self.connect() as db:
            words = db.execute(f"""
                SELECT {FIGURE_COLUMNS} FROM strata_figure, to_tsquery('simple',%s) AS q
                WHERE search @@ q ORDER BY ts_rank_cd(search,q) DESC, id LIMIT 32
                """, (lexical,)).fetchall()
            dense = db.execute(f"""
                SELECT {FIGURE_COLUMNS} FROM strata_figure WHERE embedding IS NOT NULL
                ORDER BY embedding <=> %s::vector,id LIMIT 32
                """, (vector,)).fetchall() if vector else []
        fused = fuse([(1.5, words), (1, dense)], 32)
        if excluded:
            fused = [row for row in fused if not (excluded & set(terms(row["caption"])))]
        return [dict(row, rank=rank) for rank, row in enumerate(fused[:limit], 1)]

    def figure(self, ident):
        with self.connect() as db:
            row = db.execute(f"SELECT {FIGURE_COLUMNS},box FROM strata_figure WHERE id = %s", (ident,)).fetchone()
        if row is None:
            raise ValueError("Unknown figure ID for this edition.")
        box = pymupdf.Rect(*row.pop("box"))
        with pymupdf.open(self.pdf) as pdf:
            page = pdf[row["page"] - 1]
            box &= page.rect
            if box.is_empty:
                raise ValueError("Indexed crop does not intersect the source page.")
            scale = min(2, 1750/max(box.width, box.height))
            png = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), clip=box, alpha=False).tobytes("png")
        return row, png
