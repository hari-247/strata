"""Compare exact-source retrieval against labels, with optional SQLite baseline."""
import argparse
from contextlib import closing
import importlib
import json
import math
from pathlib import Path
import sys
from time import perf_counter

from .store import PostgresStore


def rank(rows, predicate):
    return next((i for i, row in enumerate(rows, 1) if predicate(row)), None)


def summary(rows):
    durations = sorted(row["ms"] for row in rows)
    return {"cases": len(rows), "hit_at_1": sum(r["rank"] == 1 for r in rows),
            "hit_at_k": sum(r["rank"] is not None for r in rows),
            "median_ms": durations[len(durations)//2], "p95_ms": durations[math.ceil(len(durations)*.95)-1]}


def measure(edition, cases, search_text, search_figures):
    text, figures = [], []
    for case in cases["text"]:
        t = perf_counter()
        mode, hits = search_text(case["question"])
        expected = lambda row: row["page"] == case["page"] and all(
            phrase in " ".join(row["excerpt"].casefold().split()) for phrase in case["anchors"]
        )
        text.append({"case": case["id"], "mode": mode, "rank": rank(hits, expected),
                     "ms": round((perf_counter()-t)*1000, 2)})
    for ident, question, expected in cases["figures"]:
        t = perf_counter()
        hits = search_figures(question)
        figures.append({"case": ident, "rank": rank(hits, lambda row: row["id"] == expected),
                        "ms": round((perf_counter()-t)*1000, 2)})
    return {"edition": edition, "text_at_4": summary(text), "figure_at_3": summary(figures),
            "text": text, "figures": figures}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pdf", type=Path, required=True)
    p.add_argument("--figure-embeddings", type=Path)
    p.add_argument("--sqlite-pilot", type=Path, help="Optional original pilot directory.")
    p.add_argument("--sqlite-reader", type=Path, help="Optional original visual reader directory.")
    args = p.parse_args()
    if bool(args.sqlite_pilot) != bool(args.sqlite_reader):
        p.error("Supply both SQLite directories to compare the original backend.")
    cases = json.loads((Path(__file__).resolve().parents[1]/"tests/retrieval_cases.json").read_text())
    store = PostgresStore(args.pdf,args.figure_embeddings)
    output = [measure("postgres",cases,lambda q: store.passages(q,None,None,4),lambda q:store.figures(q,3))]
    if args.sqlite_pilot:
        sys.path[:0] = [str(args.sqlite_pilot.resolve()), str(args.sqlite_reader.resolve())]
        legacy = importlib.import_module("reader")
        visual = legacy.Reader(args.sqlite_reader/"book-visual.sqlite",args.pdf,args.figure_embeddings)
        mac = legacy.MacTextSearch(args.sqlite_pilot/"data/book.sqlite",args.pdf)
        with closing(mac.connect()) as db:
            def get_text(q):
                hits = mac.search(db,q,10,focus_subject=True)
                return "hybrid", [dict(page=x["pdf_page"],excerpt=x["source"]) for x in hits if x["kind"]=="text"][:4]
            output.append(measure("sqlite",cases,get_text,lambda q:visual.visual_search(q,3)))
    print(json.dumps(output,indent=2))


if __name__ == "__main__":
    main()
