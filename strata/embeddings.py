"""Ollama text embeddings and page-aware PDF extraction."""
import json
import math
import os
import re
import subprocess
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, Request, build_opener


def embed(texts, model):
    origin = os.environ.get("STRATA_OLLAMA_ORIGIN", "http://127.0.0.1:11434")
    parsed = urlsplit(origin)
    if parsed.scheme != "http" or parsed.hostname not in ("127.0.0.1", "localhost", "::1") or parsed.username:
        raise ValueError("STRATA_OLLAMA_ORIGIN must be a local HTTP model server.")
    request = Request(origin.rstrip("/") + "/api/embed",
                      json.dumps({"model": model, "input": texts}).encode(),
                      {"Content-Type": "application/json"})
    with build_opener(ProxyHandler({})).open(request, timeout=30) as response:
        vectors = json.load(response)["embeddings"]
    if len(vectors) != len(texts):
        raise ValueError("Unexpected embedding count.")
    return [unit(vector) for vector in vectors]


def unit(vector):
    length = math.sqrt(sum(value * value for value in vector))
    if not length:
        raise ValueError("Embedding model returned a zero vector.")
    return [value / length for value in vector]


def passage_windows(block, max_chars=750):
    sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z])", block)
    window = []
    for sentence in sentences:
        if window and sum(map(len, window)) + len(window) + len(sentence) > max_chars:
            yield " ".join(window)
            window = window[-1:] if len(window[-1]) + len(sentence) + 1 <= max_chars else []
        window.append(sentence)
    if window:
        yield " ".join(window)


def extract(pdf, first, last):
    output = subprocess.check_output([
        "pdftotext", "-enc", "UTF-8", "-f", str(first), "-l", str(last),
        str(pdf), "-",
    ]).decode()
    pages = output.split("\f")
    if len(pages) - 1 != last - first + 1:
        raise ValueError("The requested PDF page range could not be extracted in full.")
    for number, page in enumerate(pages[:-1], first):
        for block in re.split(r"\n\s*\n", page):
            source = block.strip()
            if source:
                is_caption = re.match(r"(?:map|figure|fig\.?|plate)\s+\d", source, re.I)
                if is_caption or source.isupper() and len(source) < 150:
                    yield number, "caption", source, " ".join(source.split())
                else:
                    for passage in passage_windows(source):
                        yield number, "text", passage, " ".join(passage.split())
