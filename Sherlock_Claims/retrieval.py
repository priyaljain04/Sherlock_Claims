"""Keyword retrieval over knowledge/*.txt for the search_knowledge tool.

Simple on purpose (learning app, few small files): split each file into
sections, score sections by how many query terms they contain, return the best.
"""

from __future__ import annotations

import re
from pathlib import Path

import config

_SPLIT = re.compile(r"\n\s*(?:={5,}|-{5,})\s*\n|\n\s*\n")
_WORD = re.compile(r"[a-z0-9]+")
_STOP = {"the", "a", "an", "of", "and", "or", "to", "is", "in", "for", "what", "how",
         "does", "do", "on", "by", "with", "are", "be", "it", "this", "that", "rule"}


def _terms(text: str) -> list[str]:
    return [w for w in _WORD.findall(text.lower()) if w not in _STOP]


def load_chunks(knowledge_dir=None) -> list[dict]:
    d = Path(knowledge_dir) if knowledge_dir else config.knowledge_dir()
    chunks = []
    for f in sorted(d.glob("*.txt")):
        # Keep a rule's header with its body: split on blank lines, then merge
        # short header chunks into the following chunk.
        parts = [p.strip() for p in _SPLIT.split(f.read_text(encoding="utf-8")) if p.strip()]
        merged, buf = [], ""
        for p in parts:
            buf = f"{buf}\n{p}".strip()
            if len(buf) > 120:
                merged.append(buf)
                buf = ""
        if buf:
            merged.append(buf)
        chunks += [{"source": f.name, "text": t} for t in merged]
    return chunks


def search_knowledge(query: str, top_k: int = 3, knowledge_dir=None) -> dict:
    q = set(_terms(query))
    ids = {t.upper() for t in re.findall(r"\b[RP]\d{2}\b", query, flags=re.I)}
    scored = []
    for c in load_chunks(knowledge_dir):
        words = set(_terms(c["text"]))
        score = len(q & words) + sum(3 + 10 * c["text"].startswith(i)
                                      for i in ids if i in c["text"])
        if score:
            scored.append((score, c))
    scored.sort(key=lambda x: -x[0])
    hits = [{"source": c["source"], "score": s, "text": c["text"][:1500]}
            for s, c in scored[: max(1, min(int(top_k), 8))]]
    return {"query": query, "results": hits,
            "note": None if hits else "No matching definition found in knowledge/."}
