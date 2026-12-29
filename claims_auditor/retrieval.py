"""BM25 search over evidence documents, one chunk per '## ' section."""
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from .tracing import traceable

STOPWORDS = set("a an and are as at be been by for from has have in is it its of on or our "
                "that the their this to was we were with your".split())


@dataclass
class Chunk:
    id: str
    text: str


def tokenize(text: str) -> list[str]:
    words = re.findall(r"[^\W_]+", text.lower())
    # Crude plural stripping so "incidents" matches "incident".
    return [w[:-1] if len(w) > 3 and w.endswith("s") else w for w in words if w not in STOPWORDS]


class Index:
    def __init__(self, folder: Path):
        self.chunks: list[Chunk] = []
        for path in sorted(folder.glob("*.md")):
            title, *sections = re.split(r"^## ", path.read_text(encoding="utf-8"), flags=re.M)
            for n, section in enumerate(sections or [title], 1):
                self.chunks.append(Chunk(f"{path.stem}#{n}", section.strip()))
        if not self.chunks:
            raise ValueError(f"no .md evidence files in {folder}")
        self.by_id = {c.id: c for c in self.chunks}
        # The file name is indexed too: "incident_log" says what a section is about.
        self._tf = [Counter(tokenize(c.id.split("#")[0] + " " + c.text)) for c in self.chunks]
        self._len = [sum(tf.values()) for tf in self._tf]
        self._df = Counter(term for tf in self._tf for term in tf)

    @traceable(run_type="retriever", name="search_evidence",
               process_inputs=lambda i: {"query": i["query"]},
               process_outputs=lambda o: {"documents": [
                   {"page_content": c.text, "type": "Document", "metadata": {"chunk_id": c.id}}
                   for c in (o["output"] if isinstance(o, dict) else o)]})
    def search(self, query: str, k: int = 4) -> list[Chunk]:
        n, avg = len(self.chunks), sum(self._len) / len(self.chunks)
        scored = []
        for chunk, tf, length in zip(self.chunks, self._tf, self._len):
            score = sum(
                math.log(1 + (n - self._df[t] + 0.5) / (self._df[t] + 0.5))
                * tf[t] * 2.5 / (tf[t] + 1.5 * (0.25 + 0.75 * length / avg))
                for t in set(tokenize(query)) if t in tf
            )
            if score > 0:
                scored.append((score, chunk))
        return [c for _, c in sorted(scored, key=lambda s: -s[0])[:k]]
