"""Vector stores: Qdrant through its REST API (production) and an exact in-memory store (offline evaluation).

Both expose the same interface: recreate_collection / upsert / search / count.
"""
import uuid
from dataclasses import dataclass

import numpy as np
import requests

from .chunking import Chunk
from .config import Settings, get_settings


@dataclass
class Hit:
    score: float
    payload: dict


def _point_id(c: Chunk) -> str:
    # deterministic ID => re-running ingestion updates rather than duplicates
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{c.doc_id}#{c.chunk_index}"))


class QdrantStore:
    def __init__(self, settings: Settings | None = None, session: requests.Session | None = None):
        self.s = settings or get_settings()
        self.http = session or requests.Session()
        self.base = f"{self.s.qdrant_url.rstrip('/')}/collections/{self.s.collection}"

    def _check(self, resp: requests.Response) -> dict:
        if not resp.ok:
            raise RuntimeError(f"Qdrant error {resp.status_code}: {resp.text[:300]}")
        return resp.json()

    def recreate_collection(self, dim: int | None = None) -> None:
        self.http.delete(self.base, timeout=30)
        body = {"vectors": {"size": dim or self.s.embedding_dim, "distance": "Cosine"}}
        self._check(self.http.put(self.base, json=body, timeout=30))

    def upsert(self, chunks: list[Chunk], vectors: list[list[float]], batch: int = 64) -> None:
        for i in range(0, len(chunks), batch):
            points = [
                {"id": _point_id(c), "vector": v, "payload": c.to_payload()}
                for c, v in zip(chunks[i : i + batch], vectors[i : i + batch])
            ]
            self._check(self.http.put(f"{self.base}/points?wait=true", json={"points": points}, timeout=60))

    def search(
        self,
        vector: list[float],
        top_k: int | None = None,
        min_score: float | None = None,
        doc_ids: list[str] | None = None,
    ) -> list[Hit]:
        """Cosine top-k. `doc_ids` restricts the search to some guides (Qdrant payload filter)."""
        body = {"vector": vector, "limit": top_k or self.s.top_k, "with_payload": True}
        if doc_ids:
            body["filter"] = {"must": [{"key": "doc_id", "match": {"any": list(doc_ids)}}]}
        result = self._check(self.http.post(f"{self.base}/points/search", json=body, timeout=30))["result"]
        threshold = self.s.min_score if min_score is None else min_score
        return [Hit(r["score"], r["payload"]) for r in result if r["score"] >= threshold]

    def count(self) -> int:
        return self._check(self.http.post(f"{self.base}/points/count", json={"exact": True}, timeout=30))["result"]["count"]


class InMemoryStore:
    """Exact cosine search in numpy with the same semantics as QdrantStore.

    For a few hundred points Qdrant also performs exact (full-scan) search, so rankings are identical;
    it lets the evaluation run without Docker.
    """

    def __init__(self, settings: Settings | None = None):
        self.s = settings or get_settings()
        self.ids: list[str] = []
        self.payloads: list[dict] = []
        self.matrix = np.zeros((0, 0))

    def recreate_collection(self, dim: int | None = None) -> None:
        self.ids, self.payloads, self.matrix = [], [], np.zeros((0, 0))

    def upsert(self, chunks: list[Chunk], vectors: list[list[float]], batch: int = 64) -> None:
        index = {pid: i for i, pid in enumerate(self.ids)}
        rows = [list(r) for r in self.matrix] if len(self.ids) else []
        for c, v in zip(chunks, vectors):
            pid = _point_id(c)
            if pid in index:
                rows[index[pid]], self.payloads[index[pid]] = list(v), c.to_payload()
            else:
                index[pid] = len(self.ids)
                self.ids.append(pid)
                self.payloads.append(c.to_payload())
                rows.append(list(v))
        m = np.array(rows, dtype=np.float64)
        norms = np.linalg.norm(m, axis=1, keepdims=True)
        self.matrix = m / np.where(norms == 0, 1, norms)

    def search(
        self,
        vector: list[float],
        top_k: int | None = None,
        min_score: float | None = None,
        doc_ids: list[str] | None = None,
    ) -> list[Hit]:
        q = np.asarray(vector, dtype=np.float64)
        n = np.linalg.norm(q)
        scores = self.matrix @ (q / n if n else q)
        order = np.argsort(-scores, kind="stable")
        if doc_ids:
            allowed = set(doc_ids)
            order = [i for i in order if self.payloads[i]["doc_id"] in allowed]
        threshold = self.s.min_score if min_score is None else min_score
        k = top_k or self.s.top_k
        return [Hit(float(scores[i]), self.payloads[i]) for i in list(order)[:k] if scores[i] >= threshold]

    def count(self) -> int:
        return len(self.ids)
