"""Qdrant vector store accessed through its REST API (no SDK required)."""
import uuid
from dataclasses import dataclass

import requests

from .chunking import Chunk
from .config import Settings, get_settings


@dataclass
class Hit:
    score: float
    payload: dict


class QdrantStore:
    def __init__(self, settings: Settings | None = None, session: requests.Session | None = None):
        self.s = settings or get_settings()
        self.http = session or requests.Session()
        self.base = f"{self.s.qdrant_url.rstrip('/')}/collections/{self.s.collection}"

    def _check(self, resp: requests.Response) -> dict:
        if not resp.ok:
            raise RuntimeError(f"Qdrant error {resp.status_code}: {resp.text[:300]}")
        return resp.json()

    def recreate_collection(self) -> None:
        self.http.delete(self.base, timeout=30)
        body = {"vectors": {"size": self.s.embedding_dim, "distance": "Cosine"}}
        self._check(self.http.put(self.base, json=body, timeout=30))

    def upsert(self, chunks: list[Chunk], vectors: list[list[float]], batch: int = 64) -> None:
        for i in range(0, len(chunks), batch):
            points = [
                {
                    # deterministic ID => re-running ingestion updates rather than duplicates
                    "id": str(uuid.uuid5(uuid.NAMESPACE_URL, f"{c.doc_id}#{c.chunk_index}")),
                    "vector": v,
                    "payload": c.to_payload(),
                }
                for c, v in zip(chunks[i : i + batch], vectors[i : i + batch])
            ]
            self._check(self.http.put(f"{self.base}/points?wait=true", json={"points": points}, timeout=60))

    def search(self, vector: list[float], top_k: int | None = None, min_score: float | None = None) -> list[Hit]:
        body = {"vector": vector, "limit": top_k or self.s.top_k, "with_payload": True}
        result = self._check(self.http.post(f"{self.base}/points/search", json=body, timeout=30))["result"]
        threshold = self.s.min_score if min_score is None else min_score
        return [Hit(r["score"], r["payload"]) for r in result if r["score"] >= threshold]

    def count(self) -> int:
        return self._check(self.http.post(f"{self.base}/points/count", json={"exact": True}, timeout=30))["result"]["count"]
