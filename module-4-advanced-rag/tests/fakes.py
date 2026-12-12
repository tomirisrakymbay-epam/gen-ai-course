"""Offline fakes: in-memory Qdrant REST server + HTTP session, and a lexical hash embedder."""
import re
import zlib

import numpy as np

DIM = 256


def hash_embed(text: str) -> list[float]:
    v = np.zeros(DIM)
    for w in re.findall(r"[a-z0-9_]+", text.lower()):
        v[zlib.crc32(w.encode()) % DIM] += 1
    n = np.linalg.norm(v)
    return (v / n).tolist() if n else v.tolist()


class FakeResp:
    def __init__(self, data, status=200):
        self._d, self.status_code, self.ok, self.text = data, status, status < 400, str(data)

    def json(self):
        return self._d


class FakeSession:
    """Implements just enough of Qdrant REST + OpenAI/DIAL REST for the pipeline."""

    def __init__(self):
        self.points, self.calls = {}, []

    def _log(self, m, url, **kw):
        self.calls.append((m, url, kw))

    def delete(self, url, **kw):
        self._log("DELETE", url); self.points = {}; return FakeResp({"result": True})

    def put(self, url, json=None, **kw):
        self._log("PUT", url, json=json)
        if "/points" in url:
            for p in json["points"]:
                self.points[p["id"]] = p
        return FakeResp({"result": True})

    def post(self, url, json=None, headers=None, params=None, **kw):
        self._log("POST", url, json=json, headers=headers, params=params)
        if url.endswith("/points/search"):
            q = np.array(json["vector"])
            allowed = None
            if "filter" in json:  # supports {"must": [{"key": "doc_id", "match": {"any": [...]}}]}
                cond = json["filter"]["must"][0]
                allowed = (cond["key"], set(cond["match"]["any"]))
            res = sorted(
                ({"score": float(np.dot(q, p["vector"])), "payload": p["payload"]} for p in self.points.values()
                 if allowed is None or p["payload"][allowed[0]] in allowed[1]),
                key=lambda r: -r["score"],
            )
            return FakeResp({"result": res[: json["limit"]]})
        if url.endswith("/points/count"):
            return FakeResp({"result": {"count": len(self.points)}})
        if url.endswith("/embeddings"):
            data = [{"index": i, "embedding": hash_embed(t)} for i, t in enumerate(json["input"])]
            return FakeResp({"data": data})
        if url.endswith("/chat/completions"):
            ctx = json["messages"][-1]["content"]
            return FakeResp({"choices": [{"message": {"content": "FAKE ANSWER based on: " + ctx[:200]}}]})
        if url.endswith(":batchEmbedContents"):
            embs = [{"values": hash_embed(r["content"]["parts"][0]["text"])} for r in json["requests"]]
            assert all(r["outputDimensionality"] == DIM for r in json["requests"])
            return FakeResp({"embeddings": embs})
        if url.endswith(":generateContent"):
            ctx = json["contents"][-1]["parts"][0]["text"]
            sysi = json.get("systemInstruction", {}).get("parts", [{}])[0].get("text", "")
            return FakeResp({"candidates": [{"content": {"parts": [{"text": f"GEMINI FAKE [{bool(sysi)}]: " + ctx[:150]}]}}]})
        return FakeResp({}, 404)
