"""Thin REST clients for embeddings and chat completions.

Supports Google AI Studio (Gemini API), EPAM AI DIAL (Azure-OpenAI-style routes)
and any OpenAI-compatible API (OpenAI, Ollama, ...). Only `requests` is needed.
"""
import math
import time

import requests

from .config import Settings, get_settings


class LLMError(RuntimeError):
    pass


def _normalize(v: list[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in v))
    return [x / n for x in v] if n else v


class _BaseClient:
    def __init__(self, settings: Settings | None = None, session: requests.Session | None = None):
        self.s = settings or get_settings()
        self.http = session or requests.Session()

    def _endpoint(self, model: str, route: str) -> tuple[str, dict, dict]:
        base = self.s.base_url.rstrip("/")
        if self.s.provider == "gemini":
            # route is e.g. "batchEmbedContents" or "generateContent"
            return f"{base}/v1beta/models/{model}:{route}", {"x-goog-api-key": self.s.api_key}, {}
        if self.s.provider == "dial":
            url = f"{base}/openai/deployments/{model}/{route}"
            return url, {"api-key": self.s.api_key}, {"api-version": self.s.api_version}
        url = f"{base}/v1/{route}" if not base.endswith("/v1") else f"{base}/{route}"
        return url, {"Authorization": f"Bearer {self.s.api_key}"}, {}

    def _post(self, model: str, route: str, body: dict, retries: int = 3) -> dict:
        url, headers, params = self._endpoint(model, route)
        for attempt in range(retries):
            resp = self.http.post(url, json=body, headers=headers, params=params, timeout=60)
            if resp.status_code in (429, 500, 502, 503) and attempt < retries - 1:
                time.sleep(2**attempt)
                continue
            if not resp.ok:
                raise LLMError(f"{resp.status_code} from {route}: {resp.text[:300]}")
            return resp.json()
        raise LLMError("unreachable")


class EmbeddingsClient(_BaseClient):
    """Turns text into embedding vectors (batched)."""

    def embed(self, texts: list[str], batch_size: int = 64, task: str = "RETRIEVAL_DOCUMENT") -> list[list[float]]:
        """`task` only matters for Gemini: RETRIEVAL_DOCUMENT for stored chunks, RETRIEVAL_QUERY for questions."""
        if self.s.provider == "gemini":
            return self._embed_gemini(texts, task, min(batch_size, 100))
        vectors: list[list[float]] = []
        for i in range(0, len(texts), batch_size):
            body = {"input": texts[i : i + batch_size], "model": self.s.embedding_model}
            if self.s.provider == "openai" and "text-embedding-3" in self.s.embedding_model:
                body["dimensions"] = self.s.embedding_dim
            data = self._post(self.s.embedding_model, "embeddings", body)["data"]
            vectors.extend(d["embedding"] for d in sorted(data, key=lambda d: d["index"]))
        return vectors

    def _embed_gemini(self, texts: list[str], task: str, batch_size: int) -> list[list[float]]:
        model = self.s.embedding_model
        vectors: list[list[float]] = []
        for i in range(0, len(texts), batch_size):
            reqs = [
                {
                    "model": f"models/{model}",
                    "content": {"parts": [{"text": t}]},
                    "taskType": task,
                    "outputDimensionality": self.s.embedding_dim,
                }
                for t in texts[i : i + batch_size]
            ]
            data = self._post(model, "batchEmbedContents", {"requests": reqs})["embeddings"]
            # truncated (non-3072) Gemini vectors are not unit length, so normalise them
            vectors.extend(_normalize(d["values"]) for d in data)
        return vectors

    def embed_one(self, text: str, task: str = "RETRIEVAL_QUERY") -> list[float]:
        return self.embed([text], task=task)[0]


class ChatClient(_BaseClient):
    """Simple request-response chat completion."""

    def chat(self, messages: list[dict], temperature: float = 0.1) -> str:
        if self.s.provider == "gemini":
            return self._chat_gemini(messages, temperature)
        body = {"model": self.s.chat_model, "messages": messages, "temperature": temperature}
        data = self._post(self.s.chat_model, "chat/completions", body)
        return data["choices"][0]["message"]["content"]

    def _chat_gemini(self, messages: list[dict], temperature: float) -> str:
        system = "\n".join(m["content"] for m in messages if m["role"] == "system")
        contents = [
            {"role": "model" if m["role"] == "assistant" else "user", "parts": [{"text": m["content"]}]}
            for m in messages
            if m["role"] != "system"
        ]
        body = {"contents": contents, "generationConfig": {"temperature": temperature}}
        if system:
            body["systemInstruction"] = {"parts": [{"text": system}]}
        data = self._post(self.s.chat_model, "generateContent", body)
        try:
            parts = data["candidates"][0]["content"]["parts"]
        except (KeyError, IndexError):
            raise LLMError(f"Gemini returned no answer (blocked or empty): {str(data)[:300]}")
        return "".join(p.get("text", "") for p in parts)

    def ask(self, prompt: str, system: str = "You are a helpful assistant.") -> str:
        return self.chat([{"role": "system", "content": system}, {"role": "user", "content": prompt}])
