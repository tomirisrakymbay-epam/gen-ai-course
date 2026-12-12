"""Local (offline) models run with onnxruntime: a sentence embedder and a cross-encoder reranker.

* `LocalEmbeddingsClient` - sentence-transformers/all-MiniLM-L6-v2 (384-d, mean pooling, L2 norm).
  Drop-in replacement for `EmbeddingsClient` (same `embed` / `embed_one` signature), used by the
  evaluation harness so measurements need no API key or quota, and usable in the app via
  EMBEDDING_PROVIDER=local.
* `CrossEncoderReranker` - cross-encoder/ms-marco-MiniLM-L-6-v2, scores (query, passage) pairs jointly.
* `HashEmbeddingsClient` - the lexical bag-of-words hashing embedder from the original offline tests.

Download the models with `python scripts/download_models.py` (pinned revisions, sha256-verified).
"""
import re
import zlib
from pathlib import Path

import numpy as np

from .config import ROOT

MODELS_DIR = ROOT / "models"
EMBEDDER_DIR = MODELS_DIR / "all-MiniLM-L6-v2"
RERANKER_DIR = MODELS_DIR / "ms-marco-MiniLM-L-6-v2"


def _require(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - run `python scripts/download_models.py` first")
    return path


class _OnnxModel:
    def __init__(self, model_dir: Path, max_length: int):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        model_dir = Path(model_dir)
        self.tok = Tokenizer.from_file(str(_require(model_dir / "tokenizer.json")))
        self.tok.enable_truncation(max_length)
        self.tok.enable_padding()
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        self.sess = ort.InferenceSession(str(_require(model_dir / "model.onnx")), opts, providers=["CPUExecutionProvider"])
        self.inputs = {i.name for i in self.sess.get_inputs()}

    def _feeds(self, encodings) -> tuple[dict, np.ndarray]:
        ids = np.array([e.ids for e in encodings], dtype=np.int64)
        mask = np.array([e.attention_mask for e in encodings], dtype=np.int64)
        types = np.array([e.type_ids for e in encodings], dtype=np.int64)
        feeds = {"input_ids": ids, "attention_mask": mask, "token_type_ids": types}
        return {k: v for k, v in feeds.items() if k in self.inputs}, mask


class LocalEmbeddingsClient(_OnnxModel):
    """all-MiniLM-L6-v2 sentence embeddings (same interface as rag.llm_client.EmbeddingsClient)."""

    dim = 384

    def __init__(self, model_dir: Path = EMBEDDER_DIR, max_length: int = 256):
        super().__init__(model_dir, max_length)

    def embed(self, texts: list[str], batch_size: int = 32, task: str = "RETRIEVAL_DOCUMENT") -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), batch_size):
            feeds, mask = self._feeds(self.tok.encode_batch(texts[i : i + batch_size]))
            hidden = self.sess.run(None, feeds)[0]
            pooled = (hidden * mask[..., None]).sum(1) / np.maximum(mask.sum(1, keepdims=True), 1)
            pooled /= np.linalg.norm(pooled, axis=1, keepdims=True)
            out.extend(pooled.tolist())
        return out

    def embed_one(self, text: str, task: str = "RETRIEVAL_QUERY") -> list[float]:
        return self.embed([text], task=task)[0]


class CrossEncoderReranker(_OnnxModel):
    """ms-marco-MiniLM-L-6-v2: higher score = passage more relevant to the query (raw logit)."""

    def __init__(self, model_dir: Path = RERANKER_DIR, max_length: int = 512):
        super().__init__(model_dir, max_length)

    def score(self, query: str, passages: list[str], batch_size: int = 32) -> list[float]:
        scores: list[float] = []
        for i in range(0, len(passages), batch_size):
            pairs = [(query, p) for p in passages[i : i + batch_size]]
            feeds, _ = self._feeds(self.tok.encode_batch(pairs))
            scores.extend(self.sess.run(None, feeds)[0].reshape(-1).tolist())
        return scores


class HashEmbeddingsClient:
    """Lexical bag-of-words hashing embedder (as in tests/fakes.py), useful as a second, very different retriever."""

    def __init__(self, dim: int = 256):
        self.dim = dim

    def _vec(self, text: str) -> list[float]:
        v = np.zeros(self.dim)
        for w in re.findall(r"[a-z0-9_]+", text.lower()):
            v[zlib.crc32(w.encode()) % self.dim] += 1
        n = np.linalg.norm(v)
        return (v / n).tolist() if n else v.tolist()

    def embed(self, texts: list[str], batch_size: int = 64, task: str = "RETRIEVAL_DOCUMENT") -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_one(self, text: str, task: str = "RETRIEVAL_QUERY") -> list[float]:
        return self._vec(text)
