"""Download the two local ONNX models into ./models and verify their sha256.

  models/all-MiniLM-L6-v2/        sentence embedder  (sentence-transformers/all-MiniLM-L6-v2, ONNX export by Xenova)
  models/ms-marco-MiniLM-L-6-v2/  cross-encoder reranker (cross-encoder/ms-marco-MiniLM-L-6-v2, ONNX export by Xenova)

Each file is fetched from Hugging Face first; if that host is blocked (corporate proxies often block its CDN)
the same files are taken from public npm packages that vendor them. Either way the sha256 must match the pin
below, so the bytes are identical to the Hugging Face originals. Both models are Apache-2.0.

Usage: python scripts/download_models.py
"""
import hashlib
import io
import sys
import tarfile
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"

HF = "https://huggingface.co"
NPM_EMBED = "https://registry.npmjs.org/@maycombhq/embed-model/-/embed-model-2.0.0-beta.1.tgz"
NPM_RERANK = "https://registry.npmjs.org/kontexta-reranker-model/-/kontexta-reranker-model-1.1.0.tgz"

FILES = [
    # (target, sha256, hugging face url, npm tarball, member path inside the tarball)
    ("all-MiniLM-L6-v2/model.onnx", "759c3cd2b7fe7e93933ad23c4c9181b7396442a2ed746ec7c1d46192c469c46e",
     f"{HF}/Xenova/all-MiniLM-L6-v2/resolve/751bff37182d3f1213fa05d7196b954e230abad9/onnx/model.onnx",
     NPM_EMBED, "package/model.onnx"),
    ("all-MiniLM-L6-v2/tokenizer.json", "da0e79933b9ed51798a3ae27893d3c5fa4a201126cef75586296df9b4d2c62a0",
     f"{HF}/Xenova/all-MiniLM-L6-v2/resolve/751bff37182d3f1213fa05d7196b954e230abad9/tokenizer.json",
     NPM_EMBED, "package/tokenizer.json"),
    ("ms-marco-MiniLM-L-6-v2/model.onnx", "c623d0bcb99f4622beb413eaef00cfbe5db20df9f1dd982da4b4f26022881870",
     f"{HF}/Xenova/ms-marco-MiniLM-L-6-v2/resolve/main/onnx/model.onnx",
     NPM_RERANK, "package/models/Xenova/ms-marco-MiniLM-L-6-v2/onnx/model.onnx"),
    ("ms-marco-MiniLM-L-6-v2/tokenizer.json", "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
     f"{HF}/Xenova/ms-marco-MiniLM-L-6-v2/resolve/main/tokenizer.json",
     NPM_RERANK, "package/models/Xenova/ms-marco-MiniLM-L-6-v2/tokenizer.json"),
]

_tarballs: dict[str, bytes] = {}


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def from_hf(url: str) -> bytes | None:
    try:
        r = requests.get(url, timeout=120)
        return r.content if r.ok else None
    except requests.RequestException:
        return None


def from_npm(tarball: str, member: str) -> bytes | None:
    if tarball not in _tarballs:
        print(f"  downloading {tarball.rsplit('/', 1)[-1]} from the npm registry ...")
        r = requests.get(tarball, timeout=600)
        r.raise_for_status()
        _tarballs[tarball] = r.content
    with tarfile.open(fileobj=io.BytesIO(_tarballs[tarball]), mode="r:gz") as tf:
        f = tf.extractfile(member)  # read one named member only; nothing is extracted to disk
        return f.read() if f else None


def main() -> int:
    ok = True
    for target, digest, hf_url, tarball, member in FILES:
        path = MODELS / target
        if path.exists() and sha256(path.read_bytes()) == digest:
            print(f"ok       {target} (already present)")
            continue
        data = from_hf(hf_url)
        source = "huggingface"
        if data is None or sha256(data) != digest:
            data, source = from_npm(tarball, member), "npm"
        if data is None or sha256(data) != digest:
            print(f"FAILED   {target}: could not obtain a file with the pinned sha256")
            ok = False
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        print(f"saved    {target} ({len(data) / 1e6:.1f} MB from {source}, sha256 verified)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
