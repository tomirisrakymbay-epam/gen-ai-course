"""Chunk the dataset, embed every chunk and load it into Qdrant.

Usage: python scripts/ingest.py [--keep]   (--keep = do not recreate the collection)
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag.chunking import load_chunks
from rag.config import get_settings
from rag.llm_client import EmbeddingsClient
from rag.vector_store import QdrantStore


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", action="store_true", help="keep existing collection")
    args = ap.parse_args()

    s = get_settings()
    chunks = load_chunks(s.data_dir, s.chunk_max_chars)
    docs = len({c.doc_id for c in chunks})
    print(f"Loaded {len(chunks)} chunks from {docs} documents in {s.data_dir}")

    vectors = EmbeddingsClient(s).embed([c.embed_text for c in chunks])
    print(f"Created {len(vectors)} embeddings (dim={len(vectors[0])}) with {s.embedding_model}")

    store = QdrantStore(s)
    if not args.keep:
        store.recreate_collection()
    store.upsert(chunks, vectors)
    print(f"Collection '{s.collection}' now holds {store.count()} points")


if __name__ == "__main__":
    main()
