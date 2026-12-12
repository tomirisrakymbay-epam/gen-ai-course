"""Chunk the dataset, embed every chunk and load it into Qdrant.

Usage: python scripts/ingest.py [--mode baseline|advanced|both] [--keep]
  --mode  which pipeline's collection to build (default: RAG_MODE from .env). "both" builds the baseline
          collection (plain chunk text) and the advanced one (metadata-enriched chunk text), handy for demos.
  --keep  do not recreate the collection
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag.chunking import load_chunks  # noqa: E402
from rag.factory import index_field, make_embedder, settings_for  # noqa: E402
from rag.vector_store import QdrantStore  # noqa: E402


def ingest(mode: str | None, keep: bool) -> None:
    s = settings_for(mode)
    chunks = load_chunks(s.data_dir, s.chunk_max_chars)
    field = index_field(s)
    print(f"[{s.rag_mode}] {len(chunks)} chunks from {len({c.doc_id for c in chunks})} guides, indexing `{field}`")
    vectors = make_embedder(s).embed([getattr(c, field) for c in chunks])
    print(f"[{s.rag_mode}] {len(vectors)} embeddings (dim={len(vectors[0])}) via {s.embedding_provider or s.provider}")
    store = QdrantStore(s)
    if not keep:
        store.recreate_collection(dim=len(vectors[0]))
    store.upsert(chunks, vectors)
    print(f"[{s.rag_mode}] collection '{s.collection}' now holds {store.count()} points")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["baseline", "advanced", "both"], default=None)
    ap.add_argument("--keep", action="store_true", help="keep existing collection")
    args = ap.parse_args()
    for mode in (["baseline", "advanced"] if args.mode == "both" else [args.mode]):
        ingest(mode, args.keep)


if __name__ == "__main__":
    main()
