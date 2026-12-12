"""Load annotated markdown guides and split them into section-based chunks."""
import re
from dataclasses import dataclass, field
from pathlib import Path

LIST_FIELDS = ("tags", "aliases")


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


@dataclass
class Chunk:
    doc_id: str
    chunk_index: int
    section: str
    text: str
    metadata: dict = field(default_factory=dict)
    piece: int = 0  # >0 when an oversized section was split into several chunks

    @property
    def chunk_id(self) -> str:
        """Stable, human-readable id used by the evaluation gold labels: `<doc>#<section-slug>`."""
        base = f"{self.doc_id}#{slugify(self.section)}"
        return f"{base}-{self.piece}" if self.piece else base

    @property
    def title(self) -> str:
        return self.metadata.get("title", self.doc_id)

    @property
    def embed_text(self) -> str:
        """Text sent to the embedding model (baseline): title + section give each chunk its context."""
        return f"{self.title} - {self.section}\n{self.text}"

    @property
    def enriched_text(self) -> str:
        """Embedding/BM25 text with the guide's annotations (region, type, season, tags) made searchable.

        In the baseline these annotations live only in the payload, so questions such as
        "winter activity" or "desert" cannot match them.
        """
        m = self.metadata
        tags = ", ".join(m.get("tags", []))
        return (
            f"{self.title} - {self.section}\n"
            f"Region: {m.get('region', '')}. Type: {m.get('type', '')}. "
            f"Best season: {m.get('best_season', '')}. Tags: {tags}.\n{self.text}"
        )

    def to_payload(self) -> dict:
        return {
            "doc_id": self.doc_id,
            "chunk_id": self.chunk_id,
            "chunk_index": self.chunk_index,
            "section": self.section,
            "text": self.text,
            **self.metadata,
        }


def parse_front_matter(raw: str) -> tuple[dict, str]:
    """Parse a simple `key: value` front matter block delimited by '---' lines."""
    m = re.match(r"^---\n(.*?)\n---\n(.*)$", raw, re.S)
    if not m:
        return {}, raw
    meta = {}
    for line in m.group(1).splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            meta[k.strip()] = v.strip()
    for key in LIST_FIELDS:
        if key in meta:
            meta[key] = [t.strip() for t in meta[key].split(",") if t.strip()]
    return meta, m.group(2)


def _split_long(text: str, max_chars: int) -> list[str]:
    """Split an oversized section on paragraph/line boundaries."""
    parts, buf = [], ""
    for line in text.splitlines(keepends=True):
        if buf and len(buf) + len(line) > max_chars:
            parts.append(buf.strip())
            buf = ""
        buf += line
    if buf.strip():
        parts.append(buf.strip())
    return parts


def chunk_document(path: Path, max_chars: int = 900) -> list[Chunk]:
    meta, body = parse_front_matter(path.read_text(encoding="utf-8"))
    doc_id = path.stem
    meta = {**meta, "source": path.name}
    sections = re.split(r"^## ", body, flags=re.M)
    chunks: list[Chunk] = []
    for sec in sections:
        if not sec.strip():
            continue
        heading, _, content = sec.partition("\n")
        pieces = _split_long(content.strip(), max_chars)
        for i, piece in enumerate(pieces):
            chunks.append(Chunk(doc_id, len(chunks), heading.strip(), piece, meta, piece=i if len(pieces) > 1 else 0))
    return chunks


def load_chunks(data_dir: Path, max_chars: int = 900) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(Path(data_dir).glob("*.md")):
        chunks.extend(chunk_document(path, max_chars))
    return chunks
