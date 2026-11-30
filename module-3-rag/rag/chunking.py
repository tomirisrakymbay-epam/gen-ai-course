"""Load annotated markdown guides and split them into section-based chunks."""
import re
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Chunk:
    doc_id: str
    chunk_index: int
    section: str
    text: str
    metadata: dict = field(default_factory=dict)

    @property
    def embed_text(self) -> str:
        """Text sent to the embedding model: title + section give each chunk its context."""
        title = self.metadata.get("title", self.doc_id)
        return f"{title} - {self.section}\n{self.text}"

    def to_payload(self) -> dict:
        return {
            "doc_id": self.doc_id,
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
    if "tags" in meta:
        meta["tags"] = [t.strip() for t in meta["tags"].split(",") if t.strip()]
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
        for piece in _split_long(content.strip(), max_chars):
            chunks.append(Chunk(doc_id, len(chunks), heading.strip(), piece, meta))
    return chunks


def load_chunks(data_dir: Path, max_chars: int = 900) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(Path(data_dir).glob("*.md")):
        chunks.extend(chunk_document(path, max_chars))
    return chunks
