"""Build, persist and search the index for one repository at one commit.

Storage: ``<index_dir>/<owner>__<name>/<sha>/<config fingerprint>/``
  chunks.jsonl   one chunk per line (path, lines, language, text)
  vectors.npy    float32 matrix, row i is chunk i, L2-normalized
  meta.json      file line counts (for citation checks) and build info

Search is exact cosine similarity with NumPy. For a few thousand chunks per repo that takes
milliseconds, and exact search avoids a whole class of "the ANN index missed it" errors.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from codeqa.chunking import Chunk, contextual_header
from codeqa.chunking.ast_chunker import chunk_ast
from codeqa.chunking.lines import chunk_lines
from codeqa.index.embedder import Embedder, Vectors
from codeqa.ingest.files import read_text, scan_repo
from codeqa.pipeline_config import PipelineConfig

log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class Hit:
    chunk: Chunk
    score: float


@dataclass(slots=True)
class RepoIndex:
    chunks: list[Chunk]
    vectors: Vectors
    file_lengths: dict[str, int]
    build_seconds: float = 0.0
    _by_id: dict[str, Chunk] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        if len(self.chunks) != len(self.vectors):
            raise ValueError("chunks and vectors are misaligned")
        self._by_id = {c.id: c for c in self.chunks}

    def get(self, chunk_id: str) -> Chunk | None:
        return self._by_id.get(chunk_id)

    def search(self, query_vector: Vectors, k: int) -> list[Hit]:
        if not self.chunks:
            return []
        scores = self.vectors @ query_vector
        k = min(k, len(scores))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top], kind="stable")]
        return [Hit(self.chunks[i], float(scores[i])) for i in top]

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / "chunks.jsonl").open("w", encoding="utf-8") as f:
            for c in self.chunks:
                row = {
                    "path": c.span.path,
                    "start": c.span.start,
                    "end": c.span.end,
                    "language": c.language,
                    "symbol": c.symbol,
                    "kind": c.kind,
                    "text": c.text,
                }
                f.write(json.dumps(row) + "\n")
        np.save(directory / "vectors.npy", self.vectors)
        meta = {"file_lengths": self.file_lengths, "build_seconds": self.build_seconds}
        (directory / "meta.json").write_text(json.dumps(meta), encoding="utf-8")

    @classmethod
    def load(cls, directory: Path) -> RepoIndex:
        with (directory / "chunks.jsonl").open(encoding="utf-8") as f:
            chunks = [
                Chunk.make(
                    r["path"],
                    r["start"],
                    r["end"],
                    r["text"],
                    r["language"],
                    r.get("symbol"),
                    r.get("kind", "lines"),
                )
                for r in map(json.loads, f)
            ]
        meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
        return cls(
            chunks,
            np.load(directory / "vectors.npy"),
            meta["file_lengths"],
            meta.get("build_seconds", 0.0),
        )


def chunk_repo(
    root: Path, config: PipelineConfig, max_file_bytes: int = 1_000_000
) -> tuple[list[Chunk], dict[str, int]]:
    scan = scan_repo(root, max_file_bytes=max_file_bytes)
    chunks: list[Chunk] = []
    c = config.chunker
    for f in scan.files:
        text = read_text(root, f.path)
        if c.kind == "ast":
            chunks.extend(
                chunk_ast(
                    f.path,
                    text,
                    f.language,
                    max_lines=c.max_lines,
                    min_lines=c.min_lines,
                    merge_max=c.merge_max,
                    fallback_size=c.size,
                    fallback_overlap=c.overlap,
                )
            )
        else:
            chunks.extend(chunk_lines(f.path, text, f.language, size=c.size, overlap=c.overlap))
    return chunks, {f.path: f.num_lines for f in scan.files}


def document_text(chunk: Chunk, config: PipelineConfig) -> str:
    """What gets indexed for a chunk (embedding and BM25): optional header + the code."""
    header = contextual_header(chunk) if config.chunker.header else ""
    return header + chunk.text


def embedding_text(chunk: Chunk, config: PipelineConfig) -> str:
    return document_text(chunk, config)[: config.embedder.max_chars]


Progress = Callable[[int, int], None]  # (chunks embedded so far, total)
EMBED_STEP = 64  # chunks per progress update


def build_index(
    root: Path, config: PipelineConfig, embedder: Embedder, progress: Progress | None = None
) -> RepoIndex:
    started = time.perf_counter()
    chunks, file_lengths = chunk_repo(root, config)
    log.info("embedding %d chunks from %s", len(chunks), root)
    texts = [embedding_text(c, config) for c in chunks]
    parts = []
    for i in range(0, len(texts), EMBED_STEP):
        parts.append(embedder.embed_documents(texts[i : i + EMBED_STEP]))
        if progress:
            progress(min(i + EMBED_STEP, len(texts)), len(texts))
    vectors = np.concatenate(parts) if parts else embedder.embed_documents([])
    return RepoIndex(chunks, vectors, file_lengths, time.perf_counter() - started)


def load_or_build(
    root: Path,
    cache_dir: Path,
    config: PipelineConfig,
    embedder_factory: Callable[[], Embedder],
    progress: Progress | None = None,
) -> RepoIndex:
    """Return the cached index for (checkout, config fingerprint), building it if needed."""
    directory = cache_dir / config.index_fingerprint()
    if (directory / "vectors.npy").is_file():
        return RepoIndex.load(directory)
    index = build_index(root, config, embedder_factory(), progress)
    index.save(directory)
    return index
