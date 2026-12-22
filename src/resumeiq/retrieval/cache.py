from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
from pathlib import Path
from typing import Any

import numpy as np

from resumeiq.config import PROJECT_ROOT
from resumeiq.logging_utils import get_logger

logger = get_logger(__name__)

DEFAULT_CACHE_DIR = PROJECT_ROOT / "data" / "cache"
_KEYS_FILENAME = "embedding_keys.json"
_VECS_FILENAME = "embeddings.npz"


def _make_key(model_name: str, text: str) -> str:
    payload = f"{model_name}::{text}".encode()
    return hashlib.sha256(payload).hexdigest()


def _l2_normalize_rows(matrix: np.ndarray) -> np.ndarray:
    arr = np.asarray(matrix, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.size == 0:
        return arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe_norms = np.where(norms > 1e-12, norms, 1.0)
    return (arr / safe_norms).astype(np.float32, copy=False)


class EmbeddingCache:
    """Thread-safe content-hash embedding cache storing L2-normalized float32 vectors."""

    def __init__(
        self,
        persist_dir: Path | str | None = None,
        auto_save: bool = False,
    ) -> None:
        self.persist_dir = Path(persist_dir) if persist_dir is not None else None
        self.auto_save = auto_save
        self._lock = threading.Lock()
        self._vectors: dict[str, np.ndarray] = {}
        self.hits = 0
        self.misses = 0
        if self.persist_dir is not None:
            self.load()

    def __len__(self) -> int:
        with self._lock:
            return len(self._vectors)

    def memory_bytes(self) -> int:
        with self._lock:
            return sum(v.nbytes for v in self._vectors.values())

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "entries": len(self._vectors),
                "hits": self.hits,
                "misses": self.misses,
                "memory_bytes": sum(v.nbytes for v in self._vectors.values()),
            }

    def clear(self, delete_disk: bool = False) -> None:
        with self._lock:
            self._vectors.clear()
            self.hits = 0
            self.misses = 0
            if delete_disk and self.persist_dir is not None:
                for fname in (_KEYS_FILENAME, _VECS_FILENAME):
                    fpath = self.persist_dir / fname
                    if fpath.exists():
                        try:
                            fpath.unlink()
                        except OSError:
                            pass

    def load(self) -> int:
        """Load cached vectors from disk, silently ignoring missing or corrupt files."""
        if self.persist_dir is None:
            return 0
        keys_path = self.persist_dir / _KEYS_FILENAME
        vecs_path = self.persist_dir / _VECS_FILENAME
        if not keys_path.exists() or not vecs_path.exists():
            return 0
        try:
            raw_keys = json.loads(keys_path.read_text(encoding="utf-8"))
            if not isinstance(raw_keys, list) or not all(isinstance(k, str) for k in raw_keys):
                return 0
            with np.load(vecs_path, allow_pickle=False) as data:
                if "vectors" not in data:
                    return 0
                mat = np.asarray(data["vectors"], dtype=np.float32)
            if mat.ndim != 2 or mat.shape[0] != len(raw_keys):
                return 0
            mat = _l2_normalize_rows(mat)
            with self._lock:
                self._vectors = {key: mat[i].copy() for i, key in enumerate(raw_keys)}
            return len(raw_keys)
        except Exception as exc:
            logger.debug("Ignoring corrupt embedding cache at %s: %s", self.persist_dir, exc)
            return 0

    def save(self) -> bool:
        """Atomically persist the in-memory cache to .npz + keys JSON."""
        if self.persist_dir is None:
            return False
        with self._lock:
            if not self._vectors:
                return False
            keys = list(self._vectors.keys())
            mat = np.stack([self._vectors[k] for k in keys], axis=0).astype(np.float32, copy=False)

        self.persist_dir.mkdir(parents=True, exist_ok=True)
        keys_target = self.persist_dir / _KEYS_FILENAME
        vecs_target = self.persist_dir / _VECS_FILENAME

        tmp_vecs_path: str | None = None
        tmp_keys_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=self.persist_dir, suffix=".npz.tmp", delete=False
            ) as tmp_vf:
                tmp_vecs_path = tmp_vf.name
                np.savez(tmp_vf, vectors=mat)

            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self.persist_dir,
                suffix=".json.tmp",
                delete=False,
            ) as tmp_kf:
                tmp_keys_path = tmp_kf.name
                json.dump(keys, tmp_kf)

            os.replace(tmp_vecs_path, vecs_target)
            tmp_vecs_path = None
            os.replace(tmp_keys_path, keys_target)
            tmp_keys_path = None
            return True
        except Exception as exc:
            logger.warning("Failed to persist embedding cache to %s: %s", self.persist_dir, exc)
            for p in (tmp_vecs_path, tmp_keys_path):
                if p and os.path.exists(p):
                    try:
                        os.unlink(p)
                    except OSError:
                        pass
            return False

    def get_or_encode(
        self,
        model: Any,
        model_name: str,
        texts: list[str],
        batch_size: int = 32,
    ) -> np.ndarray:
        """Return stacked L2-normalized float32 embeddings in input order, encoding only misses."""
        if not texts:
            return np.empty((0, 0), dtype=np.float32)

        keys = [_make_key(model_name, t) for t in texts]
        miss_texts: list[str] = []
        miss_keys: list[str] = []
        seen_miss: set[str] = set()

        with self._lock:
            for key, text in zip(keys, texts, strict=True):
                if key in self._vectors:
                    self.hits += 1
                else:
                    self.misses += 1
                    if key not in seen_miss:
                        seen_miss.add(key)
                        miss_keys.append(key)
                        miss_texts.append(text)

        if miss_texts:
            encoded = model.encode(
                miss_texts,
                batch_size=batch_size,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            normed = _l2_normalize_rows(encoded)
            with self._lock:
                for i, key in enumerate(miss_keys):
                    self._vectors[key] = normed[i].astype(np.float32, copy=False)
            if self.auto_save and self.persist_dir is not None:
                self.save()

        with self._lock:
            return np.stack([self._vectors[k] for k in keys], axis=0).astype(np.float32, copy=False)


_CACHE_LOCK = threading.Lock()
_GLOBAL_CACHE: EmbeddingCache | None = None


def get_embedding_cache(persist_dir: Path | str | None = None) -> EmbeddingCache:
    """Return the process-wide EmbeddingCache singleton."""
    global _GLOBAL_CACHE
    resolved = Path(persist_dir) if persist_dir is not None else None
    with _CACHE_LOCK:
        if _GLOBAL_CACHE is None:
            _GLOBAL_CACHE = EmbeddingCache(persist_dir=resolved)
        elif resolved is not None and _GLOBAL_CACHE.persist_dir != resolved:
            _GLOBAL_CACHE = EmbeddingCache(persist_dir=resolved)
        return _GLOBAL_CACHE


def clear_embedding_cache(delete_disk: bool = False) -> None:
    """Reset the global EmbeddingCache singleton (primarily for tests)."""
    global _GLOBAL_CACHE
    with _CACHE_LOCK:
        if _GLOBAL_CACHE is not None:
            _GLOBAL_CACHE.clear(delete_disk=delete_disk)
        _GLOBAL_CACHE = None


def vector_topk_search(
    query_vec: np.ndarray,
    doc_vecs: np.ndarray,
    k: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return top-k inner-product (scores, indices) using FAISS if installed, else NumPy."""
    docs = np.ascontiguousarray(doc_vecs, dtype=np.float32)
    q = np.ascontiguousarray(query_vec, dtype=np.float32).reshape(-1)
    if docs.ndim != 2 or docs.shape[0] == 0 or k <= 0:
        return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.int64)

    n_docs, dim = docs.shape
    top_k = min(int(k), n_docs)

    try:
        import faiss  # type: ignore[import-not-found]

        index = faiss.IndexFlatIP(dim)
        index.add(docs)
        scores, indices = index.search(q.reshape(1, dim), top_k)
        return (
            np.asarray(scores[0], dtype=np.float32),
            np.asarray(indices[0], dtype=np.int64),
        )
    except ImportError:
        pass

    sims = np.dot(docs, q).astype(np.float32, copy=False)
    if top_k == n_docs:
        order = np.argsort(-sims, kind="stable")
    else:
        part = np.argpartition(-sims, top_k - 1)[:top_k]
        order = part[np.argsort(-sims[part], kind="stable")]
    return sims[order].astype(np.float32, copy=False), order.astype(np.int64, copy=False)
