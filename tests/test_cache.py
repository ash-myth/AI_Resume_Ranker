from __future__ import annotations

import numpy as np

from resumeiq.retrieval.cache import (
    EmbeddingCache,
    clear_embedding_cache,
    get_embedding_cache,
    vector_topk_search,
)


class _FakeEncoder:
    def __init__(self, dim: int = 8) -> None:
        self.dim = dim
        self.calls: list[list[str]] = []

    def encode(
        self,
        texts: list[str],
        batch_size: int = 32,
        normalize_embeddings: bool = True,
        convert_to_numpy: bool = True,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        self.calls.append(list(texts))
        rng_rows = []
        for t in texts:
            seed = sum(ord(c) * (i + 1) for i, c in enumerate(t)) % (2**31 - 1)
            rng = np.random.default_rng(seed)
            vec = rng.normal(size=self.dim).astype(np.float32)
            if normalize_embeddings:
                vec /= np.linalg.norm(vec) + 1e-12
            rng_rows.append(vec)
        return np.stack(rng_rows, axis=0)


def test_embedding_cache_hits_misses_and_deduplication():
    cache = EmbeddingCache()
    model = _FakeEncoder(dim=6)

    out1 = cache.get_or_encode(model, "model-a", ["alpha", "beta", "alpha"])
    assert out1.shape == (3, 6)
    assert out1.dtype == np.float32
    assert len(model.calls) == 1
    assert model.calls[0] == ["alpha", "beta"]
    assert np.allclose(out1[0], out1[2])
    assert len(cache) == 2

    out2 = cache.get_or_encode(model, "model-a", ["beta", "gamma"])
    assert out2.shape == (2, 6)
    assert len(model.calls) == 2
    assert model.calls[1] == ["gamma"]
    assert np.allclose(out2[0], out1[1])
    assert np.allclose(np.linalg.norm(out2, axis=1), 1.0, atol=1e-5)

    # Different model name must miss even for identical text
    _ = cache.get_or_encode(model, "model-b", ["alpha"])
    assert len(model.calls) == 3
    assert model.calls[2] == ["alpha"]
    assert cache.hits == 1
    assert cache.misses == 5


def test_embedding_cache_disk_roundtrip_and_corrupt_recovery(tmp_path):
    cache = EmbeddingCache(persist_dir=tmp_path)
    model = _FakeEncoder(dim=8)
    expected = cache.get_or_encode(model, "model-x", ["resume one", "resume two"])
    assert cache.save() is True

    reloaded = EmbeddingCache(persist_dir=tmp_path)
    assert len(reloaded) == 2
    model2 = _FakeEncoder(dim=8)
    actual = reloaded.get_or_encode(model2, "model-x", ["resume two", "resume one"])
    assert model2.calls == []
    assert np.allclose(actual[0], expected[1], atol=1e-6)
    assert np.allclose(actual[1], expected[0], atol=1e-6)

    # Corrupt cache files must be ignored silently
    (tmp_path / "embedding_keys.json").write_text("{not valid json", encoding="utf-8")
    corrupt = EmbeddingCache(persist_dir=tmp_path)
    assert len(corrupt) == 0


def test_embedding_cache_singleton_lifecycle(tmp_path):
    clear_embedding_cache()
    c1 = get_embedding_cache()
    c2 = get_embedding_cache()
    assert c1 is c2

    c3 = get_embedding_cache(persist_dir=tmp_path)
    assert c3 is not c1
    assert c3.persist_dir == tmp_path

    clear_embedding_cache()
    c4 = get_embedding_cache()
    assert c4 is not c3


def test_vector_topk_search_exactness():
    rng = np.random.default_rng(42)
    docs = rng.normal(size=(50, 16)).astype(np.float32)
    docs /= np.linalg.norm(docs, axis=1, keepdims=True)
    q = rng.normal(size=(16,)).astype(np.float32)
    q /= np.linalg.norm(q)

    scores, indices = vector_topk_search(q, docs, k=7)
    brute = docs @ q
    expected_idx = np.argsort(-brute)[:7]
    expected_scores = brute[expected_idx]

    assert scores.shape == (7,)
    assert indices.shape == (7,)
    assert np.array_equal(indices, expected_idx)
    assert np.allclose(scores, expected_scores, atol=1e-6)

    # Edge cases: k > n, empty docs, k == 0
    s_all, i_all = vector_topk_search(q.reshape(1, -1), docs[:3], k=10)
    assert s_all.shape == (3,)
    assert i_all.shape == (3,)

    s_empty, i_empty = vector_topk_search(q, np.empty((0, 16), dtype=np.float32), k=5)
    assert s_empty.size == 0 and i_empty.size == 0

    s_zero, i_zero = vector_topk_search(q, docs, k=0)
    assert s_zero.size == 0 and i_zero.size == 0
