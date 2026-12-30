"""Embeddings.

Two implementations behind one tiny interface:

``LocalHashEmbedder`` — deterministic hashed bag-of-words + character n-grams. No downloads, no
network, no API spend, same vector on every machine. It is *not* semantic: it will not know that
"the customer was left out of pocket" resembles "financial detriment". That is the point. The
lab measures how much of the retrieval quality is actually carried by the cheap lexical signal
(answer: on a clause-numbered corpus with a controlled vocabulary, a lot of it), and then you
swap in a real model and measure the delta instead of guessing it.

``OpenAIEmbedder`` — real dense vectors over HTTPS (no SDK needed). Anthropic has no embeddings
endpoint, so the usual production pattern applies: one vendor for generation, another for
embedding. The retrieval layer must not care, which is exactly why this is an interface.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
import urllib.error
import urllib.request
from typing import Any, Iterable, Protocol, Sequence, runtime_checkable

import numpy as np

from ..logging_setup import get_logger
from ..text_utils import tokenize

log = get_logger("pca.embeddings")

_NON_ALNUM = re.compile(r"[^a-z0-9]+")


@runtime_checkable
class EmbeddingCache(Protocol):
    def get_embedding(self, model: str, key: str) -> list[float] | None: ...

    def put_embedding(self, model: str, key: str, vector: Sequence[float]) -> None: ...


class EmbeddingError(RuntimeError):
    pass


def _hash_bucket(feature: str, dim: int) -> tuple[int, float]:
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
    value = int.from_bytes(digest, "big")
    return value % dim, 1.0 if (value >> 63) & 1 else -1.0


def _features(text: str) -> list[tuple[str, float]]:
    """Unigrams + bigrams + char-4grams, with feature-class weights."""
    tokens = tokenize(text)
    feats: list[tuple[str, float]] = [("w:" + t, 1.0) for t in tokens]
    feats.extend((f"b:{tokens[i]}+{tokens[i + 1]}", 0.5) for i in range(len(tokens) - 1))
    for word in _NON_ALNUM.split((text or "").lower()):
        if len(word) >= 6 and word.isalpha():
            feats.extend((f"c:{word[i:i + 4]}", 0.18) for i in range(len(word) - 3))
    return feats


def hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class LocalHashEmbedder:
    """Deterministic, dependency-free dense-ish vectors."""

    provider = "local"

    def __init__(self, dim: int = 512, model: str = "pca-hashbow") -> None:
        self.dim = int(dim)
        self.name = f"{model}-{self.dim}"

    def embed_one(self, text: str) -> np.ndarray:
        vector = np.zeros(self.dim, dtype=np.float32)
        counts: dict[str, float] = {}
        for feature, weight in _features(text):
            counts[feature] = counts.get(feature, 0.0) + weight
        for feature, weight in counts.items():
            index, sign = _hash_bucket(feature, self.dim)
            vector[index] += sign * (1.0 + math.log(weight))
        norm = float(np.linalg.norm(vector))
        if norm == 0.0:
            vector[0] = 1.0
            norm = 1.0
        return vector / norm

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [self.embed_one(t).tolist() for t in texts]

    def __repr__(self) -> str:  # pragma: no cover
        return f"LocalHashEmbedder(dim={self.dim})"


class OpenAIEmbedder:
    provider = "openai"

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "text-embedding-3-small",
        dim: int = 1536,
        batch_size: int = 32,
        timeout: int = 60,
        max_retries: int = 3,
        cache: EmbeddingCache | None = None,
        base_url: str = "https://api.openai.com/v1",
    ) -> None:
        if not api_key:
            raise EmbeddingError("OPENAI_API_KEY is not set")
        self.api_key = api_key
        self.model = model
        self.name = model
        self.dim = int(dim)
        self.batch_size = int(batch_size)
        self.timeout = timeout
        self.max_retries = max_retries
        self.cache = cache
        self.base_url = base_url.rstrip("/")

    def _call(self, batch: Sequence[str]) -> list[list[float]]:
        payload = json.dumps({"model": self.model, "input": list(batch)}).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}/embeddings",
            data=payload,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        delay = 1.0
        last_error: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    body = json.loads(response.read().decode("utf-8"))
                rows = sorted(body["data"], key=lambda row: row.get("index", 0))
                return [row["embedding"] for row in rows]
            except (urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError) as exc:
                last_error = exc
                detail = getattr(exc, "read", lambda: b"")().decode("utf-8", "ignore")[:200]
                log.warning("embedding call failed attempt=%s error=%s %s", attempt, type(exc).__name__, detail)
                if attempt == self.max_retries:
                    break
                time.sleep(delay)
                delay *= 2
        raise EmbeddingError(f"embedding request failed: {last_error}")

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        out: list[list[float] | None] = [None] * len(texts)
        pending: list[int] = []
        for index, text in enumerate(texts):
            key = hash_text(text)
            cached = self.cache.get_embedding(self.name, key) if self.cache else None
            if cached is not None:
                out[index] = list(cached)
            else:
                pending.append(index)
        if pending:
            log.info("embedding %d/%d texts via %s", len(pending), len(texts), self.model)
            for start in range(0, len(pending), self.batch_size):
                window = pending[start: start + self.batch_size]
                vectors = self._call([texts[i] for i in window])
                for offset, index in enumerate(window):
                    vector = list(map(float, vectors[offset]))
                    out[index] = vector
                    if self.cache:
                        self.cache.put_embedding(self.name, hash_text(texts[index]), vector)
        return [v if v is not None else [0.0] * self.dim for v in out]


def make_embedder(config: Any, *, cache: EmbeddingCache | None = None):
    """Build the embedder named in config. Falls back to local with a loud warning."""
    provider = str(config.get("embedding.provider", "local")).lower()
    dim = int(config.get("embedding.dim", 512))
    model = str(config.get("embedding.model", "pca-hashbow"))
    if provider == "local":
        return LocalHashEmbedder(dim=dim, model=model.replace(f"-{dim}", ""))
    if provider == "openai":
        import os

        api_key = os.getenv("OPENAI_API_KEY", "")
        if not api_key:
            log.warning("embedding.provider=openai but OPENAI_API_KEY is unset; using local embedder")
            return LocalHashEmbedder(dim=dim, model="pca-hashbow")
        embedder = OpenAIEmbedder(
            api_key=api_key,
            model=model,
            dim=int(config.get("embedding.openai_dim", 1536)),
            batch_size=int(config.get("embedding.batch_size", 32)),
            cache=cache,
        )
        return embedder
    raise EmbeddingError(f"unknown embedding provider '{provider}' (local|openai)")


def as_matrix(vectors: Iterable[Sequence[float]]) -> np.ndarray:
    array = np.asarray(list(vectors), dtype=np.float32)
    if array.size == 0:
        return array.reshape(0, 0)
    return array


def normalise_rows(matrix: np.ndarray) -> np.ndarray:
    if matrix.size == 0:
        return matrix
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return matrix / norms
