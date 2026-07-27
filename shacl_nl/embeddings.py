"""
Pluggable text embedding interface, used for two things elsewhere in the
package: scoping ontology grounding to the properties most relevant to a
constraint (see `grounding.py`), and retrieving similar few-shot examples
(see `examples.py`).

Mirrors the `LLMProvider` pattern in `llm.py`: a small ABC, a factory, and a
dependency-free default so the retrieval-augmented parts of the pipeline stay
testable offline. `HashingEmbeddingProvider` is not a state-of-the-art
embedding model -- it's a deterministic bag-of-words feature-hashing vector,
good enough to rank a few dozen ontology properties or example constraints
by lexical similarity without requiring an API key or a heavy ML dependency.
Swap in `OpenAIEmbeddingProvider` (or your own) for real semantic retrieval.
"""

from __future__ import annotations

import hashlib
import math
import os
import re
from abc import ABC, abstractmethod

_TOKEN_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|[0-9]+")


def tokenize(text: str) -> list[str]:
    """Split on non-alphanumerics and camelCase/PascalCase boundaries, lowercased.

    "weightKg" -> ["weight", "kg"], "sh:minExclusive" -> ["sh", "min", "exclusive"].
    Ontology local names and NL constraints are both dominated by identifiers
    like this, so splitting on case boundaries matters for lexical overlap.
    """
    return [t.lower() for t in _TOKEN_RE.findall(text)]


class EmbeddingProvider(ABC):
    """Minimal interface every embedding provider must implement."""

    @abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one fixed-length vector per input text, in the same order."""
        raise NotImplementedError


class HashingEmbeddingProvider(EmbeddingProvider):
    """
    Dependency-free, deterministic bag-of-words embedding via the hashing
    trick (Weinberger et al.). No network calls, no API key -- safe to use
    as the default so retrieval-augmented features work offline and in tests.
    """

    def __init__(self, dimensions: int = 256):
        self._dim = dimensions

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self._dim
        for token in tokenize(text):
            digest = hashlib.md5(token.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "big") % self._dim
            sign = 1.0 if digest[4] & 1 == 0 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0:
            vec = [v / norm for v in vec]
        return vec


class OpenAIEmbeddingProvider(EmbeddingProvider):
    """Uses OpenAI's embeddings API. Requires `pip install shacl-nl[openai]`."""

    def __init__(self, model: str = "text-embedding-3-small", api_key: str | None = None):
        try:
            import openai
        except ImportError as e:
            raise ImportError(
                "OpenAIEmbeddingProvider requires the `openai` package. "
                "Install with: pip install shacl-nl[openai]"
            ) from e

        self._client = openai.OpenAI(api_key=api_key or os.environ.get("OPENAI_API_KEY"))
        self._model = model

    def embed(self, texts: list[str]) -> list[list[float]]:
        response = self._client.embeddings.create(model=self._model, input=texts)
        return [item.embedding for item in response.data]


_PROVIDERS = {
    "hashing": HashingEmbeddingProvider,
    "openai": OpenAIEmbeddingProvider,
}


def get_embedding_provider(provider: str = "hashing", **kwargs) -> EmbeddingProvider:
    """Factory for embedding providers, mirroring `llm.get_llm_provider`."""
    try:
        cls = _PROVIDERS[provider]
    except KeyError:
        raise ValueError(
            f"Unknown embedding provider '{provider}'. Available: {sorted(_PROVIDERS)}"
        ) from None
    return cls(**kwargs)


def cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def rank_by_similarity(
    query: str,
    candidates: list[str],
    embedder: EmbeddingProvider | None = None,
    k: int | None = None,
) -> list[tuple[int, float]]:
    """
    Rank `candidates` by embedding similarity to `query`.

    Returns a list of (index_into_candidates, score) sorted by descending
    score, truncated to the top `k` if given.
    """
    if not candidates:
        return []

    embedder = embedder or HashingEmbeddingProvider()
    vectors = embedder.embed([query, *candidates])
    query_vec, candidate_vecs = vectors[0], vectors[1:]

    scored = [(i, cosine_similarity(query_vec, v)) for i, v in enumerate(candidate_vecs)]
    scored.sort(key=lambda pair: pair[1], reverse=True)
    return scored[:k] if k is not None else scored
