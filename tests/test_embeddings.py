from shacl_nl.embeddings import (
    HashingEmbeddingProvider,
    cosine_similarity,
    rank_by_similarity,
    tokenize,
)


def test_tokenize_splits_camel_case_and_lowercases():
    assert tokenize("weightKg") == ["weight", "kg"]
    assert tokenize("sh:minExclusive") == ["sh", "min", "exclusive"]
    assert tokenize("stock_quantity") == ["stock", "quantity"]


def test_hashing_embedding_is_deterministic_and_normalized():
    embedder = HashingEmbeddingProvider(dimensions=64)
    v1 = embedder.embed(["every Shipment must have a positive weight"])[0]
    v2 = embedder.embed(["every Shipment must have a positive weight"])[0]

    assert v1 == v2
    assert len(v1) == 64
    norm = sum(x * x for x in v1) ** 0.5
    assert abs(norm - 1.0) < 1e-9 or norm == 0.0


def test_cosine_similarity_identical_vs_unrelated_text():
    embedder = HashingEmbeddingProvider(dimensions=128)
    weight_text = "Shipment weight must be a positive decimal number"
    stock_text = "Product stock quantity must not be negative"

    a, b = embedder.embed([weight_text, weight_text])
    assert cosine_similarity(a, b) > 0.99

    c = embedder.embed([stock_text])[0]
    # some shared tokens (must, be, negative/positive numeric-ish) but clearly less similar
    assert cosine_similarity(a, c) < cosine_similarity(a, b)


def test_rank_by_similarity_orders_most_relevant_first():
    candidates = [
        "Product stock quantity must never be negative.",
        "Every Shipment must have a positive weight.",
        "An Order's status must be one of a fixed set of values.",
    ]
    ranked = rank_by_similarity("the shipment weight has to be greater than zero", candidates, k=2)

    assert len(ranked) == 2
    top_index, _top_score = ranked[0]
    assert candidates[top_index] == "Every Shipment must have a positive weight."


def test_rank_by_similarity_empty_candidates_returns_empty():
    assert rank_by_similarity("anything", []) == []
