"""
Ontology grounding.

Before asking an LLM to write a SHACL shape, we retrieve the actual
classes/properties/ranges it should use from the target graph. This
is the single biggest lever against hallucinated predicates and
datatypes -- the LLM is instructed to only use terms that appear in
this retrieved context.

Two retrieval modes, tried in order:
  1. Schema-level: rdfs:domain / rdfs:range triples (proper OWL/RDFS ontology).
  2. Data-level fallback: infer per-class properties by sampling
     actual instance triples (works even on graphs with no formal
     schema, e.g. loosely-typed real-world KGs).

Both modes retrieve up to `max_rows` class/property/range rows and, without
further scoping, dump all of them into the prompt -- fine for a small
ontology, unwieldy for a large one. When a `constraint` is supplied (with
`target_class` omitted or too broad), rows are additionally ranked by
embedding similarity to the constraint text and truncated to `top_k`, so
large ontologies stay usable without hand-picking `target_class` every time.
"""

from __future__ import annotations

from rdflib import Graph
from rdflib.namespace import RDF, RDFS

from .embeddings import EmbeddingProvider, rank_by_similarity

SCHEMA_QUERY = """
SELECT ?class ?prop ?range WHERE {
  ?prop rdfs:domain ?class .
  OPTIONAL { ?prop rdfs:range ?range . }
  %CLASS_FILTER%
}
LIMIT %LIMIT%
"""

DATA_SAMPLE_QUERY = """
SELECT DISTINCT ?class ?prop WHERE {
  ?s a ?class ;
     ?prop ?o .
  %CLASS_FILTER%
  FILTER(?prop != rdf:type)
}
LIMIT %LIMIT%
"""


def _run(graph: Graph, query: str, target_class: str | None, limit: int):
    class_filter = f"FILTER(?class = <{target_class}>)" if target_class else ""
    q = query.replace("%CLASS_FILTER%", class_filter).replace("%LIMIT%", str(limit))
    return list(graph.query(q, initNs={"rdfs": RDFS, "rdf": RDF}))


def _local_name(iri: str) -> str:
    return iri.rsplit("#", 1)[-1].rsplit("/", 1)[-1]


def _row_text(row) -> str:
    parts = [_local_name(str(row.get("class"))), _local_name(str(row.get("prop")))]
    rng = row.get("range")
    if rng:
        parts.append(_local_name(str(rng)))
    return " ".join(parts)


def extract_ontology_context(
    graph: Graph,
    target_class: str | None = None,
    max_rows: int = 60,
    constraint: str | None = None,
    embedder: EmbeddingProvider | None = None,
    top_k: int | None = None,
) -> str:
    """
    Return a compact, LLM-readable text block describing the relevant
    slice of the ontology: classes, their properties, and ranges where known.

    Args:
        graph: an rdflib Graph already loaded with the ontology (and/or data).
        target_class: optional full IRI to scope retrieval to one class
            (recommended when you know which class the constraint targets --
            much smaller, more precise context).
        max_rows: cap on rows retrieved via SPARQL, before any embedding rerank.
        constraint: optional NL constraint text. When given, retrieved rows
            are ranked by embedding similarity to this text and truncated to
            `top_k` -- the main lever for keeping large-ontology prompts small
            and precise without requiring `target_class`.
        embedder: embedding provider for the `constraint` ranking step.
            Defaults to the dependency-free `HashingEmbeddingProvider`.
        top_k: max rows to keep after ranking. Defaults to 20 when
            `constraint` is given, ignored otherwise.
    """
    rows = _run(graph, SCHEMA_QUERY, target_class, max_rows)
    mode = "schema (rdfs:domain/range)"

    if not rows:
        rows = _run(graph, DATA_SAMPLE_QUERY, target_class, max_rows)
        mode = "inferred from instance data (no formal schema found)"

    if not rows:
        return "(no ontology context found -- graph may be empty or target_class incorrect)"

    if constraint:
        k = top_k if top_k is not None else 20
        ranked = rank_by_similarity(constraint, [_row_text(r) for r in rows], embedder=embedder, k=k)
        rows = [rows[i] for i, _score in ranked]
        mode += f", top {len(rows)} ranked by relevance to constraint"

    by_class: dict[str, list[str]] = {}
    for row in rows:
        cls = str(row.get("class"))
        prop = str(row.get("prop"))
        rng = row.get("range")
        entry = f"{prop} -> {rng}" if rng else prop
        by_class.setdefault(cls, []).append(entry)

    lines = [f"# Ontology context ({mode})"]
    for cls, props in by_class.items():
        lines.append(f"\nClass: {cls}")
        for p in sorted(set(props)):
            lines.append(f"  - {p}")

    return "\n".join(lines)
