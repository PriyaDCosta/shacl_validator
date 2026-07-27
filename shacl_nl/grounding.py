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
"""

from __future__ import annotations

from rdflib import Graph
from rdflib.namespace import RDF, RDFS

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


def extract_ontology_context(
    graph: Graph,
    target_class: str | None = None,
    max_rows: int = 60,
) -> str:
    """
    Return a compact, LLM-readable text block describing the relevant
    slice of the ontology: classes, their properties, and ranges where known.

    Args:
        graph: an rdflib Graph already loaded with the ontology (and/or data).
        target_class: optional full IRI to scope retrieval to one class
            (recommended when you know which class the constraint targets --
            much smaller, more precise context).
        max_rows: cap on rows retrieved, to keep the prompt small.
    """
    rows = _run(graph, SCHEMA_QUERY, target_class, max_rows)
    mode = "schema (rdfs:domain/range)"

    if not rows:
        rows = _run(graph, DATA_SAMPLE_QUERY, target_class, max_rows)
        mode = "inferred from instance data (no formal schema found)"

    if not rows:
        return "(no ontology context found -- graph may be empty or target_class incorrect)"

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
