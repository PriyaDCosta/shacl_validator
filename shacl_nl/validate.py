"""
Validation: run a SHACL shapes graph against a data graph using pySHACL.

Used both as the user-facing "run this validation" entry point and,
internally by `generate.py`-adjacent workflows, as the semantic
self-check step before handing a generated shape back to the user.
"""

from __future__ import annotations

from typing import Any

import pyshacl
from rdflib import Graph
from rdflib.namespace import SH


def _load(source: str | Graph, fmt: str | None = None) -> Graph:
    if isinstance(source, Graph):
        return source
    g = Graph()
    g.parse(source, format=fmt)
    return g


def run_validation(
    shapes: str | Graph,
    data: str | Graph,
    ont_graph: str | Graph | None = None,
    inference: str = "none",
    abort_on_first: bool = False,
) -> dict[str, Any]:
    """
    Validate `data` against `shapes` with pySHACL.

    Args:
        shapes: path/URL to a SHACL shapes file, or an already-loaded rdflib Graph.
        data: path/URL to the RDF data graph, or an already-loaded rdflib Graph.
        ont_graph: optional extra ontology to load for inferencing (e.g. OWL axioms).
        inference: pySHACL inference option: "none", "rdfs", "owlrl", or "both".
        abort_on_first: stop at the first violation instead of collecting all.

    Returns:
        dict with keys: conforms (bool), results_text (str), results_ttl (str),
        violation_count (int).
    """
    shapes_graph = _load(shapes)
    data_graph = _load(data)
    ont = _load(ont_graph) if ont_graph is not None else None

    conforms, results_graph, results_text = pyshacl.validate(
        data_graph=data_graph,
        shacl_graph=shapes_graph,
        ont_graph=ont,
        inference=inference,
        abort_on_first=abort_on_first,
        allow_infos=True,
        allow_warnings=True,
    )

    violation_count = len(list(results_graph.subjects(predicate=SH.resultSeverity, object=None)))

    return {
        "conforms": conforms,
        "results_text": results_text,
        "results_ttl": results_graph.serialize(format="turtle"),
        "violation_count": violation_count,
    }
