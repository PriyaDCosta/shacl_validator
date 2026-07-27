"""
shacl-nl lint: catch drift between a SHACL shapes file and the ontology it's
meant to be constraining.

Shapes are often hand-written, or generated once and never regenerated after
the ontology evolves (a property renamed, a class removed). pySHACL will
happily validate against a shape that references a property which no longer
exists in the schema -- sh:path just never matches anything, and the shape
silently stops doing its job. This is a static check with no LLM call: walk
the shapes graph for sh:targetClass / sh:class / sh:path terms and flag any
that aren't declared (or used) anywhere in the ontology graph.

"Known" classes/properties are collected both from formal rdfs:Class /
rdf:Property declarations and from how terms are actually used elsewhere in
the ontology graph (as an rdfs:domain/range, or as an rdf:type / predicate
in instance data) -- the same lenient, schema-or-data philosophy
`grounding.py`'s fallback mode uses, since plenty of real-world graphs don't
have a fully formal schema.
"""

from __future__ import annotations

from rdflib import Graph, URIRef
from rdflib.namespace import OWL, RDF, RDFS, SH


def _known_classes(ontology: Graph) -> set[str]:
    classes = {str(s) for s in ontology.subjects(RDF.type, RDFS.Class)}
    classes |= {str(s) for s in ontology.subjects(RDF.type, OWL.Class)}
    classes |= {str(o) for o in ontology.objects(None, RDFS.domain)}
    classes |= {str(o) for o in ontology.objects(None, RDFS.range)}
    classes |= {str(o) for o in ontology.objects(None, RDF.type)}
    return classes


def _known_properties(ontology: Graph) -> set[str]:
    props = {str(s) for s in ontology.subjects(RDF.type, RDF.Property)}
    props |= {str(s) for s in ontology.subjects(RDFS.domain, None)}
    props |= {str(s) for s in ontology.subjects(RDFS.range, None)}
    props |= {str(p) for _s, p, _o in ontology if p != RDF.type}
    return props


def lint_shapes(shapes: Graph, ontology: Graph) -> list[dict]:
    """
    Find sh:targetClass / sh:class / sh:path terms in `shapes` that don't
    exist in `ontology`.

    Only simple (single-IRI) sh:path values are checked -- complex property
    paths (sequence/alternative/inverse, expressed as blank-node lists) are
    skipped rather than mis-flagged.

    Returns a list of {"issue", "term", "shape"} dicts, one per distinct
    (issue, shape, term) found. Empty list means no drift detected.
    """
    known_classes = _known_classes(ontology)
    known_props = _known_properties(ontology)

    issues: list[dict] = []
    seen: set[tuple[str, str, str]] = set()

    def _add(issue: str, shape, term) -> None:
        key = (issue, str(shape), str(term))
        if key not in seen:
            seen.add(key)
            issues.append({"issue": issue, "term": str(term), "shape": str(shape)})

    for shape, _pred, target_class in shapes.triples((None, SH.targetClass, None)):
        if str(target_class) not in known_classes:
            _add("unknown_target_class", shape, target_class)

    for shape, _pred, cls in shapes.triples((None, SH["class"], None)):
        if str(cls) not in known_classes:
            _add("unknown_class_reference", shape, cls)

    for shape, _pred, path in shapes.triples((None, SH.path, None)):
        if isinstance(path, URIRef) and str(path) not in known_props:
            _add("unknown_property", shape, path)

    return issues


def format_lint_issues(issues: list[dict]) -> str:
    if not issues:
        return "No drift found: all sh:targetClass / sh:class / sh:path terms exist in the ontology."
    lines = [f"{len(issues)} issue(s) found:"]
    for issue in issues:
        lines.append(f"  [{issue['issue']}] {issue['term']}  (in shape {issue['shape']})")
    return "\n".join(lines)
