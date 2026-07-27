from pathlib import Path

from rdflib import Graph

from shacl_nl.lint import format_lint_issues, lint_shapes

FIXTURES = Path(__file__).parent / "fixtures"

BROKEN_SHAPES = """
@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix ex: <http://example.org/logistics#> .

ex:GhostShape a sh:NodeShape ;
    sh:targetClass ex:NotARealClass ;
    sh:property [ sh:path ex:notARealProperty ] .

ex:WrongClassRefShape a sh:NodeShape ;
    sh:targetClass ex:Product ;
    sh:property [ sh:path ex:storedAt ; sh:class ex:NotAWarehouse ] .
"""


def _load(path: str) -> Graph:
    graph = Graph()
    graph.parse(FIXTURES / path)
    return graph


def test_lint_clean_shapes_reports_no_issues():
    ontology = _load("extensive_ontology.ttl")
    shapes = _load("extensive_shapes.ttl")

    issues = lint_shapes(shapes, ontology)

    assert issues == []
    assert "No drift found" in format_lint_issues(issues)


def test_lint_flags_unknown_target_class_and_property():
    ontology = _load("extensive_ontology.ttl")
    broken = Graph()
    broken.parse(data=BROKEN_SHAPES, format="turtle")

    issues = lint_shapes(broken, ontology)
    issue_types = {issue["issue"] for issue in issues}
    terms = {issue["term"] for issue in issues}

    assert "unknown_target_class" in issue_types
    assert "unknown_property" in issue_types
    assert "unknown_class_reference" in issue_types
    assert "http://example.org/logistics#NotARealClass" in terms
    assert "http://example.org/logistics#notARealProperty" in terms
    assert "http://example.org/logistics#NotAWarehouse" in terms


def test_lint_does_not_flag_valid_class_reference():
    ontology = _load("extensive_ontology.ttl")
    shapes = Graph()
    shapes.parse(
        data="""
        @prefix sh: <http://www.w3.org/ns/shacl#> .
        @prefix ex: <http://example.org/logistics#> .
        ex:ValidRefShape a sh:NodeShape ;
            sh:targetClass ex:Product ;
            sh:property [ sh:path ex:storedAt ; sh:class ex:Warehouse ] .
        """,
        format="turtle",
    )

    assert lint_shapes(shapes, ontology) == []


def test_lint_skips_complex_property_paths_without_crashing():
    ontology = _load("extensive_ontology.ttl")
    shapes = Graph()
    # sh:path as a blank-node sequence path (rdf:List) rather than a simple IRI
    shapes.parse(
        data="""
        @prefix sh: <http://www.w3.org/ns/shacl#> .
        @prefix ex: <http://example.org/logistics#> .
        ex:SequencePathShape a sh:NodeShape ;
            sh:targetClass ex:Shipment ;
            sh:property [ sh:path ( ex:carriedBy ex:assignedDriver ) ] .
        """,
        format="turtle",
    )

    # should not raise, and shouldn't misreport the blank-node path as an unknown property
    issues = lint_shapes(shapes, ontology)
    assert all(issue["issue"] != "unknown_property" for issue in issues)
