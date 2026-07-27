from pathlib import Path

from rdflib import Graph

from shacl_nl.generate import generate_shape
from shacl_nl.grounding import extract_ontology_context
from shacl_nl.llm import get_llm_provider
from shacl_nl.validate import run_validation

FIXTURES = Path(__file__).parent / "fixtures"
NS = "http://example.org/logistics#"

CANNED_PRODUCT_SHAPE = """
@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix ex: <http://example.org/logistics#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .

ex:ProductPriceShape
    a sh:NodeShape ;
    sh:targetClass ex:Product ;
    sh:property [
        sh:path ex:priceUsd ;
        sh:datatype xsd:decimal ;
        sh:minExclusive 0 ;
    ] .
"""


def _load_ontology() -> Graph:
    graph = Graph()
    graph.parse(FIXTURES / "extensive_ontology.ttl")
    return graph


# ---------------------------------------------------------------------------
# Grounding over a wide, multi-class ontology
# ---------------------------------------------------------------------------


def test_grounding_scopes_to_single_class_among_many():
    graph = _load_ontology()

    context = extract_ontology_context(graph, target_class=f"{NS}Product")

    assert "priceUsd" in context
    assert "stockQuantity" in context
    assert "sku" in context
    # properties belonging to unrelated classes must not leak in
    assert "salary" not in context
    assert "weightKg" not in context
    assert "licensePlate" not in context


def test_grounding_with_constraint_scopes_large_ontology_without_target_class():
    graph = _load_ontology()

    # no target_class given -- embedding-based ranking against the constraint
    # text should still narrow this down to Product (and related) rows only.
    context = extract_ontology_context(
        graph, constraint="a Product's price in USD must be a positive number", top_k=6
    )

    assert "top 6 ranked by relevance" in context
    assert "priceUsd" in context
    # a totally unrelated property should be ranked out of the top 6
    assert "licensePlate" not in context


def test_grounding_without_target_class_covers_all_nine_classes():
    graph = _load_ontology()

    context = extract_ontology_context(graph)

    for cls in [
        "Person",
        "Employee",
        "Organization",
        "Warehouse",
        "Address",
        "Product",
        "Order",
        "Shipment",
        "Vehicle",
    ]:
        assert f"{NS}{cls}" in context


def test_grounding_falls_back_to_data_sample_when_no_schema_present():
    # Load only instance data, no rdfs:domain/range triples at all.
    graph = Graph()
    graph.parse(FIXTURES / "extensive_data.ttl")

    context = extract_ontology_context(graph, target_class=f"{NS}Vehicle")

    assert "inferred from instance data" in context
    assert "capacityKg" in context
    assert "licensePlate" in context


# ---------------------------------------------------------------------------
# Generation against a larger ontology context
# ---------------------------------------------------------------------------


def test_generate_shape_against_extensive_ontology():
    graph = _load_ontology()
    context = extract_ontology_context(graph, target_class=f"{NS}Product")

    llm = get_llm_provider("echo", fixed_response=CANNED_PRODUCT_SHAPE)
    ttl, parsed_graph = generate_shape("product price must be positive", context, llm)

    assert len(parsed_graph) > 0
    assert "ProductPriceShape" in ttl


def test_generate_shape_retries_across_multiple_bad_attempts():
    attempts = {"n": 0}

    def fn(system, user):
        attempts["n"] += 1
        if attempts["n"] < 3:
            return f"not turtle at all, attempt {attempts['n']} {{{{"
        return CANNED_PRODUCT_SHAPE

    llm = get_llm_provider("echo", fn=fn)
    graph = _load_ontology()
    context = extract_ontology_context(graph, target_class=f"{NS}Product")

    ttl, parsed_graph = generate_shape(
        "product price must be positive", context, llm, max_retries=5
    )

    assert attempts["n"] == 3
    assert len(parsed_graph) > 0


# ---------------------------------------------------------------------------
# Validation of a large, multi-class data graph against many shapes at once
# ---------------------------------------------------------------------------


def test_extensive_dataset_reports_expected_violations():
    result = run_validation(
        shapes=str(FIXTURES / "extensive_shapes.ttl"),
        data=str(FIXTURES / "extensive_data.ttl"),
    )

    assert result["conforms"] is False
    # one seeded violation per shape below (12 shapes x 1 bad instance each,
    # except Person-email and Shipment-weight which have two each)
    assert result["violation_count"] == 12

    for needle in [
        "person2",
        "person3",
        "emp4",
        "prodB",
        "prodC",
        "order2",
        "order3",
        "vehicle2",
        "warehouseWest",
        "addr2",
        "shipment2",
        "shipment3",
    ]:
        assert needle in result["results_text"]


def test_extensive_dataset_conforms_once_bad_instances_removed():
    data = Graph()
    data.parse(FIXTURES / "extensive_data.ttl")

    from rdflib import URIRef

    bad_subjects = [
        "person2",
        "person3",
        "emp4",
        "prodB",
        "prodC",
        "order2",
        "order3",
        "vehicle2",
        "warehouseWest",
        "addr2",
        "shipment2",
        "shipment3",
    ]
    for local_name in bad_subjects:
        subject = URIRef(f"{NS}{local_name}")
        for triple in list(data.triples((subject, None, None))):
            data.remove(triple)
        # also drop any dangling references to the removed subject
        for triple in list(data.triples((None, None, subject))):
            data.remove(triple)

    result = run_validation(shapes=str(FIXTURES / "extensive_shapes.ttl"), data=data)

    assert result["conforms"] is True
    assert result["violation_count"] == 0
