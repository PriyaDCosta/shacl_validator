from pathlib import Path

from rdflib import Graph

from shacl_nl.generate import generate_shape
from shacl_nl.grounding import extract_ontology_context
from shacl_nl.llm import get_llm_provider
from shacl_nl.validate import run_validation

FIXTURES = Path(__file__).parent / "fixtures"

CANNED_SHAPE = """
@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix ex: <http://example.org/ns#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .

ex:ShipmentWeightShape
    a sh:NodeShape ;
    sh:targetClass ex:Shipment ;
    sh:property [
        sh:path ex:weightKg ;
        sh:datatype xsd:decimal ;
        sh:minExclusive 0 ;
        sh:minCount 1 ;
    ] .
"""


def test_grounding_finds_shipment_class():
    graph = Graph()
    graph.parse(FIXTURES / "sample_ontology.ttl")

    context = extract_ontology_context(graph, target_class="http://example.org/ns#Shipment")

    assert "weightKg" in context
    assert "destination" in context
    assert "email" not in context  # scoped to Shipment, shouldn't leak Person properties


def test_generate_shape_parses_with_echo_provider():
    graph = Graph()
    graph.parse(FIXTURES / "sample_ontology.ttl")
    context = extract_ontology_context(graph, target_class="http://example.org/ns#Shipment")

    llm = get_llm_provider("echo", fixed_response=CANNED_SHAPE)
    ttl, parsed_graph = generate_shape("shipment weight must be positive", context, llm)

    assert len(parsed_graph) > 0
    assert "ShipmentWeightShape" in ttl


def test_generate_shape_retries_on_bad_turtle_then_succeeds():
    attempts = {"n": 0}

    def fn(system, user):
        attempts["n"] += 1
        if attempts["n"] == 1:
            return "this is not valid turtle {{{"
        return CANNED_SHAPE

    llm = get_llm_provider("echo", fn=fn)
    graph = Graph()
    graph.parse(FIXTURES / "sample_ontology.ttl")
    context = extract_ontology_context(graph, target_class="http://example.org/ns#Shipment")

    ttl, parsed_graph = generate_shape("shipment weight must be positive", context, llm, max_retries=3)

    assert attempts["n"] == 2  # failed once, succeeded on retry
    assert len(parsed_graph) > 0


def test_validate_graph_flags_negative_weight_violation():
    # Write the canned shape to disk so we exercise the file-path validate path too.
    shapes_path = FIXTURES / "_generated_shape.ttl"
    shapes_path.write_text(CANNED_SHAPE)

    result = run_validation(str(shapes_path), str(FIXTURES / "sample_data.ttl"))

    assert result["conforms"] is False
    assert result["violation_count"] >= 1
    assert "shipment2" in result["results_text"] or "Shipment" in result["results_text"]

    shapes_path.unlink()


def test_validate_graph_passes_on_conforming_data():
    shapes_path = FIXTURES / "_generated_shape_pass.ttl"
    shapes_path.write_text(CANNED_SHAPE)

    # Only the conforming shipment.
    conforming_data = """
    @prefix ex: <http://example.org/ns#> .
    @prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
    ex:shipment1 a ex:Shipment ; ex:weightKg "12.5"^^xsd:decimal ; ex:destination "Philadelphia" .
    """
    data_path = FIXTURES / "_conforming_data.ttl"
    data_path.write_text(conforming_data)

    result = run_validation(str(shapes_path), str(data_path))

    assert result["conforms"] is True

    shapes_path.unlink()
    data_path.unlink()
