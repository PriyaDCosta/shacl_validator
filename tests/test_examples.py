from rdflib import Graph

from shacl_nl.examples import EXAMPLE_LIBRARY, format_examples, retrieve_examples


def test_every_library_example_is_valid_turtle():
    assert len(EXAMPLE_LIBRARY) >= 5
    for example in EXAMPLE_LIBRARY:
        graph = Graph()
        graph.parse(data=example["shape"], format="turtle")
        assert len(graph) > 0, example["constraint"]


def test_retrieve_examples_returns_k_items_most_relevant_first():
    results = retrieve_examples("a Product's price must always be greater than zero", k=2)

    assert len(results) == 2
    assert any("stock" in r["constraint"].lower() or "positive" in r["constraint"].lower() for r in results)


def test_retrieve_examples_respects_k():
    assert len(retrieve_examples("anything at all", k=1)) == 1
    assert len(retrieve_examples("anything at all", k=4)) == 4


def test_format_examples_produces_expected_prompt_structure():
    examples = retrieve_examples("every Person must have exactly one email address", k=1)
    text = format_examples(examples)

    assert text.startswith("Example.")
    assert "Constraint:" in text
    assert "Ontology context:" in text
    assert "Output:" in text
    assert examples[0]["shape"] in text
