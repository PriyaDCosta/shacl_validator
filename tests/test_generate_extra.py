from pathlib import Path

from shacl_nl.generate import (
    ShaclGenerationError,
    extract_assumptions,
    generate_shape,
    semantic_check,
)
from shacl_nl.llm import get_llm_provider

FIXTURES = Path(__file__).parent / "fixtures"

SHAPE_WITH_ASSUMPTIONS = """
@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix ex: <http://example.org/ns#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .

ex:ShipmentWeightShape a sh:NodeShape ; sh:targetClass ex:Shipment ;
    sh:property [ sh:path ex:weightKg ; sh:datatype xsd:decimal ; sh:minExclusive 0 ] .

# ASSUMPTIONS:
#   - treated "positive" as strictly greater than zero, not zero-or-more
#   - assumed weightKg is always present on Shipment instances
"""

SHAPE_NO_ASSUMPTIONS_BLOCK = """
@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix ex: <http://example.org/ns#> .

ex:ShipmentWeightShape a sh:NodeShape ; sh:targetClass ex:Shipment .
"""

SHAPE_ASSUMPTIONS_NONE = SHAPE_NO_ASSUMPTIONS_BLOCK + "\n# ASSUMPTIONS: none\n"


# ---------------------------------------------------------------------------
# extract_assumptions
# ---------------------------------------------------------------------------


def test_extract_assumptions_parses_bulleted_block():
    assumptions = extract_assumptions(SHAPE_WITH_ASSUMPTIONS)

    assert len(assumptions) == 2
    assert "positive" in assumptions[0]
    assert "weightKg is always present" in assumptions[1]


def test_extract_assumptions_returns_empty_when_no_block_present():
    assert extract_assumptions(SHAPE_NO_ASSUMPTIONS_BLOCK) == []


def test_extract_assumptions_returns_empty_for_explicit_none():
    assert extract_assumptions(SHAPE_ASSUMPTIONS_NONE) == []


# ---------------------------------------------------------------------------
# semantic_check
# ---------------------------------------------------------------------------


def test_semantic_check_parses_matching_verdict():
    llm = get_llm_provider("echo", fixed_response='{"matches": true, "reason": "looks correct"}')
    verdict = semantic_check("every Shipment must have a positive weight", SHAPE_WITH_ASSUMPTIONS, llm)

    assert verdict == {"matches": True, "reason": "looks correct"}


def test_semantic_check_parses_mismatching_verdict():
    llm = get_llm_provider(
        "echo", fixed_response='{"matches": false, "reason": "constrains the wrong property"}'
    )
    verdict = semantic_check("every Shipment must have a positive weight", SHAPE_WITH_ASSUMPTIONS, llm)

    assert verdict["matches"] is False
    assert "wrong property" in verdict["reason"]


def test_semantic_check_falls_back_to_matches_true_on_unparsable_judge_output():
    llm = get_llm_provider("echo", fixed_response="this is not json at all")
    verdict = semantic_check("every Shipment must have a positive weight", SHAPE_WITH_ASSUMPTIONS, llm)

    assert verdict["matches"] is True


def test_semantic_check_includes_dry_run_summary_when_sample_data_given():
    captured = {}

    def judge_fn(system, user):
        captured["user"] = user
        return '{"matches": true, "reason": "ok"}'

    llm = get_llm_provider("echo", fn=judge_fn)
    semantic_check(
        "every Shipment must have a positive weight",
        SHAPE_WITH_ASSUMPTIONS,
        llm,
        sample_data=str(FIXTURES / "sample_data.ttl"),
    )

    assert "conforms=" in captured["user"]


# ---------------------------------------------------------------------------
# generate_shape: semantic retry loop
# ---------------------------------------------------------------------------


def test_generate_shape_retries_on_semantic_mismatch_then_succeeds():
    gen_calls = {"n": 0}

    def gen_fn(system, user):
        gen_calls["n"] += 1
        return SHAPE_NO_ASSUMPTIONS_BLOCK if gen_calls["n"] == 1 else SHAPE_WITH_ASSUMPTIONS

    judge_calls = {"n": 0}

    def judge_fn(system, user):
        judge_calls["n"] += 1
        if judge_calls["n"] == 1:
            return '{"matches": false, "reason": "shape has no property constraint at all"}'
        return '{"matches": true, "reason": "now constrains weightKg correctly"}'

    gen_llm = get_llm_provider("echo", fn=gen_fn)
    judge_llm = get_llm_provider("echo", fn=judge_fn)

    ttl, graph = generate_shape(
        "every Shipment must have a positive weight",
        "# Ontology context\nClass: http://example.org/ns#Shipment\n  - http://example.org/ns#weightKg",
        gen_llm,
        semantic_check_enabled=True,
        max_semantic_retries=2,
        judge=judge_llm,
    )

    assert gen_calls["n"] == 2
    assert judge_calls["n"] == 2
    assert "minExclusive" in ttl
    assert len(graph) > 0


def test_generate_shape_raises_after_exhausting_semantic_retries():
    def gen_fn(system, user):
        return SHAPE_NO_ASSUMPTIONS_BLOCK  # syntactically fine, but "never matches" per judge below

    def judge_fn(system, user):
        return '{"matches": false, "reason": "still wrong"}'

    gen_llm = get_llm_provider("echo", fn=gen_fn)
    judge_llm = get_llm_provider("echo", fn=judge_fn)

    try:
        generate_shape(
            "every Shipment must have a positive weight",
            "# Ontology context",
            gen_llm,
            max_retries=2,
            semantic_check_enabled=True,
            max_semantic_retries=2,
            judge=judge_llm,
        )
        raise AssertionError("expected ShaclGenerationError")
    except ShaclGenerationError as e:
        assert "still wrong" in str(e)


def test_generate_shape_semantic_check_disabled_by_default_ignores_bad_judge():
    # semantic_check_enabled defaults to False, so a judge that would always
    # reject must never even be consulted.
    def judge_fn(system, user):
        raise AssertionError("judge should not be called when semantic_check_enabled=False")

    llm = get_llm_provider("echo", fixed_response=SHAPE_WITH_ASSUMPTIONS)
    judge_llm = get_llm_provider("echo", fn=judge_fn)

    ttl, graph = generate_shape(
        "every Shipment must have a positive weight",
        "# Ontology context",
        llm,
        judge=judge_llm,
    )

    assert len(graph) > 0


# ---------------------------------------------------------------------------
# generate_shape: few-shot example retrieval is wired in
# ---------------------------------------------------------------------------


def test_generate_shape_prompt_includes_retrieved_example():
    captured = {}

    def fn(system, user):
        captured["user"] = user
        return SHAPE_WITH_ASSUMPTIONS

    llm = get_llm_provider("echo", fn=fn)
    generate_shape(
        "every Shipment must have a positive weight",
        "# Ontology context\nClass: http://example.org/ns#Shipment\n  - http://example.org/ns#weightKg",
        llm,
        num_examples=1,
    )

    # the retrieved few-shot example for this constraint should be the
    # canonical shipment-weight example from examples.EXAMPLE_LIBRARY
    assert "ShipmentWeightShape" in captured["user"]
    assert 'Constraint: "every Shipment must have a positive weight"' in captured["user"]
