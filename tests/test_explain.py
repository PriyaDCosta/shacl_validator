from pathlib import Path

from shacl_nl.explain import explain_validation_result
from shacl_nl.llm import get_llm_provider
from shacl_nl.validate import run_validation

FIXTURES = Path(__file__).parent / "fixtures"


def test_explain_conforming_result_uses_short_confirmation_prompt():
    result = run_validation(
        shapes=str(FIXTURES / "extensive_shapes.ttl"),
        data=str(FIXTURES / "extensive_data.ttl"),
    )
    assert result["conforms"] is False  # sanity: extensive fixtures have seeded violations

    conforming_result = {"conforms": True, "results_text": "", "violation_count": 0}

    captured = {}

    def fn(system, user):
        captured["user"] = user
        return "Everything looks good, no issues found."

    llm = get_llm_provider("echo", fn=fn)
    explanation = explain_validation_result(conforming_result, llm, constraint="Shipments must have positive weight")

    assert explanation == "Everything looks good, no issues found."
    assert "conforms" in captured["user"].lower()
    assert "Shipments must have positive weight" in captured["user"]


def test_explain_violation_result_includes_report_and_constraint_in_prompt():
    result = run_validation(
        shapes=str(FIXTURES / "extensive_shapes.ttl"),
        data=str(FIXTURES / "extensive_data.ttl"),
    )

    captured = {}

    def fn(system, user):
        captured["user"] = user
        return "person2 has two email addresses but should only have one."

    llm = get_llm_provider("echo", fn=fn)
    explanation = explain_validation_result(result, llm, constraint="every Person must have exactly one email")

    assert "person2" in explanation
    assert "every Person must have exactly one email" in captured["user"]
    assert "person2" in captured["user"]  # the raw results_text made it into the prompt


def test_explain_system_prompt_forbids_shacl_jargon():
    from shacl_nl.explain import EXPLAIN_SYSTEM_PROMPT

    assert "jargon" in EXPLAIN_SYSTEM_PROMPT.lower()
