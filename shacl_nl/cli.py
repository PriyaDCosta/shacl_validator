from __future__ import annotations

from pathlib import Path

import typer
from rdflib import Graph

from .explain import explain_validation_result
from .generate import extract_assumptions, generate_shape
from .grounding import extract_ontology_context
from .lint import format_lint_issues, lint_shapes
from .llm import get_llm_provider
from .validate import run_validation

app = typer.Typer(help="Generate and validate SHACL shapes from natural language.")


@app.command()
def generate(
    constraint: str = typer.Argument(..., help='Natural language constraint, e.g. "every Person must have one email"'),
    ontology: Path = typer.Option(..., "--ontology", "-o", help="Path to ontology/RDF file to ground generation in."),
    output: Path | None = typer.Option(None, "--output", help="Where to write the generated .ttl shape (prints to stdout if omitted)."),
    target_class: str | None = typer.Option(None, "--target-class", help="Full IRI of the class this constraint targets, to narrow context retrieval."),
    provider: str = typer.Option("anthropic", "--provider", help="LLM provider: anthropic, openai, or echo."),
    model: str | None = typer.Option(None, "--model", help="Model name override."),
    num_examples: int = typer.Option(2, "--num-examples", help="Few-shot examples to retrieve per prompt, ranked by similarity to the constraint."),
    top_k: int = typer.Option(20, "--top-k", help="Max ontology rows to keep after embedding-based relevance ranking against the constraint."),
    semantic_check: bool = typer.Option(
        False,
        "--semantic-check",
        help="Extra LLM pass verifying the generated shape's effect matches the constraint's intent; retries (bounded) if not.",
    ),
    sample_data: Path | None = typer.Option(
        None, "--sample-data", help="Data file to dry-run each candidate shape against during --semantic-check."
    ),
):
    """Generate a SHACL shape from a natural language constraint."""
    graph = Graph()
    graph.parse(ontology)

    context = extract_ontology_context(graph, target_class=target_class, constraint=constraint, top_k=top_k)
    llm = get_llm_provider(provider, model=model)

    ttl, _ = generate_shape(
        constraint,
        context,
        llm,
        num_examples=num_examples,
        semantic_check_enabled=semantic_check,
        sample_data=str(sample_data) if sample_data else None,
    )

    if output:
        output.write_text(ttl)
        typer.echo(f"Wrote shape to {output}")
    else:
        typer.echo(ttl)

    assumptions = extract_assumptions(ttl)
    if assumptions:
        typer.echo("\nAssumptions the model made:", err=True)
        for assumption in assumptions:
            typer.echo(f"  - {assumption}", err=True)


@app.command()
def validate(
    shapes: Path = typer.Option(..., "--shapes", "-s", help="Path to SHACL shapes file."),
    data: Path = typer.Option(..., "--data", "-d", help="Path to RDF data graph to validate."),
    inference: str = typer.Option("none", "--inference", help="pySHACL inference option: none, rdfs, owlrl, both."),
):
    """Validate an RDF data graph against a SHACL shapes file."""
    result = run_validation(str(shapes), str(data), inference=inference)

    status = "PASS" if result["conforms"] else "FAIL"
    typer.echo(f"[{status}] conforms={result['conforms']}")
    typer.echo(result["results_text"])

    if not result["conforms"]:
        raise typer.Exit(code=1)


@app.command()
def explain(
    shapes: Path = typer.Option(..., "--shapes", "-s", help="Path to SHACL shapes file."),
    data: Path = typer.Option(..., "--data", "-d", help="Path to RDF data graph to validate."),
    constraint: str | None = typer.Option(None, "--constraint", help="Original NL constraint, given as context to the explanation."),
    provider: str = typer.Option("anthropic", "--provider", help="LLM provider: anthropic, openai, or echo."),
    model: str | None = typer.Option(None, "--model", help="Model name override."),
    inference: str = typer.Option("none", "--inference", help="pySHACL inference option: none, rdfs, owlrl, both."),
):
    """Validate a data graph, then explain the result in plain English (no SHACL jargon)."""
    result = run_validation(str(shapes), str(data), inference=inference)
    llm = get_llm_provider(provider, model=model)
    typer.echo(explain_validation_result(result, llm, constraint=constraint))


@app.command()
def lint(
    shapes: Path = typer.Option(..., "--shapes", "-s", help="Path to SHACL shapes file to check."),
    ontology: Path = typer.Option(..., "--ontology", "-o", help="Path to the ontology the shapes should be grounded in."),
):
    """Flag sh:targetClass / sh:class / sh:path terms in a shapes file that don't exist in the ontology."""
    shapes_graph = Graph()
    shapes_graph.parse(shapes)
    ontology_graph = Graph()
    ontology_graph.parse(ontology)

    issues = lint_shapes(shapes_graph, ontology_graph)
    typer.echo(format_lint_issues(issues))

    if issues:
        raise typer.Exit(code=1)


@app.command()
def serve_mcp():
    """Start the MCP server exposing generate_shacl_shape and validate_graph as tools."""
    from .mcp_server import mcp

    mcp.run()


if __name__ == "__main__":
    app()
