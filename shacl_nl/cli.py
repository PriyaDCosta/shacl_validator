from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer
from rdflib import Graph

from .generate import generate_shape
from .grounding import extract_ontology_context
from .llm import get_llm_provider
from .validate import run_validation

app = typer.Typer(help="Generate and validate SHACL shapes from natural language.")


@app.command()
def generate(
    constraint: str = typer.Argument(..., help='Natural language constraint, e.g. "every Person must have one email"'),
    ontology: Path = typer.Option(..., "--ontology", "-o", help="Path to ontology/RDF file to ground generation in."),
    output: Optional[Path] = typer.Option(None, "--output", help="Where to write the generated .ttl shape (prints to stdout if omitted)."),
    target_class: Optional[str] = typer.Option(None, "--target-class", help="Full IRI of the class this constraint targets, to narrow context retrieval."),
    provider: str = typer.Option("anthropic", "--provider", help="LLM provider: anthropic, openai, or echo."),
    model: Optional[str] = typer.Option(None, "--model", help="Model name override."),
):
    """Generate a SHACL shape from a natural language constraint."""
    graph = Graph()
    graph.parse(ontology)

    context = extract_ontology_context(graph, target_class=target_class)
    llm = get_llm_provider(provider, model=model)

    ttl, _ = generate_shape(constraint, context, llm)

    if output:
        output.write_text(ttl)
        typer.echo(f"Wrote shape to {output}")
    else:
        typer.echo(ttl)


@app.command()
def validate(
    shapes: Path = typer.Option(..., "--shapes", "-s", help="Path to SHACL shapes file."),
    data: Path = typer.Option(..., "--data", "-d", help="Path to RDF data graph to validate."),
    inference: str = typer.Option("none", "--inference", help="pySHACL inference mode: none, rdfs, owlrl, both."),
):
    """Validate an RDF data graph against a SHACL shapes file."""
    result = run_validation(str(shapes), str(data), inference=inference)

    status = "PASS" if result["conforms"] else "FAIL"
    typer.echo(f"[{status}] conforms={result['conforms']}")
    typer.echo(result["results_text"])

    if not result["conforms"]:
        raise typer.Exit(code=1)


@app.command()
def serve_mcp():
    """Start the MCP server exposing generate_shacl_shape and validate_graph as tools."""
    from .mcp_server import mcp

    mcp.run()


if __name__ == "__main__":
    app()
