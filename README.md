# shacl-nl

Generate and validate SHACL shapes for RDF knowledge graphs from natural language.
Model-agnostic (Anthropic, OpenAI, or your own provider), with a closed
validation feedback loop and a built-in MCP server so agents can call it directly.

See `PROBLEM_BRIEF.md` for the research context and a breakdown of why existing
tools don't cover this use case.

## Why this isn't just a prompt wrapper

1. **Grounded, not blind.** Before generating, `shacl_nl.grounding` retrieves
   the actual classes/properties/ranges from your ontology (via SPARQL) and
   feeds that into the prompt. The LLM is instructed to only use terms that
   exist in your schema.
2. **Closed validation loop.** Every generated shape is parsed with `rdflib`.
   Parse failures are fed back to the model automatically (bounded retries)
   instead of surfacing broken Turtle to you.
3. **Model-agnostic.** `shacl_nl.llm.LLMProvider` is a small interface;
   swap Anthropic/OpenAI/your own model via one factory call.
4. **MCP-native.** `generate_shacl_shape` and `validate_graph` are exposed as
   MCP tools out of the box — any MCP client (Claude Desktop, Claude Code,
   your own agent) can call them directly.

## Install

```bash
pip install -e ".[anthropic]"   # or .[openai], or both
```

## Quickstart (CLI)

```bash
export ANTHROPIC_API_KEY=sk-...

shacl-nl generate \
    "every Shipment must have a positive weight" \
    --ontology tests/fixtures/sample_ontology.ttl \
    --target-class http://example.org/ns#Shipment \
    --output shipment_weight.ttl

shacl-nl validate \
    --shapes shipment_weight.ttl \
    --data tests/fixtures/sample_data.ttl
```

## Quickstart (Python)

```python
from rdflib import Graph
from shacl_nl import generate_shape, run_validation, get_llm_provider
from shacl_nl.grounding import extract_ontology_context

graph = Graph()
graph.parse("tests/fixtures/sample_ontology.ttl")

context = extract_ontology_context(graph, target_class="http://example.org/ns#Shipment")
llm = get_llm_provider("anthropic")  # or "openai"

ttl, parsed = generate_shape("every Shipment must have a positive weight", context, llm)
print(ttl)

result = run_validation(shapes=parsed, data="tests/fixtures/sample_data.ttl")
print(result["conforms"], result["results_text"])
```

## Run as an MCP server

```bash
shacl-nl serve-mcp
# or: python -m shacl_nl.mcp_server
```

Point your MCP client at this command over stdio. Example Claude Desktop config entry:

```json
{
  "mcpServers": {
    "shacl-nl": {
      "command": "shacl-nl",
      "args": ["serve-mcp"],
      "env": { "ANTHROPIC_API_KEY": "sk-...", "SHACL_NL_PROVIDER": "anthropic" }
    }
  }
}
```

This exposes two tools to the connected agent:

- `generate_shacl_shape(constraint, ontology_path, target_class=None, ...)` -> Turtle string
- `validate_graph(shapes_path, data_path, inference="none")` -> conformance report dict

## Testing without an API key

`shacl_nl.llm.EchoProvider` returns a fixed or callback-generated response with
no network calls, so you can exercise the full grounding -> generate -> validate
pipeline offline. See `tests/test_basic.py` for examples, including a test that
verifies the retry-on-parse-error loop.

```bash
pip install -e ".[dev]"
pytest tests/
```

## Package layout

```
shacl_nl/
  llm.py          # pluggable LLM provider interface (Anthropic, OpenAI, Echo)
  grounding.py     # SPARQL-based ontology context retrieval
  generate.py       # NL -> SHACL generation with parse-error retry loop
  validate.py        # pySHACL wrapper
  cli.py               # typer CLI (generate / validate / serve-mcp)
  mcp_server.py         # FastMCP server exposing the two tools
tests/
  fixtures/               # sample ontology + data for offline testing
  test_basic.py            # smoke tests using EchoProvider
```

## Known limitations (be upfront about these)

- Grounding retrieval is SPARQL/keyword-based, not embedding-based — fine for
  small-to-medium ontologies, but a large ontology will need `target_class`
  scoping or an upgrade to vector retrieval to keep prompts small and precise.
- The generation loop retries on **syntax** errors (unparseable Turtle) but
  does not yet retry on **semantic** mismatches (e.g. a shape that parses
  fine but doesn't actually express the intended constraint) — validating
  that requires either a human check or a second LLM pass comparing intent
  to the shape's effect on sample data. Good next milestone.
- No embeddings-based few-shot example retrieval yet — the prompt currently
  ships with one static example. Swapping in a small library of example
  constraint/shape pairs, retrieved by similarity, would likely improve
  accuracy on less common constraint patterns.
