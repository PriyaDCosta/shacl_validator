# shacl-nl

[![tests](https://github.com/PriyaDCosta/shacl_validator/actions/workflows/tests.yml/badge.svg)](https://github.com/PriyaDCosta/shacl_validator/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Generate and validate SHACL shapes for RDF knowledge graphs from natural language.
Model-agnostic (Anthropic, OpenAI, or your own provider), with a closed
validation feedback loop and a built-in MCP server so agents can call it directly.

See `PROBLEM_BRIEF.md` for the research context and a breakdown of why existing
tools don't cover this use case, and `CHANGELOG.md` for release history.

## Why this isn't just a prompt wrapper

1. **Grounded, not blind.** Before generating, `shacl_nl.grounding` retrieves
   the actual classes/properties/ranges from your ontology (via SPARQL) and
   feeds that into the prompt. The LLM is instructed to only use terms that
   exist in your schema. On ontologies too large to dump wholesale, rows are
   additionally ranked by embedding similarity to the constraint and
   truncated — see "Scoping large ontologies" below.
2. **Closed validation loop, on two axes.** Every generated shape is parsed
   with `rdflib`; parse failures are fed back to the model automatically
   (bounded retries). Optionally, a second axis closes the *semantic* gap
   too: a judge pass checks whether the shape's effect actually matches the
   constraint's intent (dry-run against sample data if you provide it) and
   retries if not — see "Semantic verification" below.
3. **Model-agnostic.** `shacl_nl.llm.LLMProvider` is a small interface;
   swap Anthropic/OpenAI/your own model via one factory call. The same
   pattern applies to embeddings (`shacl_nl.embeddings.EmbeddingProvider`),
   with a dependency-free default so retrieval works with no API key.
4. **MCP-native.** `generate_shacl_shape`, `validate_graph`,
   `explain_validation`, and `lint_shapes` are exposed as MCP tools out of
   the box — any MCP client (Claude Desktop, Claude Code, your own agent)
   can call them directly.

## Install

**Requirements:** Python >= 3.10. Check your version with `python3 --version`;
on macOS without a package manager, grab an installer from
[python.org/downloads](https://www.python.org/downloads/).

```bash
# from the repo root
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install --upgrade pip
pip install -e ".[anthropic]"    # or .[openai], or both, e.g. ".[anthropic,openai]"
```

Add the `dev` extra as well if you want to run the test suite or notebook:

```bash
pip install -e ".[anthropic,dev]"
pytest tests/
```

No API key is required to install or to run the test suite — `shacl_nl.llm.EchoProvider`
covers the LLM step offline (see "Testing without an API key" below). You only need
`ANTHROPIC_API_KEY` / `OPENAI_API_KEY` set when actually calling `generate_shape` against
a real model.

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

# plain-English explanation of a validation report
shacl-nl explain \
    --shapes shipment_weight.ttl \
    --data tests/fixtures/sample_data.ttl \
    --constraint "every Shipment must have a positive weight"

# check a shapes file for terms that don't exist in the ontology (no LLM call)
shacl-nl lint \
    --shapes shipment_weight.ttl \
    --ontology tests/fixtures/sample_ontology.ttl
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

## Scoping large ontologies

`extract_ontology_context` normally dumps every class/property row it
retrieves (up to `max_rows`), which gets unwieldy past a small-to-medium
ontology. Pass the constraint text and it ranks rows by embedding similarity
and keeps only the top `top_k` (default 20), so a big ontology stays scoped
without hand-picking `target_class`:

```python
context = extract_ontology_context(
    graph,
    constraint="a Product's price in USD must be a positive number",
    top_k=10,
)
```

The default embedder (`shacl_nl.embeddings.HashingEmbeddingProvider`) is a
dependency-free bag-of-words hash — no API key, works offline, good enough
for lexical relevance ranking. Pass `embedder=get_embedding_provider("openai")`
for real semantic similarity instead.

## Few-shot example retrieval

Every `generate_shape` call automatically retrieves the `num_examples`
(default 2) most relevant worked examples from `shacl_nl.examples.EXAMPLE_LIBRARY`
— covering cardinality, positive/non-negative numerics, regex patterns,
enums (`sh:in`), object-property ranges (`sh:class`), `sh:or`, numeric
ranges, and closed shapes — ranked by similarity to your constraint, instead
of always showing the model the same one static example regardless of what
it's being asked to generate.

## Semantic verification

Syntax retries catch broken Turtle, but a shape can parse perfectly and
still enforce the wrong thing (`sh:minInclusive 0` instead of
`sh:minExclusive 0` for "positive", say). Turn on `--semantic-check` /
`semantic_check_enabled=True` to add a second, bounded retry axis: a judge
pass compares the shape's effect against the constraint's stated intent, and
`generate_shape` retries (up to `max_semantic_retries`) if they disagree.
Pass `sample_data` (a file path or `Graph`) to ground the judgment in an
actual pySHACL dry-run instead of the judge just reading the Turtle:

```python
ttl, graph = generate_shape(
    "every Shipment must have a positive weight",
    context,
    llm,
    semantic_check_enabled=True,
    sample_data="tests/fixtures/sample_data.ttl",
)
```

You can also call the judge directly: `shacl_nl.generate.semantic_check(constraint, ttl, llm, sample_data=...)`
returns `{"matches": bool, "reason": str}`.

## Assumptions

The system prompt asks the model to append a `# ASSUMPTIONS:` Turtle
comment block after the shape, listing any non-obvious interpretive choices
(ambiguous wording, inclusive-vs-exclusive boundaries, terms it had to
approximate). Comments are ignored by rdflib, so this rides along in the
same Turtle string without affecting parsing — pull it out with:

```python
from shacl_nl import extract_assumptions
extract_assumptions(ttl)  # -> list[str], empty if the model flagged nothing
```

The CLI's `generate` command prints these to stderr automatically after a
successful generation.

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

This exposes four tools to the connected agent:

- `generate_shacl_shape(constraint, ontology_path, target_class=None, semantic_check=False, sample_data_path=None, ...)`
  -> `{"ttl": str, "assumptions": list[str]}`. **Note:** this now returns a dict (previously
  a bare Turtle string) so assumptions can be surfaced without the caller having to
  parse comments out of the Turtle themselves.
- `validate_graph(shapes_path, data_path, inference="none")` -> conformance report dict
- `explain_validation(shapes_path, data_path, constraint=None, ...)` -> plain-English string
- `lint_shapes(shapes_path, ontology_path)` -> list of `{"issue", "term", "shape"}` drift dicts (no LLM call)

## Testing without an API key

`shacl_nl.llm.EchoProvider` returns a fixed or callback-generated response with
no network calls, so you can exercise the full grounding -> generate -> validate
pipeline offline. See `tests/test_basic.py` for examples, including a test that
verifies the retry-on-parse-error loop.

```bash
pip install -e ".[dev]"
pytest tests/
```

`tests/fixtures/extensive_*.ttl` is a larger, multi-class ontology/data/shapes
set (9 classes, ~30 properties, 12 seeded constraint violations) exercised by
`tests/test_extensive.py` — useful as a bigger example than the minimal
`sample_*.ttl` fixtures if you want to see grounding/generation/validation
behavior at more realistic scale.

## Interactive notebook

`tests/test_shacl_nl.ipynb` is a runnable, self-checking tour of every
feature in the package — embeddings, all four grounding modes, few-shot
retrieval, generation (basic, syntax retry, semantic-check retry,
assumptions, failure mode), validation, explanation, lint, custom provider
registration, the CLI (via subprocess), and the MCP tools (called directly,
no server needed) — one section per feature, each ending in `assert`
statements so the notebook fails loudly if a change ever breaks behavior.
Runs entirely offline via `EchoProvider`, no API key needed.

```bash
pip install -e ".[dev,notebook]"
cd tests
jupyter notebook test_shacl_nl.ipynb
```

## Package layout

```
shacl_nl/
  llm.py          # pluggable LLM provider interface (Anthropic, OpenAI, Echo)
  embeddings.py    # pluggable embedding provider (dependency-free Hashing default, OpenAI)
  grounding.py      # SPARQL-based ontology context retrieval + embedding-based scoping
  examples.py        # few-shot example library + similarity retrieval
  generate.py          # NL -> SHACL generation: syntax + semantic retry loops, assumptions
  validate.py            # pySHACL wrapper
  explain.py               # SHACL validation report -> plain-English explanation
  lint.py                   # shapes-vs-ontology drift checker (no LLM call)
  cli.py                     # typer CLI (generate / validate / explain / lint / serve-mcp)
  mcp_server.py                # FastMCP server exposing four tools
tests/
  fixtures/               # sample + extensive ontology/data/shapes for offline testing
  test_basic.py            # smoke tests using EchoProvider
  test_extensive.py         # larger multi-class ontology/data/shapes tests
  test_embeddings.py         # HashingEmbeddingProvider + ranking
  test_examples.py            # few-shot library + retrieval
  test_generate_extra.py       # semantic retry loop, assumptions extraction
  test_explain.py               # validation -> plain English
  test_lint.py                   # drift detection
  test_shacl_nl.ipynb              # interactive walkthrough notebook
```

## Current Limitations

- The default `HashingEmbeddingProvider` (used for both large-ontology
  scoping and few-shot retrieval) is a lexical bag-of-words hash, not a real
  semantic embedding model — good enough for ranking ontology property names
  and short constraint sentences, but it won't catch synonyms it has no
  token overlap with (e.g. "must be settled" vs "paid"). Swap in
  `get_embedding_provider("openai")` for real semantic retrieval on prompts
  where that matters.
- Semantic verification (`semantic_check_enabled=True`) is itself an LLM
  judgment call, not a formal proof — it catches the kinds of mismatches an
  attentive reviewer would (wrong boundary, wrong property, wrong
  cardinality), but isn't a substitute for reviewing generated shapes,
  especially without `sample_data` to ground the check in an actual dry-run.
- `lint.py` only checks simple (single-IRI) `sh:path` values; complex
  property paths (`sh:path` as a sequence/alternative/inverse blank-node
  list) are skipped rather than checked.
- No caching layer for grounding/embedding calls yet — an MCP server
  fielding many calls against the same large ontology recomputes context
  (and, with a real embedding provider, re-embeds it) on every call.

## Development

```bash
pip install -e ".[dev]"
pytest tests/     # test suite
ruff check .       # lint (also runs in CI on every push/PR, across Python 3.10-3.12)
```

`shacl_nl` ships a `py.typed` marker, so it's type-checkable by mypy/pyright
from a downstream project.

## License

[MIT](LICENSE)
