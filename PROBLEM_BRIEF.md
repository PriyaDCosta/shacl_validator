# Natural-Language-to-SHACL Generation for RDF Knowledge Graphs
### Problem Brief

## The problem

Organizations that maintain RDF knowledge graphs increasingly rely on **SHACL** (Shapes Constraint Language), the W3C standard for validating graph structure and content. Writing SHACL by hand, however, requires a rare combination of skills: fluency in SHACL/Turtle syntax, deep familiarity with the target ontology's classes and property structure, and the ability to translate informally stated business rules ("every shipment must have a positive weight," "a Person must have exactly one primary email") into formal constraint syntax.

This creates a structural bottleneck. The people who understand the domain rules — data stewards, analysts, compliance owners — are rarely SHACL-fluent. The people who are SHACL-fluent are rarely the domain authority. The result, in practice, is that shape authoring becomes a slow, engineer-mediated translation step rather than something a domain owner can do directly.

## Why this is a live research area, not a solved problem

Recent work confirms both the appeal and the difficulty of closing this gap with LLMs:

- A 2025 study on validating AutomationML models used few-shot LLM prompting to generate SHACL shapes from textual engineering constraints, treating this as a necessary step precisely because such constraints are "typically not available as SHACL shapes, but rather defined in natural language."
- Earlier work (Šenkýř, EOMAS 2019) attempted the same translation using grammar- and pattern-based NLP rather than LLMs, mapping textual documents to SHACL shape candidates — predating the current generation of language models and correspondingly brittle to phrasing variation.
- A 2025 pipeline for fire-safety compliance (FireBIM) combined ontology engineering with spaCy-based dependency parsing to convert regulatory text into SHACL, explicitly motivated by the observation that "manual SHACL shape generation is... time-consuming and error-prone."
- A 2025 benchmark study generating schemas in ShEx (SHACL's sibling shape language) from knowledge graph structure using LLMs found that structured generation of syntactically rich formalisms remains a genuine open challenge for current models, not a solved capability.
- Separately, `xpSHACL` uses retrieval-augmented LLMs to explain *why* a SHACL validation failed in natural language — the inverse of shape generation, but evidence that the broader "SHACL ⇄ natural language" bridge is an active research thread.

The pattern across this literature: every serious attempt is either a narrow domain prototype, evaluated against a single hand-built ontology, or addresses an adjacent problem (explanation, structural generation from OWL, mapping-file conversion) rather than general-purpose, ad hoc natural-language shape authoring.

## Landscape of existing tools, and their limits

| Tool | What it actually does | Why it doesn't solve this problem |
|---|---|---|
| **text2shacl** (citiususc) | LangGraph multi-agent pipeline; generates SHACL from an ontology plus long-form technical documentation via RAG | Built and evaluated only against one domain (EU railway/ERA ontology); takes technical *documents* as input, not ad hoc conversational constraints; requires standing up a RAG index + multi-agent LLM infra; not published as an installable package |
| **AutomationML + SHACL LLM pipeline** | Few-shot prompting to generate SHACL from engineering-standard text | Research prototype tied to one ontology; no closed-loop validation; no released package |
| **Šenkýř (EOMAS 2019)** | Grammar/pattern-based NLP mapping of text to SHACL | Pre-LLM, rule-based, brittle to phrasing; no runnable public tool |
| **FireBIM regulation pipeline** | spaCy dependency parsing + templates, regulation text → SHACL | Domain-locked to fire safety/BIM; template-based, not free-form NL; not general-purpose |
| **LLM-based ShEx schema generation** | Generates ShEx (not SHACL) schemas from KG structure | Different target language; benchmark-stage research, not a shipped tool; authors note structured generation is still unreliable |
| **xpSHACL** | RAG + LLM explanation of *validation violations* | Solves the inverse problem — explaining failures, not authoring shapes |
| **Astrea** (used as a baseline inside text2shacl) | Deterministic SHACL generation from OWL restriction structure | Purely structural, not natural-language driven at all — can't take an English sentence as input |
| **pySHACL** | Production-grade Python SHACL *validator* built on rdflib | Only the "run" half of the workflow — executes shapes against data, doesn't create them |
| **rml2shacl** | Converts RML mapping files to SHACL | Requires you to already have RML mappings, a different formalism entirely |
| **AllegroGraph NL→SPARQL** | Uses SHACL shape descriptions to help generate SPARQL *queries* from NL | Solves NL→query generation, not NL→shape authoring; proprietary, tied to one triplestore |

## The gap

No existing tool is a **general-purpose, model-agnostic, installable Python package** that takes an arbitrary natural-language constraint plus an arbitrary ontology, grounds generation in the real schema to avoid hallucinated predicates, closes the loop with actual SHACL validation, and exposes itself as a callable tool for agentic workflows (MCP). That is the gap this project fills.

## Proposed approach

1. **Ground before generating** — retrieve the relevant classes/properties/ranges from the target ontology via SPARQL before prompting the LLM, rather than generating blind.
2. **Closed-loop validation** — syntactically parse every generated shape (rdflib) and semantically dry-run it with pySHACL against a data sample; feed errors back to the LLM for automatic retry.
3. **Model-agnostic** — a pluggable LLM provider interface so the tool isn't locked to one vendor.
4. **MCP-native** — expose `generate_shacl_shape` and `validate_graph` as MCP tools so any MCP-compatible agent (including Claude) can call them directly as part of a larger workflow.

## References

- [text2shacl](https://github.com/citiususc/text2shacl)
- [Automated Validation of Textual Constraints Against AutomationML via LLMs and SHACL](https://arxiv.org/pdf/2506.10678)
- [xpSHACL: Explainable SHACL Validation using RAG](https://vldb.org/2025/Workshops/VLDB-Workshops-2025/LLM+Graph/LLMGraph-6.pdf)
- [SHACL Shapes Generation from Textual Documents (Šenkýř, 2019)](https://link.springer.com/chapter/10.1007/978-3-030-35646-0_9)
- [Converting Fire Safety Regulations to SHACL Shapes (FireBIM)](https://ceur-ws.org/Vol-3874/paper7.pdf)
- [Schema Generation for Large Knowledge Graphs Using LLMs (ShEx)](https://arxiv.org/html/2506.04512)
- [Leveraging Data Shapes in LLM SPARQL Generation](https://ceur-ws.org/Vol-4094/paper1.pdf)
- [pySHACL](https://pypi.org/project/pyshacl)
- [rml2shacl](https://pypi.org/project/rml2shacl)
- [AllegroGraph NL→SPARQL](https://franz.com/agraph/support/documentation/natural-language-sparql-queries.html)
