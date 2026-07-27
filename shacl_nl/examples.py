"""
Few-shot example library for shape generation.

`generate.py` originally shipped one static example in every prompt,
regardless of what the constraint actually asked for -- fine for a cardinality
constraint, useless as a pattern to imitate for e.g. an enumerated-values
constraint. This module holds a small library of (constraint, ontology
context, shape) triples spanning common SHACL patterns, and retrieves the
`k` most relevant ones per request via `embeddings.rank_by_similarity`, so
the prompt's worked example actually resembles the constraint being asked
for.
"""

from __future__ import annotations

from .embeddings import EmbeddingProvider, rank_by_similarity

EXAMPLE_LIBRARY: list[dict] = [
    {
        "constraint": "Every Person must have exactly one email address.",
        "context": """# Ontology context (schema (rdfs:domain/range))

Class: http://example.org/ns#Person
  - http://example.org/ns#email -> http://www.w3.org/2001/XMLSchema#string""",
        "shape": """@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix ex: <http://example.org/ns#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .

ex:PersonEmailShape
    a sh:NodeShape ;
    sh:targetClass ex:Person ;
    sh:property [
        sh:path ex:email ;
        sh:datatype xsd:string ;
        sh:minCount 1 ;
        sh:maxCount 1 ;
    ] .""",
    },
    {
        "constraint": "Every Shipment must have a positive weight.",
        "context": """# Ontology context (schema (rdfs:domain/range))

Class: http://example.org/ns#Shipment
  - http://example.org/ns#weightKg -> http://www.w3.org/2001/XMLSchema#decimal""",
        "shape": """@prefix sh: <http://www.w3.org/ns/shacl#> .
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
    ] .""",
    },
    {
        "constraint": "A Product's stock quantity must never be negative.",
        "context": """# Ontology context (schema (rdfs:domain/range))

Class: http://example.org/ns#Product
  - http://example.org/ns#stockQuantity -> http://www.w3.org/2001/XMLSchema#integer""",
        "shape": """@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix ex: <http://example.org/ns#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .

ex:ProductStockShape
    a sh:NodeShape ;
    sh:targetClass ex:Product ;
    sh:property [
        sh:path ex:stockQuantity ;
        sh:datatype xsd:integer ;
        sh:minInclusive 0 ;
    ] .""",
    },
    {
        "constraint": "A Person's email must look like a valid email address.",
        "context": """# Ontology context (schema (rdfs:domain/range))

Class: http://example.org/ns#Person
  - http://example.org/ns#email -> http://www.w3.org/2001/XMLSchema#string""",
        "shape": """@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix ex: <http://example.org/ns#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .

ex:PersonEmailFormatShape
    a sh:NodeShape ;
    sh:targetClass ex:Person ;
    sh:property [
        sh:path ex:email ;
        sh:datatype xsd:string ;
        sh:pattern "^[^@\\\\s]+@[^@\\\\s]+\\\\.[^@\\\\s]+$" ;
    ] .""",
    },
    {
        "constraint": "An Order's status must be one of: pending, shipped, delivered, or cancelled.",
        "context": """# Ontology context (schema (rdfs:domain/range))

Class: http://example.org/ns#Order
  - http://example.org/ns#orderStatus -> http://www.w3.org/2001/XMLSchema#string""",
        "shape": """@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix ex: <http://example.org/ns#> .

ex:OrderStatusShape
    a sh:NodeShape ;
    sh:targetClass ex:Order ;
    sh:property [
        sh:path ex:orderStatus ;
        sh:in ( "pending" "shipped" "delivered" "cancelled" ) ;
    ] .""",
    },
    {
        "constraint": "Every Shipment's destination must be an Address, not a plain string.",
        "context": """# Ontology context (schema (rdfs:domain/range))

Class: http://example.org/ns#Shipment
  - http://example.org/ns#destinationAddress -> http://example.org/ns#Address""",
        "shape": """@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix ex: <http://example.org/ns#> .

ex:ShipmentDestinationShape
    a sh:NodeShape ;
    sh:targetClass ex:Shipment ;
    sh:property [
        sh:path ex:destinationAddress ;
        sh:class ex:Address ;
        sh:minCount 1 ;
    ] .""",
    },
    {
        "constraint": "A Payment must be made either by CreditCard or by BankTransfer, not both.",
        "context": """# Ontology context (schema (rdfs:domain/range))

Class: http://example.org/ns#Payment
  - http://example.org/ns#paidBy -> http://example.org/ns#PaymentMethod

Class: http://example.org/ns#CreditCard
Class: http://example.org/ns#BankTransfer""",
        "shape": """@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix ex: <http://example.org/ns#> .

ex:PaymentMethodShape
    a sh:NodeShape ;
    sh:targetClass ex:Payment ;
    sh:property [
        sh:path ex:paidBy ;
        sh:minCount 1 ;
        sh:maxCount 1 ;
        sh:or ( [ sh:class ex:CreditCard ] [ sh:class ex:BankTransfer ] ) ;
    ] .""",
    },
    {
        "constraint": "A Person's age must be between 0 and 130 inclusive.",
        "context": """# Ontology context (schema (rdfs:domain/range))

Class: http://example.org/ns#Person
  - http://example.org/ns#age -> http://www.w3.org/2001/XMLSchema#integer""",
        "shape": """@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix ex: <http://example.org/ns#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .

ex:PersonAgeRangeShape
    a sh:NodeShape ;
    sh:targetClass ex:Person ;
    sh:property [
        sh:path ex:age ;
        sh:datatype xsd:integer ;
        sh:minInclusive 0 ;
        sh:maxInclusive 130 ;
    ] .""",
    },
    {
        "constraint": "A StrictRecord may only ever use the id and label properties, nothing else.",
        "context": """# Ontology context (schema (rdfs:domain/range))

Class: http://example.org/ns#StrictRecord
  - http://example.org/ns#id -> http://www.w3.org/2001/XMLSchema#string
  - http://example.org/ns#label -> http://www.w3.org/2001/XMLSchema#string""",
        "shape": """@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix ex: <http://example.org/ns#> .

ex:StrictRecordShape
    a sh:NodeShape ;
    sh:targetClass ex:StrictRecord ;
    sh:closed true ;
    sh:ignoredProperties ( ex:id ex:label ) .""",
    },
]


def retrieve_examples(
    constraint: str,
    k: int = 2,
    embedder: EmbeddingProvider | None = None,
    library: list[dict] | None = None,
) -> list[dict]:
    """Return the `k` library examples whose `constraint` field is most similar to `constraint`."""
    library = library if library is not None else EXAMPLE_LIBRARY
    ranked = rank_by_similarity(
        constraint, [ex["constraint"] for ex in library], embedder=embedder, k=k
    )
    return [library[i] for i, _score in ranked]


def format_examples(examples: list[dict]) -> str:
    """Render retrieved examples into the same worked-example block generate.py's prompt expects."""
    blocks = []
    for ex in examples:
        blocks.append(
            f'Example.\n\n'
            f'Constraint: "{ex["constraint"]}"\n\n'
            f'Ontology context:\n{ex["context"]}\n\n'
            f'Output:\n{ex["shape"]}'
        )
    return "\n\n".join(blocks)
