# Hybrid RAG with Reranking & Citations

BM25 + TF-IDF dense retrieval, score fusion, reranking, cited extractive answers, and abstention when evidence is weak.

Built by [Om K. Patil](https://github.com/ompatil0007) as part of a six-project
AI Engineer skills series (RAG, Agents, LLMOps, Evals, Fine-tuning, Guardrails).

## Features
- Hybrid BM25 + vector retrieval with tunable fusion weight
- Reranker: term-coverage + exact-phrase bonus
- Every answer sentence carries a `[doc:chunk]` citation
- Abstains instead of hallucinating on weak retrieval
- Offline, dependency-free; swap TF-IDF for a neural encoder in production

## Run
```bash
python3 rag.py                      # demo
python3 -m unittest discover -s tests -v
```

No dependencies, no API keys, works offline. Python 3.10+.

## Honest scope
This is a focused, testable implementation of the core mechanics — not a
hosted product. Production swaps (neural embeddings, LLM planner/generator,
real datasets) are noted in the code where they belong. Any synthetic data or
estimated figures are labelled as such; no performance metrics are invented.

## License
MIT (c) 2026 Om K. Patil
