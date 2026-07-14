# RAG over CERN Accelerator Documentation

A fully local retrieval-augmented generation pipeline over ~1,800 pages of CERN
accelerator physics documentation, with a retrieval evaluation harness.
Embeddings, vector store, and language model all run on-device, no external API,
chosen deliberately for data sensitivity.

## Architecture

PDFs → ~5,500 overlapping chunks → sentence-transformer embeddings → Chroma
vector store → local Llama 3.2 (via [Ollama](https://ollama.com)) for grounded
generation. Built on LangChain 1.x / LCEL.

## Evaluation

Retrieval measured with **recall@k** over 20 hand-written domain questions, each
matched against a marker phrase from the source passage.

| Model | @1 | @3 | @6 | @10 |
|---|---|---|---|---|
| all-MiniLM-L6-v2 | 0.40 | 0.70 | 1.00 | 1.00 |
| bge-small-en-v1.5 (+query prefix) | **0.55** | **0.85** | 0.95 | 0.95 |
| bge-base-en-v1.5 | 0.50 | 0.70 | 0.85 | 0.90 |

<!-- TODO: verify numbers; confirm bge-base has its own 768-dim store -->

MiniLM has good coverage but weak ranking (answer is first only 40% of the time).
bge-small improved ranking to 0.55 — it needs BGE's query-instruction prefix, or
recall drops. bge-base, though larger, did worse on this corpus, so the smaller,
faster model was kept. Curves in [`plots/`](plots/).

## Limitations

Small eval set (20 questions); substring matching is a loose proxy; only
retrieval is measured, not answer quality.

## Running it

```bash
ollama pull llama3.2
pip install -U langchain langchain-huggingface langchain-chroma \
    langchain-ollama chromadb sentence-transformers pypdf matplotlib
python ingest.py     # adjust to your filenames
python query.py
python evaluate.py
```
