# SkinAI: Skin Lesion Classifier + RAG

A CS 175 (UC Irvine) team project. A user uploads a smartphone photo of a skin lesion and answers a few questions about symptoms. A multimodal classifier predicts one of six diagnoses, a retrieval-augmented generation (RAG) pipeline pulls matching medical knowledge, and Claude writes an educational report with cited sources.

> Educational project, not a medical device. Always see a dermatologist.

## How it works

```
photo + symptoms ──> SpatialVisionFusion classifier ──> predicted diagnosis
                                                            │
symptoms + predicted diagnosis ──> retriever (Pinecone) ──> top-5 knowledge chunks
                                                            │
                                   Claude API ──> cited patient report
```

- **Classifier:** SpatialVisionFusion, a ResNet-50 + ViT cross-attention model fused with 22 patient-metadata features, trained on [PAD-UFES-20](https://www.kaggle.com/datasets/mahdavi1202/skin-cancer) (2,298 lesions, 6 classes, patient-level split). **76.1% test accuracy.**
- **Knowledge base:** Wikipedia articles on the six conditions, chunked into 91 passages and embedded with `all-mpnet-base-v2` in Pinecone (`Project/data/rag_data_load.py`, `Project/data/indexer.py`).
- **Retriever:** builds a query from the symptoms **and the classifier's prediction**, then returns the top 5 chunks (`Project/src/retriever.py`).
- **Generator:** Claude writes a structured report that cites the retrieved sources (`Project/src/generator.py`).

## Retrieval evaluation

`Project/eval/retrieval_eval.py` measures whether retrieval brings back knowledge about the right disease.

- **Test set:** the 356 lesions in the held-out test split (patient-level, seed 42).
- **Relevance:** a chunk counts as relevant if it describes the lesion's true diagnosis.
- **Metrics:** Precision@5 (how many of the 5 chunks are relevant), Hit@1 (is the top chunk relevant), MRR@5.
- **Retrievers compared:**
  - `dense` (mpnet cosine)
  - `bm25`
  - `hybrid` (reciprocal rank fusion of dense + BM25)
  - `hybrid_rerank` (hybrid top 20, re-scored by the `ms-marco-MiniLM` cross-encoder)
  - `dense_medcpt` (dense top 20, re-scored by NIH's biomedical `MedCPT` cross-encoder)
- **Query variants:**
  - symptoms only, which is what the app originally sent
  - symptoms + the classifier's predicted diagnosis
  - symptoms + the true diagnosis, as a ceiling

| Query | Retriever | Precision@5 | Hit@1 | MRR@5 | ms / query |
|---|---|---|---|---|---|
| symptoms only | dense | 0.220 | 0.275 | 0.419 | 16 |
| symptoms only | bm25 | 0.200 | 0.171 | 0.378 | 0.2 |
| symptoms only | hybrid | 0.228 | 0.258 | 0.454 | 15 |
| symptoms only | hybrid_rerank | 0.235 | 0.253 | 0.445 | 203 |
| symptoms only | dense_medcpt | 0.267 | 0.315 | 0.489 | 646 |
| **+ predicted diagnosis** | **dense** | **0.692** | **0.753** | **0.770** | 16 |
| + predicted diagnosis | bm25 | 0.283 | 0.506 | 0.634 | 0.2 |
| + predicted diagnosis | hybrid | 0.581 | 0.537 | 0.657 | 14 |
| + predicted diagnosis | hybrid_rerank | 0.562 | 0.444 | 0.617 | 200 |
| + predicted diagnosis | dense_medcpt | 0.542 | 0.607 | 0.707 | 608 |
| + true diagnosis (ceiling) | dense | 0.839 | 0.930 | 0.956 | 15 |

**Findings**

1. **Symptoms alone rarely retrieve the right disease** (Precision@5 0.22, about chance for 6 classes): symptoms like itching or bleeding are shared across conditions.
2. **Adding the classifier's prediction to the query tripled Precision@5 (0.22 to 0.69)** and raised Hit@1 from 0.28 to 0.75. The app now does this.
3. **Reranking didn't pay off.** The general-domain cross-encoder lowered Hit@1 (0.54 to 0.44) and added about 190 ms per query. The biomedical MedCPT reranker helped symptom-only queries (Hit@1 0.28 to 0.32) but hurt once the diagnosis was in the query, at about 600 ms per query.
4. **BM25 and hybrid underperform here** because each Wikipedia article mentions the other skin conditions often, so keyword matches pull in the wrong disease.
5. **Remaining gap:** the ceiling is Precision@5 0.84, so most of the remaining retrieval error comes from classifier mistakes, not the retriever.

Results are saved to `Project/eval/retrieval_results.json`. To reproduce:

```bash
python -m Project.eval.retrieval_eval
```

The dataset downloads through `kagglehub`. The eval embeds the 91 chunks locally (same model as the Pinecone index), so it needs no API keys.

## Running the app

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt rank_bm25
# .env needs PINECONE_API_KEY and ANTHROPIC_API_KEY
python Project/data/indexer.py        # one-time: embed the knowledge base into Pinecone
python backend/app.py                 # http://127.0.0.1:5000
```

## Team

CS 175, UC Irvine. Noah Takashima built the RAG pipeline (knowledge-base loader, Pinecone indexer, retriever, Claude generator), the inference service, the frontend and the retrieval evaluation. Teammates trained the SpatialVisionFusion model and built the project site and report (`docs/`).
