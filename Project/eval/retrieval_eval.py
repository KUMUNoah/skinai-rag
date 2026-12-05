"""
Retrieval evaluation for the SkinAI RAG pipeline.

For every lesion in the held-out test split (patient-level split, seed 42), we build
the same retrieval query the app builds, retrieve 5 knowledge chunks, and count a
chunk as relevant when it describes the lesion's ground-truth diagnosis.

Compared:
  - retriever:  dense / bm25 / hybrid (RRF) / hybrid + cross-encoder rerank
  - query:      metadata only (what the app sends today)
                metadata + CNN top-1 prediction (SpatialVisionFusion)
                metadata + true label (upper bound)

Metrics: Precision@5, Hit@1, MRR@5.

Run:  python -m Project.eval.retrieval_eval
"""

import json
import os
import sys
import time

import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.append(ROOT)

from Project.data.dataloader import get_dataloaders  # noqa: E402
from Project.src.hybrid_retriever import METHODS, HybridRetriever  # noqa: E402
from Project.src.model import SpatialVisionFusion  # noqa: E402
from Project.src.retriever import query_builder  # noqa: E402

DATA_ROOT = os.path.expanduser("~/.cache/kagglehub/datasets/mahdavi1202/skin-cancer/versions/1")
CHECKPOINT = os.path.join(ROOT, "models", "SpatialVisionFusion_experiment_1", "best_model.pt")
RESULTS_PATH = os.path.join(os.path.dirname(__file__), "retrieval_results.json")
TOP_K = 5

CLASS_NAMES = ["ACK", "BCC", "MEL", "NEV", "SCC", "SEK"]
BINARY_FIELDS = ["itch", "bleed", "grew", "hurt", "changed", "elevation", "skin_cancer_history"]


def row_to_metadata(row: pd.Series) -> dict:
    meta = {f: int(str(row[f]).upper() == "TRUE") for f in BINARY_FIELDS}
    if pd.notna(row["age"]):
        meta["age"] = int(row["age"])
    if pd.notna(row["fitspatrick"]):
        meta["fitspatrick"] = int(row["fitspatrick"])
    return meta


def cnn_predictions(test_ds) -> list:
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = SpatialVisionFusion().to(device)
    model.load_state_dict(torch.load(CHECKPOINT, map_location=device)["model_state_dict"])
    model.eval()

    preds = []
    with torch.no_grad():
        for batch in DataLoader(test_ds, batch_size=32, shuffle=False):
            logits = model(batch["image"].to(device), batch["metadata"].to(device))
            preds.extend(CLASS_NAMES[i] for i in logits.argmax(dim=1).tolist())
    return preds


def score(ranked_diseases: list, truth: str) -> dict:
    top = ranked_diseases[:TOP_K]
    rel = [d == truth for d in top]
    first = next((i for i, r in enumerate(rel) if r), None)
    return {
        "precision@5": sum(rel) / TOP_K,
        "hit@1": float(rel[0]),
        "mrr@5": 0.0 if first is None else 1.0 / (first + 1),
    }


def main():
    _, _, test_loader = get_dataloaders(DATA_ROOT, num_workers=0, augment=False)
    test_ds = test_loader.dataset
    df = test_ds.df

    print(f"[eval] {len(df)} test lesions; running CNN...")
    preds = cnn_predictions(test_ds)
    truths = df["diagnostic"].tolist()
    cnn_acc = sum(p == t for p, t in zip(preds, truths)) / len(truths)
    print(f"[eval] CNN top-1 accuracy on test split: {cnn_acc:.3f}")

    retriever = HybridRetriever()
    # Queries come from the app's own query_builder, so the eval measures what the app sends
    query_modes = {
        "metadata_only": lambda meta, i: query_builder(meta, ""),
        "metadata+cnn_label": lambda meta, i: query_builder(meta, "", preds[i]),
        "metadata+true_label": lambda meta, i: query_builder(meta, "", truths[i]),
    }

    results = {"n_test": len(df), "cnn_accuracy": cnn_acc, "runs": []}
    for mode, make_query in query_modes.items():
        for method in METHODS:
            totals = {"precision@5": 0.0, "hit@1": 0.0, "mrr@5": 0.0}
            start = time.perf_counter()
            for i, (_, row) in enumerate(df.iterrows()):
                query = make_query(row_to_metadata(row), i)
                ranked = retriever.rank(query, method)[:TOP_K]
                diseases = [retriever.chunks[j]["disease"] for j in ranked]
                for k, v in score(diseases, truths[i]).items():
                    totals[k] += v
            ms = 1000 * (time.perf_counter() - start) / len(df)
            run = {"query": mode, "method": method, "ms_per_query": round(ms, 1)}
            run.update({k: round(v / len(df), 3) for k, v in totals.items()})
            results["runs"].append(run)
            print(run)

    with open(RESULTS_PATH, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[eval] wrote {RESULTS_PATH}")


if __name__ == "__main__":
    main()
