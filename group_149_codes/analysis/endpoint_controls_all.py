"""Protein-blind controls on every partition, not just the one they were found on.

`analysis/endpoint_controls.py` shows three endpoints failing on DAVIS cold-target s4001: a
predictor that is constant within each drug, and therefore cannot order unseen proteins at all,
nearly matches the trained CNN on pooled concordance and beats it outright on uncensored MSE,
while scoring exactly 0.5 on within-ligand concordance. One partition cannot tell whether that is
a property of the endpoints or an accident of s4001, and the critique is load-bearing for the
project's endpoint hierarchy, so this module repeats it on all four DAVIS and all four KIBA
cold-target partitions plus the DAVIS mutant split.

The reference arm here is the k-mer lookup, whose figures are read from outputs/kmer/, because it
is the only arm measured on all nine partitions. The question each row answers is: how much of
the reference arm's score on this endpoint is reachable without knowing anything about proteins?

Usage:
    uv run python -m analysis.endpoint_controls_all
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from src.data import processed_csv, resolve_split_column
from src.kmer_baseline import pairwise_ci
from src.metrics import concordance_index, mse

DATA = PROJECT / "data" / "processed"
KMER = PROJECT / "outputs" / "kmer"
PARTITIONS = [("davis", "split_cold_target"), ("davis", "split_cold_target_s4002"),
              ("davis", "split_cold_target_s4003"), ("davis", "split_cold_target_s4004"),
              ("kiba", "split_cold_target"), ("kiba", "split_cold_target_s4002"),
              ("kiba", "split_cold_target_s4003"), ("kiba", "split_cold_target_s4004"),
              ("davis", "split_mutant")]


def within_ligand_ci(frame: pd.DataFrame) -> float:
    """Mean concordance inside each drug's own test pairs.

    Args:
        frame: Test pairs carrying ligand_id, score and pred.

    Returns:
        Mean within-drug concordance over drugs whose measured scores vary, or NaN if none do.
    """
    values = []
    for _, group in frame.groupby("ligand_id"):
        if group.score.std(ddof=1) > 0:
            value = pairwise_ci(group.score, group.pred)
            if value is not None:
                values.append(value)
    return float(np.mean(values)) if values else float("nan")


def controls_for(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    """Build the three protein-blind predictors for one partition.

    Args:
        train: Training pairs for the partition.
        test: Test pairs for the partition.

    Returns:
        Mapping of control name to per-pair prediction aligned to the test rows.
    """
    uncensored = train.loc[~train.censored.astype(bool)]
    fallback = float(uncensored.score.mean()) if len(uncensored) else float(train.score.mean())
    return {
        "per-drug mean, all training pairs":
            test.ligand_id.map(train.groupby("ligand_id").score.mean()).fillna(
                float(train.score.mean())).to_numpy(),
        "per-drug mean, uncensored only":
            test.ligand_id.map(uncensored.groupby("ligand_id").score.mean()).fillna(
                fallback).to_numpy() if len(uncensored) else None,
        "global training mean":
            np.full(len(test), float(train.score.mean())),
    }


def reference(dataset: str, split: str) -> dict:
    """Read the k-mer lookup's published figures for a partition.

    Args:
        dataset: "davis" or "kiba".
        split: Split column name.

    Returns:
        Mapping with pooled_ci, mse, uncensored_mse and within_ligand_ci; values may be NaN when
        the partition has no censored labels.
    """
    payload = json.loads((KMER / dataset / split / "metrics.json").read_text(encoding="utf-8"))
    test = payload["test"]
    return {"pooled_ci": test["all"]["ci"], "mse": test["all"]["mse"],
            "uncensored_mse": test.get("uncensored", {}).get("mse", float("nan")),
            "within_ligand_ci": payload["within_ligand"]["ci"]}


def score(dataset: str, split: str) -> list[dict]:
    """Score every control on one partition against the k-mer reference.

    Args:
        dataset: "davis" or "kiba".
        split: Split column name.

    Returns:
        One record per control, carrying each endpoint and the reference figures.
    """
    pairs = pd.read_csv(processed_csv(DATA, f"{dataset}_pairs"),
                        dtype={"ligand_id": str, "target_id": str})
    parts = resolve_split_column(pairs, DATA, dataset, split)
    train, test = pairs.loc[parts == "train"], pairs.loc[parts == "test"].copy()
    keep = ~test.censored.to_numpy(dtype=bool)
    reference_values = reference(dataset, split)
    records = []
    for name, prediction in controls_for(train, test).items():
        if prediction is None:
            continue
        frame = test.assign(pred=prediction)
        records.append({
            "dataset": dataset, "split": split, "control": name,
            "censored_fraction": float(test.censored.mean()),
            "pooled_ci": concordance_index(frame.score.to_numpy(), frame.pred.to_numpy()),
            "mse": mse(frame.score, frame.pred),
            "uncensored_mse": mse(frame.score.to_numpy()[keep], frame.pred.to_numpy()[keep])
            if keep.any() else float("nan"),
            "within_ligand_ci": within_ligand_ci(frame),
            "ref_pooled_ci": reference_values["pooled_ci"],
            "ref_uncensored_mse": reference_values["uncensored_mse"],
            "ref_within_ligand_ci": reference_values["within_ligand_ci"],
        })
    return records


def main():
    """Print the per-partition control tables and the three endpoint verdicts."""
    records = []
    for dataset, split in PARTITIONS:
        records.extend(score(dataset, split))
    table = pd.DataFrame(records)

    best = table.loc[table.groupby(["dataset", "split"]).pooled_ci.idxmax()]
    print("ENDPOINT 1  Pooled concordance: best protein-blind control against the k-mer lookup\n")
    print("%-6s %-26s %9s %9s %9s" % ("data", "split", "control", "k-mer", "shortfall"))
    for _, row in best.iterrows():
        print("%-6s %-26s %9.4f %9.4f %9.4f"
              % (row.dataset, row.split, row.pooled_ci, row.ref_pooled_ci,
                 row.ref_pooled_ci - row.pooled_ci))
    print("\n  Worst case for the endpoint: a blind control within %.4f of the lookup."
          % (best.ref_pooled_ci - best.pooled_ci).min())
    print("  Mean shortfall %.4f over %d partitions.\n"
          % ((best.ref_pooled_ci - best.pooled_ci).mean(), len(best)))

    censored = table.loc[table.censored_fraction > 0]
    wins = censored.loc[censored.groupby(["dataset", "split"]).uncensored_mse.idxmin()]
    print("ENDPOINT 2  Uncensored MSE, DAVIS only (KIBA has no censored labels)\n")
    print("%-6s %-26s %9s %9s %8s" % ("data", "split", "control", "k-mer", "beats?"))
    for _, row in wins.iterrows():
        print("%-6s %-26s %9.4f %9.4f %8s"
              % (row.dataset, row.split, row.uncensored_mse, row.ref_uncensored_mse,
                 "yes" if row.uncensored_mse < row.ref_uncensored_mse else "no"))
    print()

    print("ENDPOINT 3  Within-ligand concordance: every control, every partition\n")
    unique = sorted(set(np.round(table.within_ligand_ci.to_numpy(), 10)))
    print("  distinct values taken by any control on any partition: %s"
          % ", ".join("%.4f" % value for value in unique))
    print("  k-mer lookup for comparison ranges %.4f to %.4f.\n"
          % (table.ref_within_ligand_ci.min(), table.ref_within_ligand_ci.max()))

    output = PROJECT / "outputs" / "endpoint-controls" / "all_partitions.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output, index=False)
    print("Full table written to %s" % output.relative_to(PROJECT))


if __name__ == "__main__":
    main()
