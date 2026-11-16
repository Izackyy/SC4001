"""Negative control: does the k-mer lookup use sequence order, or only composition?

The lookup's advantage over the trained baseline is the report's central result, and Section 6.2
establishes that a protein-blind control scores exactly 0.5000 on within-ligand CI. What neither
shows is that the lookup's signal comes from the protein sequence rather than from something
incidental to the weighting scheme or to each drug's score distribution.

This control answers that. Each target's residues are permuted, which preserves amino-acid
composition and sequence length exactly while destroying every 3-mer, and the whole lookup is
then rebuilt and retuned on the shuffled sequences. If the signal is sequence-derived, ordering
must collapse toward chance; if it survives, the method was never reading the protein.

The shuffled lookup is retuned on validation rather than handed the real run's hyperparameters,
so the control gets its best shot and the comparison is conservative. Three permutation seeds per
partition guard against a single lucky shuffle.

CPU only; no training and no GPU.

Usage:
    uv run python -m analysis.shuffled_sequence_control
"""
import json
import statistics as st
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from src.data import processed_csv, resolve_split_column
from src.kmer_baseline import (LEAKAGE_LIMIT, NEIGHBOURS, SHARPENINGS, kmer_similarity,
                               pairwise_ci, predict_pairs)
from src.metrics import mse

DATA = PROJECT / "data" / "processed"
KMER = 3
SHUFFLE_SEEDS = (1, 2, 3)
SPLITS = ["split_cold_target", "split_cold_target_s4002",
          "split_cold_target_s4003", "split_cold_target_s4004"]


def shuffled_sequences(sequences, seed):
    """Permute the residues inside each sequence independently.

    Composition and length are preserved exactly, so any change in the lookup's score is
    attributable to the loss of residue order rather than to a change in the amino-acid mix.

    Args:
        sequences: Amino-acid strings, one per target, in table row order.
        seed: Permutation seed.

    Returns:
        A list of permuted strings in the same order.
    """
    rng = np.random.default_rng(seed)
    return ["".join(rng.permutation(list(sequence))) for sequence in sequences]


def score_lookup(pairs, target_rows_by_id, sequences, split, dataset):
    """Tune the lookup on validation and return its test within-ligand CI.

    Args:
        pairs: Full pairs table carrying ligand_id, target_id and score.
        target_rows_by_id: Target identifier to table row index.
        sequences: Sequences to build the similarity from, in target-table row order.
        split: Split column name.
        dataset: "davis" or "kiba".

    Returns:
        Dict with the tuned settings, the test within-ligand CI and the leakage maximum.
    """
    partitions = resolve_split_column(pairs, DATA, dataset, split)
    frame = pairs.copy()
    frame["row"] = frame.target_id.map(target_rows_by_id)
    parts = {name: frame.loc[partitions == name].copy() for name in ("train", "val", "test")}

    similarity = kmer_similarity(sequences, KMER)
    train_rows = np.unique(parts["train"].row.to_numpy())
    test_rows = np.unique(parts["test"].row.to_numpy())
    cross = similarity[np.ix_(test_rows, train_rows)]

    train_by_drug = {drug: (group.row.to_numpy(), group.score.to_numpy(dtype=np.float64))
                     for drug, group in parts["train"].groupby("ligand_id")}
    fallback = float(parts["train"].score.mean())

    best = None
    for neighbours in NEIGHBOURS:
        for sharpening in SHARPENINGS:
            prediction = predict_pairs(parts["val"].ligand_id, parts["val"].row.to_numpy(),
                                       train_by_drug, similarity, fallback,
                                       neighbours, sharpening)
            score = mse(parts["val"].score.to_numpy(), prediction)
            if best is None or score < best[0]:
                best = (score, neighbours, sharpening)
    val_mse, neighbours, sharpening = best

    test = parts["test"]
    test["pred"] = predict_pairs(test.ligand_id, test.row.to_numpy(), train_by_drug,
                                 similarity, fallback, neighbours, sharpening)
    cis = [value for _, group in test.groupby("ligand_id")
           if (value := pairwise_ci(group.score, group.pred)) is not None]
    return {"neighbours": neighbours, "sharpening": sharpening, "val_mse": val_mse,
            "within_ligand_ci": float(np.mean(cis)),
            "mse": mse(test.score.to_numpy(), test.pred.to_numpy()),
            "max_test_train_similarity": float(cross.max()),
            "test_targets_above_limit": int((cross.max(axis=1) > LEAKAGE_LIMIT).sum())}


def main():
    """Score the real and shuffled lookups on every cold-target partition.

    Side Effects:
        Writes outputs/shuffled-control/report.json and prints the comparison table.
    """
    results = {}
    for dataset in ("davis", "kiba"):
        pairs = pd.read_csv(processed_csv(DATA, f"{dataset}_pairs"),
                            dtype={"ligand_id": str, "target_id": str})
        targets = pd.read_csv(processed_csv(DATA, f"{dataset}_targets"),
                              usecols=["target_id", "sequence"], dtype={"target_id": str})
        rows_by_id = dict(zip(targets.target_id, range(len(targets))))
        real_sequences = list(targets.sequence)

        for split in SPLITS:
            real = score_lookup(pairs, rows_by_id, real_sequences, split, dataset)
            print(f"{dataset:5s} {split:24s} real     within {real['within_ligand_ci']:.4f} "
                  f"(n={real['neighbours']}, s={real['sharpening']})", flush=True)
            shuffled = []
            for seed in SHUFFLE_SEEDS:
                permuted = shuffled_sequences(real_sequences, seed)
                outcome = score_lookup(pairs, rows_by_id, permuted, split, dataset)
                shuffled.append(outcome)
                print(f"{dataset:5s} {split:24s} shuf s{seed} within "
                      f"{outcome['within_ligand_ci']:.4f} "
                      f"(n={outcome['neighbours']}, s={outcome['sharpening']}, "
                      f"maxsim {outcome['max_test_train_similarity']:.4f})", flush=True)
            results[f"{dataset}|{split}"] = {"real": real, "shuffled": shuffled}

    print()
    print(f"{'dataset':7s} {'partition':9s} {'real':8s} {'shuffled':10s} {'drop':9s} "
          f"{'shuffled range':16s}")
    for key, entry in results.items():
        dataset, split = key.split("|")
        name = split.replace("split_cold_target_s", "s").replace("split_cold_target", "s4001")
        values = [s["within_ligand_ci"] for s in entry["shuffled"]]
        mean = st.mean(values)
        print(f"{dataset:7s} {name:9s} {entry['real']['within_ligand_ci']:<8.4f} "
              f"{mean:<10.4f} {entry['real']['within_ligand_ci'] - mean:<+9.4f} "
              f"{min(values):.4f} to {max(values):.4f}")

    drops = [entry["real"]["within_ligand_ci"] - st.mean(s["within_ligand_ci"]
                                                         for s in entry["shuffled"])
             for entry in results.values()]
    shuffled_all = [s["within_ligand_ci"] for entry in results.values()
                    for s in entry["shuffled"]]
    print()
    print(f"mean drop {st.mean(drops):+.4f} over {len(results)} partitions; "
          f"smallest {min(drops):+.4f}")
    print(f"shuffled within-ligand CI across all {len(shuffled_all)} runs: "
          f"{min(shuffled_all):.4f} to {max(shuffled_all):.4f}, mean "
          f"{st.mean(shuffled_all):.4f}")

    destination = PROJECT / "outputs" / "shuffled-control"
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "report.json").write_text(json.dumps(results, indent=2) + "\n",
                                             encoding="utf-8")
    print("wrote", destination / "report.json")


if __name__ == "__main__":
    main()
