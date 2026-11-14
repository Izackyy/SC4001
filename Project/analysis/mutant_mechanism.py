"""Does the k-mer offset hand a mutant its wild type's measurement? Measured, not inferred.

Phase 12 found the hybrid's error three times worse than either parent on the mutant split, and
`update.md` 13.5.4 explains it by saying the offset returns the wild type's affinity for a mutant
whose affinity has moved. That explanation was never measured. This module measures it, with no
GPU and no training, in four steps:

  1. For each held-out mutant protein, which training protein does 3-mer cosine rank first, and is
     it that mutant's own wild type? If the premise is right this is near-unanimous and the cosine
     is near 1.
  2. For each mutant test pair, how close is the offset the hybrid actually consumed to the score
     the same drug was measured at against the wild type in training?
  3. How far has the affinity really moved between wild type and mutant for the same drug? This is
     the quantity the offset cannot see.
  4. Does step 3 account for the offset's error? If the offset is the wild type's value, then its
     error against the mutant's truth must be the wild-type-to-mutant movement itself.

A confirmed mechanism turns a limitation stated by assertion into one stated by measurement.

Usage:
    uv run python -m analysis.mutant_mechanism
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from src.config import Config
from src.data import load_data, processed_csv, resolve_split_column
from src.kmer_baseline import kmer_similarity
from src.model import DeepDTA

DATA = PROJECT / "data" / "processed"
SPLIT = "split_mutant"
NEAR = 0.05  # pKd units counted as "the same reading", a tenth of the measured spread.
# Phase 12's pulled checkpoints, both arms, three seeds each.
PHASE12 = PROJECT / "outputs" / "kaggle_logs" / "sc4001-phase12-davis-mutant-hybrid" / "outputs"


def load_tables():
    """Load the pair table, its mutant-split partitions, the target table and the saved offsets.

    Returns:
        Tuple of (pairs, partition labels, targets, offsets) with offsets aligned to pair rows.

    Raises:
        ValueError: The saved offset file does not cover every pair row.
    """
    pairs = pd.read_csv(processed_csv(DATA, "davis_pairs"),
                        dtype={"ligand_id": str, "target_id": str})
    partitions = resolve_split_column(pairs, DATA, "davis", SPLIT)
    targets = pd.read_csv(processed_csv(DATA, "davis_targets"), dtype={"target_id": str})
    offsets = np.load(DATA / f"davis_{SPLIT}_kmer_offset.npz")["offsets"]
    if len(offsets) != len(pairs):
        raise ValueError(f"offset file covers {len(offsets)} rows, pairs has {len(pairs)}")
    return pairs, partitions, targets, offsets


def nearest_training_protein(targets: pd.DataFrame, test_ids, train_ids) -> pd.DataFrame:
    """Rank training proteins by 3-mer cosine for every held-out mutant.

    Args:
        targets: Target table carrying target_id, sequence and wild_type_id.
        test_ids: Held-out mutant target identifiers.
        train_ids: Training target identifiers.

    Returns:
        Frame with one row per mutant: its wild type, its top-ranked training protein, that
        cosine, the cosine to its own wild type, and whether the two coincide.
    """
    similarity = kmer_similarity(targets.sequence.tolist(), 3)
    row_of = {identifier: row for row, identifier in enumerate(targets.target_id)}
    wild_of = dict(zip(targets.target_id, targets.wild_type_id))
    train_rows = np.array([row_of[identifier] for identifier in train_ids])
    records = []
    for identifier in test_ids:
        cosines = similarity[row_of[identifier], train_rows]
        best = int(np.argmax(cosines))
        wild = wild_of.get(identifier)
        records.append({
            "mutant": identifier,
            "wild_type": wild,
            "top_neighbour": train_ids[best],
            "top_cosine": float(cosines[best]),
            "cosine_to_wild_type": float(similarity[row_of[identifier], row_of[wild]])
            if wild in row_of else np.nan,
            "top_is_wild_type": train_ids[best] == wild,
        })
    return pd.DataFrame(records)


def paired_mutant_frame(pairs: pd.DataFrame, partitions, offsets) -> pd.DataFrame:
    """Join each mutant test pair to the same drug's wild-type training measurement.

    Args:
        pairs: Full pair table.
        partitions: Partition label per pair row.
        offsets: Saved k-mer offset per pair row.

    Returns:
        Frame of mutant test pairs that have a wild-type training measurement for the same drug,
        carrying the offset, the mutant's score and the wild type's score.
    """
    table = pairs.assign(offset=offsets, partition=partitions)
    targets = pd.read_csv(processed_csv(DATA, "davis_targets"), dtype={"target_id": str})
    wild_of = dict(zip(targets.target_id, targets.wild_type_id))
    test = table.loc[table.partition == "test"].copy()
    test["wild_type_id"] = test.target_id.map(wild_of)
    train = table.loc[table.partition == "train", ["ligand_id", "target_id", "score", "censored"]]
    train = train.rename(columns={"target_id": "wild_type_id", "score": "wild_score",
                                  "censored": "wild_censored"})
    merged = test.merge(train, on=["ligand_id", "wild_type_id"], how="inner")
    return merged


def arm_predictions(run_dir: Path):
    """Return a Phase 12 run's offsets, learned corrections and measured scores.

    The hybrid's prediction is the k-mer offset plus whatever the network outputs, and the two
    terms are separable at inference: the loader supplies the offset and the model supplies the
    correction. Splitting them says which of the two is responsible for the error.

    Args:
        run_dir: Run directory holding config.json and best.pt.

    Returns:
        Tuple of (offsets, corrections, scores) as float arrays over the test partition, in loader
        order. For the control arm the offsets are all zero, as they are during its training.
    """
    saved = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    names = {field.name for field in Config.__dataclass_fields__.values()}
    config = Config(**{key: tuple(value) if isinstance(value, list) else value
                       for key, value in saved.items() if key in names})
    loaders, vocab = load_data(config, DATA)
    model = DeepDTA(len(vocab["smiles"]) + 1, len(vocab["protein"]) + 1, config)
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location="cpu", weights_only=True))
    model.eval()
    offsets, corrections, scores = [], [], []
    with torch.no_grad():
        for drug, protein, score, offset, _censored in loaders["test"]:
            corrections.append(model(drug, protein).numpy())
            offsets.append(offset.numpy())
            scores.append(score.numpy())
    return (np.concatenate(offsets), np.concatenate(corrections), np.concatenate(scores))


def decompose(seeds=(4001, 4002, 4003)) -> None:
    """Print where the hybrid's error comes from on the mutant split: prior or correction.

    Args:
        seeds: Phase 12 seeds to average over.

    Side Effects:
        Prints one block per arm and the decomposition. Returns early, with a note, when the
        pulled Phase 12 checkpoints are not on disk.
    """
    hybrid_dirs = [PHASE12 / "kmer-residual-esm" / "davis" / SPLIT / f"seed{seed}"
                   for seed in seeds]
    control_dirs = [PHASE12 / "esm" / "davis" / SPLIT / f"seed{seed}" for seed in seeds]
    if not all((d / "best.pt").exists() for d in hybrid_dirs + control_dirs):
        print("  Phase 12 checkpoints are not on disk; skipping the decomposition.")
        return
    rows = []
    for seed, hybrid_dir, control_dir in zip(seeds, hybrid_dirs, control_dirs):
        offset, correction, score = arm_predictions(hybrid_dir)
        _zero, control, _same = arm_predictions(control_dir)
        residual = score - offset  # What the network is asked to predict.
        rows.append({
            "seed": seed,
            "offset only": float(np.mean((offset - score) ** 2)),
            "hybrid": float(np.mean((offset + correction - score) ** 2)),
            "control": float(np.mean((control - score) ** 2)),
            "correction sd": float(np.std(correction, ddof=1)),
            "residual sd": float(np.std(residual, ddof=1)),
            "corr": float(np.corrcoef(correction, residual)[0, 1]),
            "best scale": float(np.dot(correction, residual) / np.dot(correction, correction)),
        })
    print("  %-6s %-11s %-9s %-9s %-13s %-11s %-7s %-10s"
          % ("seed", "offset only", "hybrid", "control", "correction sd", "residual sd",
             "corr", "best scale"))
    for row in rows:
        print("  %-6d %-11.4f %-9.4f %-9.4f %-13.4f %-11.4f %-7.3f %-10.3f"
              % (row["seed"], row["offset only"], row["hybrid"], row["control"],
                 row["correction sd"], row["residual sd"], row["corr"], row["best scale"]))
    print()
    print("  'offset only' is the hybrid with its network silenced. 'best scale' is the multiple")
    print("  of the correction that would minimise error: near 0 means the correction carries no")
    print("  usable signal and the right move is to ignore it, near 1 means it is well calibrated.")


def main():
    """Print the five measurements and the verdict on the inferred mechanism."""
    pairs, partitions, targets, offsets = load_tables()
    test_ids = sorted(pairs.loc[partitions == "test", "target_id"].unique())
    train_ids = sorted(pairs.loc[partitions == "train", "target_id"].unique())

    print("DAVIS %s: %d held-out mutant proteins, %d training proteins.\n"
          % (SPLIT, len(test_ids), len(train_ids)))

    print("STEP 1  Which training protein does 3-mer cosine rank first for each mutant?")
    ranked = nearest_training_protein(targets, test_ids, train_ids)
    hits = int(ranked.top_is_wild_type.sum())
    print("  top neighbour is the mutant's own wild type: %d of %d (%.0f%%)"
          % (hits, len(ranked), 100 * hits / len(ranked)))
    print("  cosine to that top neighbour: median %.4f, min %.4f"
          % (ranked.top_cosine.median(), ranked.top_cosine.min()))
    print("  cosine to its own wild type:  median %.4f, min %.4f"
          % (ranked.cosine_to_wild_type.median(), ranked.cosine_to_wild_type.min()))
    if hits < len(ranked):
        print("  mutants whose top neighbour is NOT their wild type:")
        for _, row in ranked.loc[~ranked.top_is_wild_type].iterrows():
            print("    %-18s top %-18s %.4f   own wild type %.4f"
                  % (row.mutant, row.top_neighbour, row.top_cosine, row.cosine_to_wild_type))
    print()

    merged = paired_mutant_frame(pairs, partitions, offsets)
    measured = merged.loc[~merged.censored.astype(bool) & ~merged.wild_censored.astype(bool)]
    print("STEP 2  Is the offset the wild type's measurement?")
    print("  %d mutant test pairs, %d with the same drug measured against the wild type,"
          % (int((partitions == "test").sum()), len(merged)))
    print("  of which %d have both readings off the pKd 5.0 floor." % len(measured))
    for name, frame in (("all matched pairs", merged), ("both readings uncensored", measured)):
        gap = (frame.offset - frame.wild_score).abs()
        print("  %-26s mean |offset - wild score| %.4f, median %.4f, within %.2f: %.0f%%"
              % (name, gap.mean(), gap.median(), NEAR, 100 * (gap < NEAR).mean()))
        print("  %-26s correlation(offset, wild score) r = %.4f"
              % ("", float(np.corrcoef(frame.offset, frame.wild_score)[0, 1])))
    print()

    print("STEP 3  How far has the affinity actually moved, wild type to mutant?")
    for name, frame in (("all matched pairs", merged), ("both readings uncensored", measured)):
        move = (frame.score - frame.wild_score).abs()
        print("  %-26s mean |mutant - wild| %.4f, median %.4f, 90th pct %.4f, max %.4f"
              % (name, move.mean(), move.median(), move.quantile(0.9), move.max()))
    print()

    print("STEP 4  Does that movement account for the offset's error?")
    for name, frame in (("all matched pairs", merged), ("both readings uncensored", measured)):
        offset_error = float(np.mean((frame.offset - frame.score) ** 2))
        wild_error = float(np.mean((frame.wild_score - frame.score) ** 2))
        print("  %-26s offset MSE against mutant truth      %.4f" % (name, offset_error))
        print("  %-26s wild-type-value MSE against the same  %.4f" % ("", wild_error))
        print("  %-26s ratio %.3f" % ("", offset_error / wild_error if wild_error else np.nan))
    print()

    print("STEP 5  Where does the hybrid's error actually come from?")
    decompose()
    print()

    print("Reading: the mechanism in update.md 13.5.4 is confirmed when step 1 is near-unanimous,")
    print("step 2 shows the offset sitting on the wild type's reading, step 3 shows the affinity")
    print("moving by much more than step 2's gap, and step 4's ratio is near 1 -- which together")
    print("say the offset is the wild type's answer and its error IS the mutation's effect.")


if __name__ == "__main__":
    main()
