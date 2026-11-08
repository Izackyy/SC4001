"""Score the Phase 10 and 11 KIBA hybrid runs from their pulled checkpoints.

Both kernels trained all six runs successfully and then died in their scoring cell on
`KeyError: 'uncensored'`: KIBA's `censored` column is all zeros, so `evaluate_subsets` writes only
a `test.all` block and never a `test.uncensored` one. The shared notebook scorer assumed the DAVIS
shape. Nothing about the training is affected, so this reads the checkpoints back and does the
scoring on the CPU instead of spending another 90 min of GPU.

Phases 10 and 11 are one experiment in two kernels. KIBA has no censored labels at all, so neither
can be explained by a prior about the pKd floor, and the pair asks whether the hybrid's advantage
tracks target similarity: Phase 10 runs the strongest k-mer partition (test MSE 0.2788), Phase 11
the weakest (0.3999). Registered before the runs: positive on Phase 10, near zero or negative on
Phase 11, mirroring DAVIS s4002 (+0.0526) against s4004 (-0.0014).

Usage (from Project/):
    uv run python -m analysis.score_kiba_hybrid
"""
import json
import statistics as st
import sys
from dataclasses import fields as dataclass_fields
from pathlib import Path

import numpy as np
import pandas as pd
import torch

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from src.config import Config
from src.data import load_data, processed_csv, resolve_split_column
from src.kmer_baseline import kmer_similarity, predict_pairs
from src.metrics import concordance_index, mse
from src.model import DeepDTA

DATA = PROJECT / "data" / "processed"
LOGS = PROJECT / "outputs" / "kaggle_logs"
SEEDS = (4001, 4002, 4003)
# One entry per kernel: (label, pulled output root, split, tuned k-mer settings).
KERNELS = [
    ("phase10 KIBA strongest k-mer", LOGS / "sc4001-phase10-kiba-hybrid-strong" / "outputs",
     "split_cold_target", {"neighbours": 20, "sharpening": 4}),
    ("phase11 KIBA weakest k-mer", LOGS / "sc4001-phase11-kiba-hybrid-weak" / "outputs",
     "split_cold_target_s4004", {"neighbours": 50, "sharpening": 4}),
]
ARMS = [("hybrid", "kmer-residual-esm"), ("control", "esm")]


def pairwise_ci(y, prediction):
    """Return one drug's concordance index, prediction ties counted as half.

    Args:
        y: Measured scores for one drug.
        prediction: Predicted scores for the same pairs.

    Returns:
        Concordance in [0, 1], or None when no pair is orderable.
    """
    y, prediction = np.asarray(y, dtype=float), np.asarray(prediction, dtype=float)
    better = y[:, None] > y[None, :]
    if not better.any():
        return None
    gap = prediction[:, None] - prediction[None, :]
    return float(((gap[better] > 0).sum() + 0.5 * (gap[better] == 0).sum()) / better.sum())


def within_ligand(frame, column):
    """Mean within-drug concordance over drugs whose test scores vary.

    Args:
        frame: Test pairs carrying ligand_id and score.
        column: Prediction column name.

    Returns:
        Mean within-ligand CI over the matched drug set.
    """
    values = []
    for _, group in frame.groupby("ligand_id"):
        if group.score.std(ddof=1) > 0:
            value = pairwise_ci(group.score, group[column])
            if value is not None:
                values.append(value)
    return float(np.mean(values))


def predictions_for(run_dir, split, pairs, device):
    """Return the test frame with this run's predictions attached.

    Args:
        run_dir: Directory holding best.pt and config.json.
        split: Split column name.
        pairs: Full KIBA pair table.
        device: Torch device for inference.

    Returns:
        Test pair frame carrying a "pred" column.

    Raises:
        FileNotFoundError: best.pt or config.json is absent from run_dir.
    """
    saved = json.loads((run_dir / "config.json").read_text())
    names = {f.name for f in dataclass_fields(Config)}
    config = Config(**{k: tuple(v) if isinstance(v, list) else v
                       for k, v in saved.items() if k in names})
    loaders, vocab = load_data(config, DATA)
    model = DeepDTA(len(vocab["smiles"]) + 1, len(vocab["protein"]) + 1, config).to(device)
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device,
                                     weights_only=True))
    model.eval()
    out = []
    with torch.no_grad():
        # PairDataset yields five tensors; the fifth is the censor flag, all zeros on KIBA.
        for drug, protein, scores, offsets, _censored in loaders["test"]:
            out.append((model(drug.to(device), protein.to(device)).cpu() + offsets).numpy())
    partitions = resolve_split_column(pairs, DATA, "kiba", split)
    frame = pairs.loc[partitions == "test"].copy()
    frame["pred"] = np.concatenate(out)
    return frame


def kmer_reference(pairs, targets, similarity, split, tuned):
    """Return the k-mer lookup's own within-ligand CI on this split's test pairs.

    Args:
        pairs: Full KIBA pair table carrying a "row" target-row column.
        targets: Target table, for the training mean fallback.
        similarity: Target-by-target cosine similarity.
        split: Split column name.
        tuned: Mapping with "neighbours" and "sharpening".

    Returns:
        Mean within-ligand CI of the k-mer lookup.
    """
    del targets
    partitions = resolve_split_column(pairs, DATA, "kiba", split)
    train = pairs.loc[partitions == "train"]
    test = pairs.loc[partitions == "test"].copy()
    train_by_drug = {d: (g.row.to_numpy(), g.score.to_numpy(dtype=np.float64))
                     for d, g in train.groupby("ligand_id")}
    test["pred"] = predict_pairs(test.ligand_id, test.row.to_numpy(), train_by_drug, similarity,
                                 float(train.score.mean()), tuned["neighbours"],
                                 tuned["sharpening"])
    return within_ligand(test, "pred")


def main():
    """Print each kernel's paired hybrid-minus-control result and the pair's joint reading."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("scoring device:", device, "(inference only; no training happens here)\n")
    pairs = pd.read_csv(processed_csv(DATA, "kiba_pairs"),
                        dtype={"ligand_id": str, "target_id": str})
    targets = pd.read_csv(processed_csv(DATA, "kiba_targets"),
                          usecols=["target_id", "sequence"], dtype={"target_id": str})
    pairs["row"] = pairs.target_id.map(dict(zip(targets.target_id, range(len(targets)))))
    similarity = kmer_similarity(targets.sequence, 3)
    print("KIBA: %d pairs, %.1f%% censored (the point of running here)\n"
          % (len(pairs), 100 * pairs.censored.mean()))

    margins = {}
    for label, root, split, tuned in KERNELS:
        print("=" * 78)
        print(label, "|", split)
        reference = kmer_reference(pairs, targets, similarity, split, tuned)
        print("  k-mer lookup within-ligand CI %.4f" % reference)
        rows = {}
        for arm, phase in ARMS:
            for seed in SEEDS:
                run_dir = root / phase / "kiba" / split / f"seed{seed}"
                frame = predictions_for(run_dir, split, pairs, device)
                payload = json.loads((run_dir / "metrics.json").read_text())
                rows.setdefault(arm, []).append({
                    "seed": seed,
                    "mse": payload["test"]["all"]["mse"],
                    "ci": payload["test"]["all"]["ci"],
                    "within": within_ligand(frame, "pred"),
                    "recomputed_mse": mse(frame.score.to_numpy(), frame.pred.to_numpy()),
                    "recomputed_ci": concordance_index(frame.score.to_numpy(),
                                                       frame.pred.to_numpy()),
                })
                print("    %-8s seed%d  within %.4f  mse %.4f  ci %.4f"
                      % (arm, seed, rows[arm][-1]["within"], rows[arm][-1]["mse"],
                         rows[arm][-1]["ci"]))
        print()
        print("  %-8s %-3s %-10s %-10s %-12s" % ("arm", "n", "test MSE", "test CI",
                                                 "within-lig CI"))
        for arm, _phase in ARMS:
            group = sorted(rows[arm], key=lambda r: r["seed"])
            print("  %-8s %-3d %-10.4f %-10.4f %-12.4f"
                  % (arm, len(group), st.mean(r["mse"] for r in group),
                     st.mean(r["ci"] for r in group), st.mean(r["within"] for r in group)))
        print()
        print("  hybrid minus control, paired by seed:")
        first = sorted(rows["hybrid"], key=lambda r: r["seed"])
        second = sorted(rows["control"], key=lambda r: r["seed"])
        for name, key in (("within-ligand CI", "within"), ("test MSE", "mse"),
                          ("test CI", "ci")):
            diffs = [a[key] - b[key] for a, b in zip(first, second)]
            signs = " ".join("+" if d > 0 else "-" for d in diffs)
            mean = st.mean(diffs)
            spread = st.stdev(diffs)
            t = mean / (spread / len(diffs) ** 0.5) if spread else float("inf")
            marker = "  <-- PRIMARY" if key == "within" else ""
            print("    %-18s %+8.4f  t=%+6.2f  signs %s%s" % (name, mean, t, signs, marker))
            if key == "within":
                margins[label] = mean
        gap = st.mean(a["within"] for a in first) - reference
        print("    %-18s %+8.4f  (reported, not a pass condition)" % ("vs k-mer within", gap))
        print()

    print("=" * 78)
    print("JOINT READING, against what was registered before the runs")
    print("  Registered: positive on the strongest partition, near zero or negative on the")
    print("  weakest, mirroring DAVIS s4002 +0.0526 against s4004 -0.0014.")
    for label, _root, _split, _tuned in KERNELS:
        print("    %-32s within-ligand CI margin %+8.4f" % (label, margins[label]))
    strong, weak = (margins[KERNELS[0][0]], margins[KERNELS[1][0]])
    print("  Gradient (strong minus weak): %+.4f" % (strong - weak))
    print("  KIBA has no censored labels, so neither margin can be a pKd-floor prior.")
    print("  Two splits are two replication units. This is an exploratory grid, not a")
    print("  pre-registered confirmatory test.")


if __name__ == "__main__":
    main()
