"""Score the Phase 15 CNN-plus-offset arm against its CNN control on within-ligand CI.

Phase 15 asked whether the out-of-fold k-mer offset improves cold-target ordering when added to
the convolutional protein branch rather than the frozen-ESM branch. Every hybrid arm before it
was ESM-plus-offset, so the report's reading that the offset supplies the missing signal was an
inference: the encoder and the offset had never been varied independently.

Both kernels ran all twenty-four training runs and then died in their scoring cell, because that
cell was copied from Phase 8 and unpacked four tensors per batch while PairDataset now yields
five (the censor flag was added with the censored-loss work). The checkpoints and metrics were
pulled regardless, so the scoring is done here instead, on CPU.

Metrics are computed per seed and then averaged, never by averaging predictions across seeds
first: that would be an ensemble, a different and better estimator, and it flatters both arms.

CPU only; no training and no GPU. Expect a few minutes, dominated by checkpoint inference.

Usage:
    uv run python -m analysis.phase15_cnn_residual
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
sys.path.insert(0, str(PROJECT))

from src.config import Config
from src.data import load_data, processed_csv, resolve_split_column
from src.model import DeepDTA

DATA = PROJECT / "data" / "processed"
PULLED = PROJECT / "outputs" / "kaggle_logs" / "phase15"
SPLITS = ["split_cold_target", "split_cold_target_s4002",
          "split_cold_target_s4003", "split_cold_target_s4004"]
SEEDS = (4001, 4002, 4003)

# Within-ligand CI of the ESM hybrid minus its own width-matched control, from Table 4 of the
# report. s4001 is absent because that partition's hybrid was reported against the lookup, not
# against a width-matched control, so there is no comparable margin.
ESM_MARGIN = {"split_cold_target_s4002": 0.0526,
              "split_cold_target_s4003": 0.0127,
              "split_cold_target_s4004": -0.0014}


def pairwise_ci(y, prediction):
    """Return one drug's concordance index, prediction ties counted as half.

    Args:
        y: Measured scores for one drug's test pairs.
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


def predictions_for(run_dir, split, all_pairs):
    """Return the test frame with one run's predictions attached.

    The loader's fourth element is the k-mer offset, zero for the control arm, so adding it
    reproduces each arm's own prediction without branching on the arm.

    Args:
        run_dir: Directory holding best.pt and config.json.
        split: Split column name.
        all_pairs: Full pairs table carrying ligand_id and score.

    Returns:
        Test pair frame carrying a "pred" column.
    """
    saved = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    names = {f.name for f in dataclass_fields(Config)}
    config = Config(**{k: tuple(v) if isinstance(v, list) else v
                       for k, v in saved.items() if k in names})
    loaders, vocab = load_data(config, DATA)
    model = DeepDTA(len(vocab["smiles"]) + 1, len(vocab["protein"]) + 1, config)
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location="cpu",
                                     weights_only=True))
    model.eval()
    out = []
    with torch.no_grad():
        for drug, protein, scores, offsets, censored in loaders["test"]:
            out.append((model(drug, protein) + offsets).numpy())
    partitions = resolve_split_column(all_pairs, DATA, "davis", split)
    frame = all_pairs.loc[partitions == "test"].copy()
    frame["pred"] = np.concatenate(out)
    return frame


def find_run(phase, split, seed):
    """Locate one pulled run directory across both Phase 15 kernels.

    Args:
        phase: Output phase directory, "kmer-residual-phase2" or "phase2".
        split: Split column name.
        seed: Run seed.

    Returns:
        The run directory, or None when that run was not pulled.
    """
    for kernel in sorted(PULLED.glob("sc4001-phase15*")):
        candidate = kernel / "outputs" / phase / "davis" / split / f"seed{seed}"
        if (candidate / "best.pt").exists() and (candidate / "metrics.json").exists():
            return candidate
    return None


def main():
    """Score both arms on every partition and print the paired comparison.

    Side Effects:
        Writes outputs/phase15/within_ligand.json and prints the tables.
    """
    all_pairs = pd.read_csv(processed_csv(DATA, "davis_pairs"),
                            dtype={"ligand_id": str, "target_id": str})
    rows = {}
    for phase, arm in (("kmer-residual-phase2", "residual"), ("phase2", "control")):
        for split in SPLITS:
            for seed in SEEDS:
                run_dir = find_run(phase, split, seed)
                if run_dir is None:
                    print(f"  missing {arm:9s} {split:24s} seed{seed}", flush=True)
                    continue
                payload = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
                frame = predictions_for(run_dir, split, all_pairs)
                rows.setdefault((split, arm), []).append({
                    "seed": seed,
                    "mse": payload["test"]["all"]["mse"],
                    "ci": payload["test"]["all"]["ci"],
                    "unc_mse": payload["test"]["uncensored"]["mse"],
                    "within": within_ligand(frame, "pred"),
                })
                print(f"  scored {arm:9s} {split:24s} seed{seed} "
                      f"within {rows[(split, arm)][-1]['within']:.4f}", flush=True)

    print()
    print(f"{'partition':24s} {'arm':10s} {'n':3s} {'test MSE':10s} {'pooled CI':10s} "
          f"{'uncens MSE':11s} within-lig CI")
    for key in sorted(rows):
        group = sorted(rows[key], key=lambda r: r["seed"])
        print(f"{key[0]:24s} {key[1]:10s} {len(group):<3d} "
              f"{st.mean(r['mse'] for r in group):<10.4f} "
              f"{st.mean(r['ci'] for r in group):<10.4f} "
              f"{st.mean(r['unc_mse'] for r in group):<11.4f} "
              f"{st.mean(r['within'] for r in group):.4f}")

    print()
    print("===== PRIMARY: residual minus control on within-ligand CI, paired by seed =====")
    margins = {}
    for split in SPLITS:
        residual = sorted(rows.get((split, "residual"), []), key=lambda r: r["seed"])
        control = sorted(rows.get((split, "control"), []), key=lambda r: r["seed"])
        if len(residual) != 3 or len(control) != 3:
            print(f"{split:24s} incomplete: {len(residual)} residual, {len(control)} control")
            continue
        print()
        print(split)
        for label, key in (("within-ligand CI", "within"), ("test MSE", "mse"),
                           ("pooled CI", "ci"), ("uncens MSE", "unc_mse")):
            diffs = [r[key] - c[key] for r, c in zip(residual, control)]
            signs = " ".join("+" if d > 0 else "-" for d in diffs)
            mean = st.mean(diffs)
            spread = st.stdev(diffs)
            t = mean / (spread / len(diffs) ** 0.5) if spread else float("inf")
            print(f"  {label:18s} {mean:+8.4f}  t={t:+6.2f}  signs {signs}")
            if key == "within":
                margins[split] = mean

    print()
    print("===== REGISTERED RULES =====")
    positive = [s for s in SPLITS if margins.get(s, 0) > 0]
    print(f"  PRIMARY  offset helps the CNN arm on {len(positive)} of {len(margins)} partitions"
          f" scored: {[s for s in positive]}")
    for split in SPLITS:
        esm = ESM_MARGIN.get(split)
        if esm is None or split not in margins:
            print(f"  {split:24s} SECONDARY not applicable (no comparable ESM margin)")
            continue
        delta = abs(margins[split] - esm)
        print(f"  {split:24s} SECONDARY |CNN {margins[split]:+.4f} - ESM {esm:+.4f}| = "
              f"{delta:.4f}, within 0.02: {delta <= 0.02}")

    destination = PROJECT / "outputs" / "phase15"
    destination.mkdir(parents=True, exist_ok=True)
    payload = {"within_ligand": {f"{k[0]}|{k[1]}": v for k, v in rows.items()},
               "margins": margins}
    (destination / "within_ligand.json").write_text(json.dumps(payload, indent=2) + "\n",
                                                    encoding="utf-8")
    print()
    print("wrote", destination / "within_ligand.json")


if __name__ == "__main__":
    main()
