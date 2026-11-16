"""Build the Phase 15 Kaggle notebooks: does the offset work without the ESM encoder?

Every hybrid run in this project is frozen-ESM plus the k-mer offset, so the report's claim that
the offset is what supplies the missing signal, rather than the protein language model, is an
argument and not a measurement. This phase measures it: the same additive out-of-fold offset on
the plain CNN protein branch, against a CNN control that differs only in the offset.

Two kernels so that neither exceeds a three-and-a-half hour guard: a covers s4001 and s4002,
b covers s4003 and s4004. Twelve runs each, which at the 13.2 min measured for a no-early-stop
DAVIS CNN run is about 2 h 40 m per kernel.

Usage:
    uv run python kaggle/_build_phase15_notebooks.py
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent

# Settings src/kmer_baseline.py tuned on validation per partition, and so the settings the saved
# offsets were built with. Hardcoded because outputs/kmer/ is not in the attached dataset.
TUNED = {"split_cold_target": {"neighbours": 1000000, "sharpening": 16},
         "split_cold_target_s4002": {"neighbours": 10, "sharpening": 8},
         "split_cold_target_s4003": {"neighbours": 20, "sharpening": 8},
         "split_cold_target_s4004": {"neighbours": 10, "sharpening": 4}}

# Published k-mer lookup test figures, for the reported-only comparison against the lookup.
KMER_TEST = {"split_cold_target": {"mse": 0.3516, "ci": 0.8385, "unc_mse": 0.6875},
             "split_cold_target_s4002": {"mse": 0.4260, "ci": 0.8618, "unc_mse": 1.0551},
             "split_cold_target_s4003": {"mse": 0.3815, "ci": 0.8355, "unc_mse": 0.9065},
             "split_cold_target_s4004": {"mse": 0.5769, "ci": 0.7809, "unc_mse": 1.4281}}

KERNELS = {"sc4001-phase15a-davis-cnn-residual": ["split_cold_target", "split_cold_target_s4002"],
           "sc4001-phase15b-davis-cnn-residual": ["split_cold_target_s4003",
                                                  "split_cold_target_s4004"]}

INTRO = """\
# SC4001 Phase 15{letter}: is it the offset, or is it ESM?

Accelerator **GPU (T4 x2 or P100)**, internet off. Code, tables and the precomputed out-of-fold
k-mer offsets come from `isaacwjk21/sc4001-project`. This kernel covers **{splits_text}**; the
other half of the grid runs in the companion kernel.

## The question

Every hybrid arm measured so far is `kmer_offset + network(drug, protein)` where the network's
protein branch is a **frozen ESM-2 embedding**. The report concludes that the offset supplies the
signal the learned representation lacks. That conclusion is an inference: no run has ever added
the offset to anything other than the ESM arm, so the encoder and the offset have never been
varied independently.

This phase varies them. The offset is added to the **plain CNN protein branch** instead, against
a CNN control identical except for the offset.

> **RQ.** Does the out-of-fold k-mer offset improve cold-target ordering when added to the
> convolutional protein encoder, and is the improvement the same size as the one it gives the
> frozen-ESM encoder?

If the offset carries the gain, the encoder should barely matter and the CNN margin should be of
the same order as the ESM margin. If the margin is much smaller on the CNN, then the hybrid's
advantage needed the ESM representation after all, and the report's reading of Section 6.5 is
too simple.

## Arms

Twelve runs: two partitions x three seeds x {{residual, control}}.

| arm | command | output root |
| --- | --- | --- |
| residual | `--protein-encoder cnn --kmer-residual` | `kmer-residual-phase2/` |
| control | `--protein-encoder cnn` | `phase2/` |

`output_path` files a CNN run under `phase2/` and a CNN-plus-offset run under
`kmer-residual-phase2/`, so the two arms cannot collide. Seeds 4001-4003, 100 epochs with
`--patience 100`, so early stopping never fires and the two arms see identical compute. The
comparison is paired by seed within a partition.

Measured cost of one such run on this accelerator: **13.2 min** for the three no-early-stop DAVIS
CNN baselines already in the project, so twelve runs is about 2 h 40 m. The guard below skips a
run rather than truncating it, and every skip is printed.

## What is registered before the runs

* **Primary.** Paired-by-seed residual minus control on **within-ligand CI**, per partition. The
  prediction fixed here is that the margin is **positive on both partitions in this kernel**.
* **Secondary.** The CNN margin is **within 0.02 of the ESM hybrid's margin** on the same
  partition. The ESM margins already measured are s4002 +0.0526, s4003 +0.0127, s4004 -0.0014;
  s4001's ESM hybrid was measured against its own control at +0.0195 on pooled CI and is reported
  in the project as a tie against the lookup on ordering.
* **Reported, not a pass condition.** Residual minus the k-mer lookup on within-ligand CI, and
  the paired MSE, pooled CI and uncensored MSE.
* The **partition** is the replication unit. Three seeds inside one partition are three estimates
  of one number, not three independent tests.

A falsified prediction is reported as falsified. Six of the nine predictions registered earlier in
this project were falsified and one failed its bar; this one is recorded on the same terms.
"""

SETUP = """\
import json, os, shutil, subprocess, sys, time
from pathlib import Path
import torch

if not torch.cuda.is_available():
    raise SystemExit("No CUDA device. Set the accelerator to GPU T4 x2 or P100, not TPU or None.")
props = torch.cuda.get_device_properties(0)
print("torch", torch.__version__, "| device", props.name,
      "|", round(props.total_memory / 1e9, 1), "GB | count", torch.cuda.device_count())
KERNEL_STARTED = time.time()
"""

LOCATE = '''\
# Locate the project root: the directory holding both src/train.py and data/processed/vocab.json.
# Kaggle strips the archive's top-level folder, so do not assume a "Project" path segment.
candidates = [p.parents[1] for p in Path("/kaggle/input").rglob("src/train.py")]
roots = [p for p in candidates if (p / "data" / "processed" / "vocab.json").exists()]
if not roots:
    raise SystemExit("No project root found. Candidates with src/train.py but no vocab.json: "
                     + str(candidates))
source = sorted(roots)[0]

project = Path("/kaggle/working/sc4001/Project")
shutil.copytree(source, project, dirs_exist_ok=True)
env = dict(os.environ, PYTHONUNBUFFERED="1")
print("source :", source)
print("project:", project)

SPLITS = __SPLITS__
processed = project / "data" / "processed"

# Fail now, loudly, rather than after burning GPU on a FileNotFoundError inside a training run.
missing = [s for s in SPLITS if not (processed / ("davis_" + s + "_kmer_offset.npz")).exists()]
if missing:
    raise SystemExit("Attached dataset has no k-mer offsets for: " + str(missing)
                     + ". Run src/kmer_offsets.py locally and push a new dataset version.")
print("offsets present for", SPLITS)

import numpy as np
import pandas as pd
pairs = pd.read_csv(processed / "davis_pairs.csv.gz"
                    if (processed / "davis_pairs.csv.gz").exists()
                    else processed / "davis_pairs.csv")
for split in SPLITS:
    with np.load(processed / ("davis_" + split + "_kmer_offset.npz"), allow_pickle=False) as a:
        offsets = a["offsets"]
    if offsets.shape != (len(pairs),):
        raise SystemExit(split + " offsets are " + str(offsets.shape) + ", expected "
                         + str((len(pairs),)))
    print("%-26s offsets %s  finite %s" % (split, offsets.shape, bool(np.isfinite(offsets).all())))

# The CNN branch needs the token arrays, not the ESM embeddings. Check before spending GPU.
tokens = processed / "davis_tokens.npz"
if not tokens.exists():
    raise SystemExit("davis_tokens.npz missing from the attached dataset.")
with np.load(tokens, allow_pickle=False) as a:
    print("tokens:", {k: a[k].shape for k in a.files})
'''

GRID = '''\
# Twelve runs: two partitions x three seeds x {residual, control}.
ROOT = "/kaggle/working/outputs"
SEEDS = (4001, 4002, 4003)
EPOCHS = 100
# Measured: 13.1-13.3 min for a no-early-stop DAVIS CNN run, from outputs/nostop/baseline.
PRIOR_SECONDS = 800.0
BUDGET_SECONDS = 210 * 60

GRID = [(split, seed, residual)
        for split in SPLITS for seed in SEEDS for residual in (True, False)]

status, skipped = [], []
for split, seed, residual in GRID:
    arm = "residual" if residual else "control"
    elapsed = time.time() - KERNEL_STARTED
    done = [row[4] for row in status if row[3] == 0]
    projected = max(done) if done else PRIOR_SECONDS
    if elapsed + projected > BUDGET_SECONDS:
        skipped.append((split, seed, arm))
        print("SKIPPING " + split + " seed" + str(seed) + " " + arm + ": projected "
              + format(projected / 60, ".1f") + " min would exceed the "
              + format(BUDGET_SECONDS / 60, ".0f") + " min guard ("
              + format(elapsed / 60, ".1f") + " min used)", flush=True)
        continue
    command = [sys.executable, "src/train.py", "--dataset", "davis", "--split", split,
               "--seed", str(seed), "--protein-encoder", "cnn",
               "--max-epochs", str(EPOCHS), "--patience", str(EPOCHS), "--resume"]
    if residual:
        command.append("--kmer-residual")
    print()
    print("===== " + arm + " " + split + " seed" + str(seed) + " ("
          + str(EPOCHS) + " epochs, no early stop) =====", flush=True)
    t0 = time.time()
    run = subprocess.run(command, cwd=project, env=dict(env, SC4001_OUTPUT_ROOT=ROOT),
                         check=False)
    wall = time.time() - t0
    status.append((split, seed, arm, run.returncode, wall))
    print("----- rc=" + str(run.returncode) + " wall=" + format(wall / 60, ".1f") + " min ("
          + format(wall / EPOCHS, ".2f") + " s/epoch) -----", flush=True)

print()
print("Grid wall time", format((time.time() - KERNEL_STARTED) / 60, ".1f"), "min since start")
for split, seed, arm, rc, wall in status:
    print("  %-26s seed%d %-8s rc=%d %6.1f min" % (split, seed, arm, rc, wall / 60))
failed = [row for row in status if row[3] != 0]
print("FAILED RUNS:", failed if failed else "none")
print("SKIPPED    :", skipped if skipped else "none")
'''

ANALYSE = '''\
# Within-ligand CI is the primary endpoint: a predictor constant within a drug scores exactly
# 0.5000 on it, while pooled CI and uncensored MSE can both be won by such a predictor.
sys.path.insert(0, str(project))
import statistics as st
from src.config import Config
from src.data import processed_csv, resolve_split_column

DATA = project / "data" / "processed"
TUNED = __TUNED__
KMER_TEST = __KMER_TEST__
ESM_MARGIN = {"split_cold_target": None, "split_cold_target_s4002": 0.0526,
              "split_cold_target_s4003": 0.0127, "split_cold_target_s4004": -0.0014}
device = torch.device("cuda")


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


# k-mer within-ligand CI per partition, recomputed here because only pooled figures were saved.
from src.kmer_baseline import kmer_similarity, predict_pairs

targets_table = pd.read_csv(processed_csv(DATA, "davis_targets"),
                            usecols=["target_id", "sequence"], dtype={"target_id": str})
all_pairs = pd.read_csv(processed_csv(DATA, "davis_pairs"),
                        dtype={"ligand_id": str, "target_id": str})
target_row = dict(zip(targets_table.target_id, range(len(targets_table))))
all_pairs["row"] = all_pairs.target_id.map(target_row)
similarity = kmer_similarity(targets_table.sequence, 3)

kmer_within = {}
for split in SPLITS:
    partitions = resolve_split_column(all_pairs, DATA, "davis", split)
    train = all_pairs.loc[partitions == "train"]
    test = all_pairs.loc[partitions == "test"].copy()
    train_by_drug = {d: (g.row.to_numpy(), g.score.to_numpy(dtype=np.float64))
                     for d, g in train.groupby("ligand_id")}
    test["pred"] = predict_pairs(test.ligand_id, test.row.to_numpy(), train_by_drug, similarity,
                                 float(train.score.mean()), TUNED[split]["neighbours"],
                                 TUNED[split]["sharpening"])
    kmer_within[split] = within_ligand(test, "pred")
    print("%-26s k-mer within-ligand CI %.4f" % (split, kmer_within[split]), flush=True)
'''

SCORE = '''\
# Score every finished run, then pair residual against control by seed within each partition.
def predictions_for(run_dir, split):
    """Return the test frame with this run's predictions attached.

    Args:
        run_dir: Directory holding best.pt and config.json.
        split: Split column name.

    Returns:
        Test pair frame carrying a "pred" column. The offset is already inside the loader's
        fourth element, so adding it reproduces the arm's own prediction for either arm.
    """
    from dataclasses import fields as dataclass_fields
    from src.model import DeepDTA
    from src.data import load_data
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
        for drug, protein, scores, offsets in loaders["test"]:
            out.append((model(drug.to(device), protein.to(device)).cpu() + offsets).numpy())
    partitions = resolve_split_column(all_pairs, DATA, "davis", split)
    frame = all_pairs.loc[partitions == "test"].copy()
    frame["pred"] = np.concatenate(out)
    return frame


rows = {}
for phase, residual in (("kmer-residual-phase2", True), ("phase2", False)):
    for path in sorted(Path(ROOT).glob(phase + "/davis/*/seed*/metrics.json")):
        run_dir = path.parent
        split = run_dir.parent.name
        if split not in SPLITS:
            continue
        seed = int(run_dir.name.replace("seed", ""))
        payload = json.loads(path.read_text())
        frame = predictions_for(run_dir, split)
        arm = "residual" if residual else "control"
        rows.setdefault((split, arm), []).append({
            "seed": seed,
            "mse": payload["test"]["all"]["mse"],
            "ci": payload["test"]["all"]["ci"],
            "unc_mse": payload["test"]["uncensored"]["mse"],
            "within": within_ligand(frame, "pred"),
        })
        print("  scored %-22s %-26s seed%d within %.4f"
              % (phase, split, seed, rows[(split, arm)][-1]["within"]), flush=True)

print()
print("%-26s %-9s %-3s %-10s %-10s %-11s %-12s"
      % ("partition", "arm", "n", "test MSE", "test CI", "uncens MSE", "within-lig CI"))
for key in sorted(rows):
    group = sorted(rows[key], key=lambda r: r["seed"])
    print("%-26s %-9s %-3d %-10.4f %-10.4f %-11.4f %-12.4f"
          % (key[0], key[1], len(group), st.mean(r["mse"] for r in group),
             st.mean(r["ci"] for r in group), st.mean(r["unc_mse"] for r in group),
             st.mean(r["within"] for r in group)))

print()
print("===== PRIMARY: residual minus control, paired by seed, per partition =====")
verdict, margins = {}, {}
for split in SPLITS:
    residual = sorted(rows.get((split, "residual"), []), key=lambda r: r["seed"])
    control = sorted(rows.get((split, "control"), []), key=lambda r: r["seed"])
    if len(residual) != 3 or len(control) != 3:
        print("%-26s incomplete: %d residual, %d control" % (split, len(residual), len(control)))
        continue
    print()
    print(split)
    for label, key in (("within-ligand CI", "within"), ("test MSE", "mse"),
                       ("test CI", "ci"), ("uncens MSE", "unc_mse")):
        diffs = [r[key] - c[key] for r, c in zip(residual, control)]
        signs = " ".join("+" if d > 0 else "-" for d in diffs)
        mean = st.mean(diffs)
        t = mean / (st.stdev(diffs) / (len(diffs) ** 0.5)) if st.stdev(diffs) else float("inf")
        print("  %-18s %+8.4f  t=%+6.2f  signs %s" % (label, mean, t, signs))
        if key == "within":
            verdict[split] = mean > 0
            margins[split] = mean
    gap = st.mean(r["within"] for r in residual) - kmer_within[split]
    print("  %-18s %+8.4f  (reported, not a pass condition)" % ("vs k-mer within", gap))

print()
print("===== VERDICT, by the rules fixed before the runs =====")
for split in SPLITS:
    print("  %-26s PRIMARY offset helps the CNN arm: %s"
          % (split, verdict.get(split, "incomplete")))
done = list(verdict.values())
print("  PRIMARY confirmed on both partitions in this kernel:",
      bool(done) and all(done) and len(done) == len(SPLITS))
print()
for split in SPLITS:
    esm = ESM_MARGIN.get(split)
    if esm is None or split not in margins:
        print("  %-26s SECONDARY not applicable (no comparable ESM margin)" % split)
        continue
    delta = abs(margins[split] - esm)
    print("  %-26s SECONDARY |CNN %+0.4f - ESM %+0.4f| = %.4f, within 0.02: %s"
          % (split, margins[split], esm, delta, delta <= 0.02))
'''


def build(slug, splits):
    """Write one kernel directory, its notebook and its metadata.

    Args:
        slug: Kernel slug, which is also the title and the notebook filename.
        splits: Split column names this kernel runs.

    Side Effects:
        Creates kaggle/<slug>/ with the notebook and kernel-metadata.json.
    """
    target = HERE / slug
    target.mkdir(parents=True, exist_ok=True)
    letter = "a" if slug.endswith("15a-davis-cnn-residual") else "b"
    splits_text = " and ".join(s.replace("split_cold_target", "s4001").replace("_s", "s")
                               for s in splits)
    intro = INTRO.format(letter=letter, splits_text=splits_text)
    locate = LOCATE.replace("__SPLITS__", json.dumps(splits))
    analyse = (ANALYSE.replace("__TUNED__", json.dumps(TUNED, indent=0).replace("\n", " "))
               .replace("__KMER_TEST__", json.dumps(KMER_TEST, indent=0).replace("\n", " ")))
    cells = [{"cell_type": "markdown", "metadata": {}, "source": intro.splitlines(keepends=True)}]
    for body in (SETUP, locate, GRID, analyse, SCORE):
        cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                      "outputs": [], "source": body.splitlines(keepends=True)})
    notebook = {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
                "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                            "name": "python3"},
                             "language_info": {"name": "python"}}}
    (target / f"{slug}.ipynb").write_text(json.dumps(notebook, indent=1) + "\n", encoding="utf-8")
    (target / "kernel-metadata.json").write_text(json.dumps({
        "id": f"isaacwjk21/{slug}",
        "title": slug,
        "code_file": f"{slug}.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": "true",
        "enable_gpu": "true",
        "enable_tpu": "false",
        "enable_internet": "false",
        "dataset_sources": ["isaacwjk21/sc4001-project"],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }, indent=2) + "\n", encoding="utf-8")
    print("wrote", target / f"{slug}.ipynb", "cells:", len(cells))


def main():
    """Build both Phase 15 kernels.

    Side Effects:
        Creates one kaggle/<slug>/ directory per entry in KERNELS.
    """
    for slug, splits in KERNELS.items():
        build(slug, splits)


if __name__ == "__main__":
    main()
