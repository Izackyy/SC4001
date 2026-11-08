"""Build the Phase 9-12 Kaggle notebooks: four exploratory grids for the report's discussion.

Phase 8 left a specific question open. The k-mer offset hybrid beat its learned control on two of
three held-out DAVIS cold-target partitions and tied on the third, and the third was the partition
where target similarity was weakest. Two readings survive that: the offset helps in proportion to
how much similarity there is to supply, or it helps in proportion to how censored the labels are
(DAVIS is 70% at the pKd 5.0 floor, and the offset may be acting as a floor prior rather than as a
similarity signal). These four grids separate those, and run the one implemented-but-unrun arm.

| phase | grid | what it decides |
| --- | --- | --- |
| 9 | CensoredMSE vs plain MSE, DAVIS CNN, 4 partitions x 3 seeds | whether respecting the floor fixes the deficit |
| 10 | hybrid vs control, KIBA s4001 (strongest k-mer) x 3 seeds | does the offset work without any censoring at all |
| 11 | hybrid vs control, KIBA s4004 (weakest k-mer) x 3 seeds | and does it fade as similarity fades, as on DAVIS |
| 12 | hybrid vs control, DAVIS mutant split x 3 seeds | the offset's best case: targets are near-copies of training |

These are **exploratory**, and the report must say so. Phase 8 was a single pre-registered test;
running four more grids and keeping what comes out positive is a different activity, and treating
it as confirmatory would inflate the false-positive rate. Each grid still fixes its endpoint and
its predicted direction before the runs, below and in the notebook, so a result that contradicts
the prediction cannot be quietly reinterpreted.

Each kernel stays inside the project's one-hour-per-run budget: a guard skips any run that would
take it past the limit and says which, so a partial grid is visible rather than silent.

Usage:
    uv run python kaggle/_build_phase9to12_notebooks.py
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent

DAVIS_COLD = ["split_cold_target", "split_cold_target_s4002", "split_cold_target_s4003",
              "split_cold_target_s4004"]

SETUP = '''\
import json, os, shutil, subprocess, sys, time
from pathlib import Path
import torch

if not torch.cuda.is_available():
    raise SystemExit("No CUDA device. Set the accelerator to GPU T4 x2 or P100, not TPU or None.")
props = torch.cuda.get_device_properties(0)
print("torch", torch.__version__, "| device", props.name,
      "|", round(props.total_memory / 1e9, 1), "GB | count", torch.cuda.device_count())
KERNEL_STARTED = time.time()
'''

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

DATASET = {dataset!r}
SPLITS = {splits!r}
NEEDS_OFFSETS = {needs_offsets!r}
NEEDS_FLAGS = {needs_flags!r}

# Fail now, loudly, rather than after burning GPU on a missing file or an unknown argument.
help_text = subprocess.run([sys.executable, "src/train.py", "--help"], cwd=project, env=env,
                           capture_output=True, text=True, check=True).stdout
absent = [flag for flag in NEEDS_FLAGS if flag not in help_text]
if absent:
    raise SystemExit("The attached dataset's src/train.py does not accept " + str(absent)
                     + ". Push a newer dataset version before running this kernel.")

processed = project / "data" / "processed"
if NEEDS_OFFSETS:
    missing = [s for s in SPLITS
               if not (processed / (DATASET + "_" + s + "_kmer_offset.npz")).exists()]
    if missing:
        raise SystemExit("No k-mer offsets in the attached dataset for: " + str(missing)
                         + ". Run src/kmer_offsets.py locally and push a new dataset version.")

import numpy as np
import pandas as pd
pairs = pd.read_csv(processed / (DATASET + "_pairs.csv.gz")
                    if (processed / (DATASET + "_pairs.csv.gz")).exists()
                    else processed / (DATASET + "_pairs.csv"))
print("%s: %d pairs, %.1f%% at the censoring floor" % (DATASET, len(pairs),
                                                       100 * pairs.censored.mean()))
if NEEDS_OFFSETS:
    for split in SPLITS:
        with np.load(processed / (DATASET + "_" + split + "_kmer_offset.npz"),
                     allow_pickle=False) as handle:
            offsets = handle["offsets"]
        if offsets.shape != (len(pairs),):
            raise SystemExit(split + " offsets are " + str(offsets.shape) + ", expected "
                             + str((len(pairs),)))
        print("%-26s offsets %s  finite %s" % (split, offsets.shape,
                                               bool(np.isfinite(offsets).all())))
print("flags present:", NEEDS_FLAGS if NEEDS_FLAGS else "none required")
'''

GRID = '''\
# The grid: every split x seed x arm. Arms are (name, extra flags, output root).
ROOT = "/kaggle/working/outputs"
SEEDS = {seeds!r}
EPOCHS = {epochs!r}
BASE_FLAGS = {base_flags!r}
ARMS = {arms!r}
# Measured on this accelerator: about {prior_minutes} min for one run of this grid.
PRIOR_SECONDS = {prior_seconds!r}
BUDGET_SECONDS = {budget_minutes!r} * 60

GRID = [(split, seed, arm) for split in SPLITS for seed in SEEDS for arm in ARMS]

status, skipped = [], []
for split, seed, arm in GRID:
    name, extra, _root = arm
    elapsed = time.time() - KERNEL_STARTED
    done = [row[4] for row in status if row[3] == 0]
    projected = max(done) if done else PRIOR_SECONDS
    if elapsed + projected > BUDGET_SECONDS:
        skipped.append((split, seed, name))
        print("SKIPPING " + split + " seed" + str(seed) + " " + name + ": projected "
              + format(projected / 60, ".1f") + " min would exceed the "
              + format(BUDGET_SECONDS / 60, ".0f") + " min guard ("
              + format(elapsed / 60, ".1f") + " min used)", flush=True)
        continue
    command = [sys.executable, "src/train.py", "--dataset", DATASET, "--split", split,
               "--seed", str(seed), "--max-epochs", str(EPOCHS), "--patience", str(EPOCHS),
               "--resume"] + list(BASE_FLAGS) + list(extra)
    print()
    print("===== " + name + " " + split + " seed" + str(seed) + " ("
          + str(EPOCHS) + " epochs, no early stop) =====", flush=True)
    t0 = time.time()
    run = subprocess.run(command, cwd=project, env=dict(env, SC4001_OUTPUT_ROOT=ROOT),
                         check=False)
    wall = time.time() - t0
    status.append((split, seed, name, run.returncode, wall))
    print("----- rc=" + str(run.returncode) + " wall=" + format(wall / 60, ".1f") + " min ("
          + format(wall / EPOCHS, ".2f") + " s/epoch) -----", flush=True)

print()
print("Grid wall time", format((time.time() - KERNEL_STARTED) / 60, ".1f"), "min since start")
for split, seed, name, rc, wall in status:
    print("  %-26s seed%d %-9s rc=%d %6.1f min" % (split, seed, name, rc, wall / 60))
failed = [row for row in status if row[3] != 0]
print("FAILED RUNS:", failed if failed else "none")
print("SKIPPED    :", skipped if skipped else "none")
'''

SCORE = '''\
# Score every finished run, then pair the two arms by seed within each split.
sys.path.insert(0, str(project))
import statistics as st
from dataclasses import fields as dataclass_fields
from src.config import Config
from src.data import load_data, processed_csv, resolve_split_column
from src.model import DeepDTA

DATA = project / "data" / "processed"
PRIMARY = {primary!r}
PRIMARY_LABEL = {primary_label!r}
PRIMARY_BETTER_IS_HIGHER = {primary_higher!r}
PREDICTION = {prediction!r}
# Tuned (neighbours, sharpening) per split, so the k-mer reference row can be recomputed here.
# Empty means this grid has no k-mer reference to report.
TUNED = {tuned!r}
device = torch.device("cuda")

all_pairs = pd.read_csv(processed_csv(DATA, DATASET + "_pairs"),
                        dtype={{"ligand_id": str, "target_id": str}})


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


def predictions_for(run_dir, split):
    """Return the test frame with this run's predictions attached.

    Args:
        run_dir: Directory holding best.pt and config.json.
        split: Split column name.

    Returns:
        Test pair frame carrying a "pred" column.
    """
    saved = json.loads((run_dir / "config.json").read_text())
    names = {{f.name for f in dataclass_fields(Config)}}
    config = Config(**{{k: tuple(v) if isinstance(v, list) else v
                        for k, v in saved.items() if k in names}})
    loaders, vocab = load_data(config, DATA)
    model = DeepDTA(len(vocab["smiles"]) + 1, len(vocab["protein"]) + 1, config).to(device)
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device,
                                     weights_only=True))
    model.eval()
    out = []
    with torch.no_grad():
        # PairDataset yields five tensors: the fifth is the censor flag, unused for scoring.
        for drug, protein, scores, offsets, _censored in loaders["test"]:
            out.append((model(drug.to(device), protein.to(device)).cpu() + offsets).numpy())
    partitions = resolve_split_column(all_pairs, DATA, DATASET, split)
    frame = all_pairs.loc[partitions == "test"].copy()
    frame["pred"] = np.concatenate(out)
    return frame


kmer_within = {{}}
if TUNED:
    from src.kmer_baseline import kmer_similarity, predict_pairs
    targets_table = pd.read_csv(processed_csv(DATA, DATASET + "_targets"),
                                usecols=["target_id", "sequence"], dtype={{"target_id": str}})
    target_row = dict(zip(targets_table.target_id, range(len(targets_table))))
    all_pairs["row"] = all_pairs.target_id.map(target_row)
    similarity = kmer_similarity(targets_table.sequence, 3)
    for split in SPLITS:
        partitions = resolve_split_column(all_pairs, DATA, DATASET, split)
        train = all_pairs.loc[partitions == "train"]
        test = all_pairs.loc[partitions == "test"].copy()
        train_by_drug = {{d: (g.row.to_numpy(), g.score.to_numpy(dtype=np.float64))
                          for d, g in train.groupby("ligand_id")}}
        test["pred"] = predict_pairs(test.ligand_id, test.row.to_numpy(), train_by_drug,
                                     similarity, float(train.score.mean()),
                                     TUNED[split]["neighbours"], TUNED[split]["sharpening"])
        kmer_within[split] = within_ligand(test, "pred")
        print("%-26s k-mer within-ligand CI %.4f  (recomputed here; the float32 similarity matmul"
              " makes this machine-dependent at the 0.005 level)"
              % (split, kmer_within[split]), flush=True)

rows = {{}}
for name, _extra, root in ARMS:
    for path in sorted(Path(ROOT).glob(root + "/" + DATASET + "/*/seed*/metrics.json")):
        run_dir = path.parent
        split = run_dir.parent.name
        if split not in SPLITS:
            continue
        seed = int(run_dir.name.replace("seed", ""))
        payload = json.loads(path.read_text())
        frame = predictions_for(run_dir, split)
        rows.setdefault((split, name), []).append({{
            "seed": seed,
            "mse": payload["test"]["all"]["mse"],
            "ci": payload["test"]["all"]["ci"],
            "unc_mse": payload["test"]["uncensored"]["mse"],
            "within": within_ligand(frame, "pred"),
        }})
        print("  scored %-20s %-26s seed%d within %.4f"
              % (name, split, seed, rows[(split, name)][-1]["within"]), flush=True)

print()
print("%-26s %-9s %-3s %-10s %-10s %-11s %-12s"
      % ("split", "arm", "n", "test MSE", "test CI", "uncens MSE", "within-lig CI"))
for key in sorted(rows):
    group = sorted(rows[key], key=lambda r: r["seed"])
    print("%-26s %-9s %-3d %-10.4f %-10.4f %-11.4f %-12.4f"
          % (key[0], key[1], len(group), st.mean(r["mse"] for r in group),
             st.mean(r["ci"] for r in group), st.mean(r["unc_mse"] for r in group),
             st.mean(r["within"] for r in group)))

treatment, control = ARMS[0][0], ARMS[1][0]
print()
print("===== PRIMARY: " + treatment + " minus " + control
      + ", paired by seed, per split =====")
print("Predicted before the runs: " + PREDICTION)
print("Primary endpoint: " + PRIMARY_LABEL + ", better is "
      + ("higher" if PRIMARY_BETTER_IS_HIGHER else "lower"))
verdict = {{}}
for split in SPLITS:
    first = sorted(rows.get((split, treatment), []), key=lambda r: r["seed"])
    second = sorted(rows.get((split, control), []), key=lambda r: r["seed"])
    if len(first) != len(SEEDS) or len(second) != len(SEEDS):
        print("%-26s incomplete: %d %s, %d %s"
              % (split, len(first), treatment, len(second), control))
        continue
    print()
    print(split)
    for label, key in (("within-ligand CI", "within"), ("test MSE", "mse"),
                       ("test CI", "ci"), ("uncens MSE", "unc_mse")):
        diffs = [a[key] - b[key] for a, b in zip(first, second)]
        signs = " ".join("+" if d > 0 else "-" for d in diffs)
        mean = st.mean(diffs)
        spread = st.stdev(diffs) if len(diffs) > 1 else 0.0
        t = mean / (spread / (len(diffs) ** 0.5)) if spread else float("inf")
        marker = "  <-- PRIMARY" if key == PRIMARY else ""
        print("  %-18s %+8.4f  t=%+6.2f  signs %s%s" % (label, mean, t, signs, marker))
        if key == PRIMARY:
            verdict[split] = mean > 0 if PRIMARY_BETTER_IS_HIGHER else mean < 0
    if split in kmer_within:
        gap = st.mean(a["within"] for a in first) - kmer_within[split]
        print("  %-18s %+8.4f  (reported, not a pass condition)" % ("vs k-mer within", gap))

print()
print("===== READING, by the endpoint fixed before the runs =====")
for split in SPLITS:
    print("  %-26s %s better than %s on %s: %s"
          % (split, treatment, control, PRIMARY_LABEL, verdict.get(split, "incomplete")))
print()
print("  EXPLORATORY GRID. The splits are the replication units, not the seeds. This grid was")
print("  not pre-registered as a confirmatory test and must not be reported as one; it fixes an")
print("  endpoint and a predicted direction only so a surprise cannot be reinterpreted after")
print("  the fact.")
'''

PHASE9 = """\
# SC4001 Phase 9: does a censoring-aware loss fix the cold-target deficit?

Accelerator **GPU**, internet off. Code and tables come from `isaacwjk21/sc4001-project`.

## The question

69.6% of DAVIS cold-target **training** labels are not measurements. They are the statement
"pKd <= 5.0" stored as the number 5.0. Plain MSE punishes the model for predicting below 5.0 on
those pairs, so it is trained to pile predictions onto the floor -- which is one candidate
explanation for the whole cold-target deficit. `--censored-loss` replaces the objective with
CensoredMSE (Svensson et al. 2024, arXiv 2409.04313): a left-censored pair contributes zero error
once the prediction is at or below the floor. It is implemented, unit-checked and has never been
run on a GPU.

> **RQ.** Does training with CensoredMSE instead of plain MSE improve a DeepDTA CNN's predictions
> on unseen targets, and in particular on the *measured* readings rather than the floor?

## Endpoint and predicted direction, fixed before the runs

* **Primary.** Paired-by-seed CensoredMSE minus plain on **uncensored test MSE**, the view that
  excludes the floor, per partition. Lower is better, so the difference should be **negative**.
  This is the endpoint the loss is designed to move: it stops the floor dragging the fit.
* **Predicted, and stated now so it cannot be spun later.** Full test MSE should get **worse**
  (positive difference). CensoredMSE charges nothing for predicting below 5.0, so predictions
  drift below the floor, and full MSE scores those as errors against a 5.0 that was never a
  measurement. A result where full MSE improves too would be surprising and would need a
  different explanation than "the loss works".
* **Secondary.** Within-ligand CI, the project's primary ordering endpoint, which a protein-blind
  predictor scores exactly 0.5 on.
* Four partitions, three seeds each, CNN encoder, no early stop so both arms see identical
  compute. The **four partitions** are the replication units.

## Why the CNN and not the hybrid

The censoring question is about the objective, so it belongs on the plainest arm. Stacking it on
the k-mer hybrid would confound the loss with the offset, and the offset itself may already be
acting as a floor prior -- which is exactly what Phases 10 and 11 test on a dataset with no
censoring at all.
"""

PHASE10 = """\
# SC4001 Phase 10: does the hybrid work with no censoring at all? KIBA, strongest partition

Accelerator **GPU**, internet off. Code, tables, frozen ESM-2 embeddings and the precomputed
out-of-fold k-mer offsets come from `isaacwjk21/sc4001-project`.

## The question

Phase 8 left two readings of the hybrid alive. Either the k-mer offset supplies **target
similarity**, and helps in proportion to how much similarity there is, or it supplies a **floor
prior** and helps in proportion to how censored the labels are. DAVIS cannot separate them: its
partitions vary in similarity *and* it is 70% censored throughout.

KIBA separates them cleanly. Its `censored` column is **all zeros** -- there is no floor to put a
prior on. If the hybrid still beats its learned control here, the offset is carrying similarity.
If it collapses, the DAVIS result was about censoring.

> **RQ.** On a dataset with no censored labels, does supplying measurement-based target similarity
> as an offset still beat a learned protein encoder on unseen targets?

This kernel runs the partition where the k-mer lookup is **strongest** (test MSE 0.2788 of the
four KIBA cold-target partitions). Phase 11 runs the weakest, 0.3999, and the pair of them says
whether the DAVIS similarity gradient reappears on a dataset with no censoring.

## Endpoint and predicted direction, fixed before the runs

* **Primary.** Paired-by-seed hybrid minus control on **within-ligand CI**. Higher is better, so
  the difference should be **positive** here -- this is the strong-similarity partition.
* **Predicted.** Positive on this partition and near zero on Phase 11's, mirroring DAVIS s4002
  (+0.0526) against s4004 (-0.0014). The prediction is about the *pattern across the pair*, so
  Phases 10 and 11 must be read together.
* **Secondary.** Paired test MSE and uncensored MSE. On KIBA these two coincide, since nothing is
  censored -- which is itself the point of running here.
* **Reported, not a pass condition.** Hybrid minus the k-mer lookup.
* The leakage guard was re-checked when these offsets were built: out-of-fold training MSE 0.3601
  against test 0.3095, far from in-sample 0.0007.
"""

PHASE11 = """\
# SC4001 Phase 11: the same question on KIBA's weakest partition

Accelerator **GPU**, internet off. Code, tables, frozen ESM-2 embeddings and the precomputed
out-of-fold k-mer offsets come from `isaacwjk21/sc4001-project`.

## The question

This is the second half of Phase 10 and is meaningless alone. Phase 10 runs the KIBA cold-target
partition where the k-mer lookup is strongest (test MSE 0.2788); this one runs the weakest
(0.3999). KIBA has **no censored labels**, so neither kernel can be explained by a floor prior.

> **RQ.** Does the hybrid's advantage fade as target similarity weakens, on a dataset where
> censoring cannot be the cause?

## Endpoint and predicted direction, fixed before the runs

* **Primary.** Paired-by-seed hybrid minus control on **within-ligand CI**, higher is better.
* **Predicted.** **Near zero or negative here**, against a positive Phase 10. That is the DAVIS
  pattern (s4002 +0.0526, s4004 -0.0014) reproduced on a dataset with nothing censored, and it
  would pin the mechanism to similarity rather than to the floor. A large positive difference here
  would **contradict** the similarity story and is the outcome that would force a rethink.
* **Secondary.** Paired test MSE and uncensored MSE, which coincide on KIBA.
* **Reported, not a pass condition.** Hybrid minus the k-mer lookup.
* Leakage guard when these offsets were built: out-of-fold training MSE 0.3587 against test
  0.3999, far from in-sample 0.0010.
"""

PHASE12 = """\
# SC4001 Phase 12: the offset's best case -- mutant targets are near-copies of training targets

Accelerator **GPU**, internet off. Code, tables, frozen ESM-2 embeddings and the precomputed
out-of-fold k-mer offsets come from `isaacwjk21/sc4001-project`.

## The question

Every cold-target partition so far asked the model about proteins it had never seen. The mutant
split asks something different: the held-out targets are **point mutants of training targets**, so
3-mer similarity to training is near-maximal by construction. If the offset's value really tracks
available similarity, this is where it should help most -- the mirror image of DAVIS s4004, where
it helped not at all.

The k-mer lookup alone, tuned on this split's validation set (neighbours 20, sharpening 8),
already reaches **within-ligand CI 0.8358** with test MSE 0.3210. That is a high bar and it is the
point: it shows how much of the mutant task is solved by sequence similarity with nothing learned.

> **RQ.** On held-out point mutants of training targets, does the offset hybrid beat a learned
> protein encoder, and does it approach the similarity ceiling the lookup already reaches?

## Endpoint and predicted direction, fixed before the runs

* **Primary.** Paired-by-seed hybrid minus control on **within-ligand CI**, higher is better.
  Predicted **positive, and larger than any cold-target partition's margin**, because similarity
  is maximal here.
* **Secondary.** Paired test MSE and uncensored MSE.
* **Reported, not a pass condition.** Hybrid minus the k-mer lookup. A hybrid that cannot beat the
  lookup even here, where similarity is maximal, would say the learned correction adds nothing on
  top of the offset anywhere.
* Leakage guard when these offsets were built: out-of-fold training MSE 0.3029 against test
  0.3210, far from in-sample 0.0001 -- a wide margin, as it must be when training and test targets
  differ by single residues.
* One split, three seeds. A single split is one replication unit, so this is a **direction check**,
  not evidence of generality.
"""

PHASE9B = """\
# SC4001 Phase 9b: the censoring question again, on the encoder that fits the budget

Accelerator **GPU**, internet off. Code and tables come from `isaacwjk21/sc4001-project`.

## Why this kernel exists

Phase 9 asked the same question on the **CNN** encoder and only 3 of its 24 runs finished. A CNN
run takes 13.5 min, not the 1.8 min the guard was seeded with: the CNN convolves every protein
sequence up to 1000 residues on every epoch, while the frozen-ESM arm reads a precomputed 1280-dim
vector and does no protein convolution at all -- about 8.5x the cost per epoch. The guard did its
job and skipped 21 runs loudly, but the grid was unaffordable as designed, and 24 CNN runs would
need 5.6 h against this project's one-hour-per-run budget.

So the grid moves to the frozen-ESM encoder at projection width 96. That keeps what the comparison
needs -- no k-mer offset, so the loss is not confounded with the offset -- and costs about 1.9 min
a run. The three finished CNN runs are kept as a partial record and are **not** read as a result:
they yield one complete censored/plain pair, on one partition, which is not a comparison.

## The question, unchanged

69.6% of DAVIS cold-target **training** labels are not measurements. They are "pKd <= 5.0" stored
as 5.0. Plain MSE punishes the model for predicting below the floor on those pairs, so it is
trained to pile predictions onto it. `--censored-loss` replaces the objective with CensoredMSE
(Svensson et al. 2024, arXiv 2409.04313): a left-censored pair contributes zero error once the
prediction is at or below the floor.

> **RQ.** Does training with CensoredMSE instead of plain MSE improve predictions on unseen
> targets, and in particular on the *measured* readings rather than the floor?

## Endpoint and predicted direction, fixed before the runs

* **Primary.** Paired-by-seed CensoredMSE minus plain on **uncensored test MSE**, per partition.
  Lower is better, so the difference should be **negative**.
* **Predicted, stated now so it cannot be spun later.** Full test MSE should get **worse**
  (positive). CensoredMSE charges nothing for predicting below 5.0, so predictions drift below the
  floor and full MSE scores those as errors against a 5.0 that was never a measurement.
* **Secondary.** Within-ligand CI, which a protein-blind predictor scores exactly 0.5 on.
* Four partitions, three seeds, no early stop so both arms see identical compute. The **four
  partitions** are the replication units.
"""

ESM96 = ["--protein-encoder", "esm", "--esm-proj-dim", "96"]
HYBRID_ARMS = [("hybrid", ["--kmer-residual"], "kmer-residual-esm"), ("control", [], "esm")]

EXPERIMENTS = [
    {
        "slug": "sc4001-phase9-davis-censored-loss", "intro": PHASE9,
        "dataset": "davis", "splits": DAVIS_COLD, "seeds": (4001, 4002, 4003),
        "epochs": 100, "base_flags": [],
        "arms": [("censored", ["--censored-loss"], "censored-loss-phase2"),
                 ("plain", [], "phase2")],
        "needs_offsets": False, "needs_flags": ["--censored-loss"],
        "prior_seconds": 110.0, "budget_minutes": 50, "prior_minutes": "1.8",
        "primary": "unc_mse", "primary_label": "uncensored test MSE", "primary_higher": False,
        "prediction": "uncensored MSE falls (negative), while full MSE RISES (positive) because "
                      "CensoredMSE charges nothing for predicting below the 5.0 floor",
        "tuned": {},
    },
    {
        "slug": "sc4001-phase9b-davis-censored-loss-esm", "intro": PHASE9B,
        "dataset": "davis", "splits": DAVIS_COLD, "seeds": (4001, 4002, 4003),
        "epochs": 100, "base_flags": ESM96,
        "arms": [("censored", ["--censored-loss"], "censored-loss-esm"),
                 ("plain", [], "esm")],
        "needs_offsets": False, "needs_flags": ["--censored-loss"],
        "prior_seconds": 125.0, "budget_minutes": 52, "prior_minutes": "1.9",
        "primary": "unc_mse", "primary_label": "uncensored test MSE", "primary_higher": False,
        "prediction": "uncensored MSE falls (negative), while full MSE RISES (positive) because "
                      "CensoredMSE charges nothing for predicting below the 5.0 floor",
        "tuned": {},
    },
    {
        "slug": "sc4001-phase10-kiba-hybrid-strong", "intro": PHASE10,
        "dataset": "kiba", "splits": ["split_cold_target"], "seeds": (4001, 4002, 4003),
        "epochs": 100, "base_flags": ESM96, "arms": HYBRID_ARMS,
        "needs_offsets": True, "needs_flags": ["--kmer-residual"],
        "prior_seconds": 420.0, "budget_minutes": 55, "prior_minutes": "7",
        "primary": "within", "primary_label": "within-ligand CI", "primary_higher": True,
        "prediction": "positive here, the strong-similarity KIBA partition, with Phase 11's "
                      "weakest partition near zero; KIBA has no censoring, so a positive result "
                      "here cannot be a floor prior",
        "tuned": {"split_cold_target": {"neighbours": 20, "sharpening": 4}},
    },
    {
        "slug": "sc4001-phase11-kiba-hybrid-weak", "intro": PHASE11,
        "dataset": "kiba", "splits": ["split_cold_target_s4004"], "seeds": (4001, 4002, 4003),
        "epochs": 100, "base_flags": ESM96, "arms": HYBRID_ARMS,
        "needs_offsets": True, "needs_flags": ["--kmer-residual"],
        "prior_seconds": 420.0, "budget_minutes": 55, "prior_minutes": "7",
        "primary": "within", "primary_label": "within-ligand CI", "primary_higher": True,
        "prediction": "near zero or negative here, against a positive Phase 10; a large positive "
                      "would contradict the similarity explanation",
        "tuned": {"split_cold_target_s4004": {"neighbours": 50, "sharpening": 4}},
    },
    {
        "slug": "sc4001-phase12-davis-mutant-hybrid", "intro": PHASE12,
        "dataset": "davis", "splits": ["split_mutant"], "seeds": (4001, 4002, 4003),
        "epochs": 100, "base_flags": ESM96, "arms": HYBRID_ARMS,
        "needs_offsets": True, "needs_flags": ["--kmer-residual"],
        "prior_seconds": 110.0, "budget_minutes": 40, "prior_minutes": "1.8",
        "primary": "within", "primary_label": "within-ligand CI", "primary_higher": True,
        "prediction": "positive and larger than any cold-target margin, because mutant targets "
                      "are near-copies of training targets and similarity is maximal",
        "tuned": {"split_mutant": {"neighbours": 20, "sharpening": 8}},
    },
]


def build(spec):
    """Write one kernel directory, notebook and metadata.

    Args:
        spec: One entry of EXPERIMENTS.

    Side Effects:
        Creates kaggle/<slug>/ with the notebook and kernel-metadata.json.
    """
    target = HERE / spec["slug"]
    target.mkdir(parents=True, exist_ok=True)
    bodies = [
        SETUP,
        LOCATE.format(dataset=spec["dataset"], splits=spec["splits"],
                      needs_offsets=spec["needs_offsets"], needs_flags=spec["needs_flags"]),
        GRID.format(seeds=spec["seeds"], epochs=spec["epochs"],
                    base_flags=spec["base_flags"], arms=spec["arms"],
                    prior_seconds=spec["prior_seconds"], prior_minutes=spec["prior_minutes"],
                    budget_minutes=spec["budget_minutes"]),
        SCORE.format(primary=spec["primary"], primary_label=spec["primary_label"],
                     primary_higher=spec["primary_higher"], prediction=spec["prediction"],
                     tuned=spec["tuned"]),
    ]
    cells = [{"cell_type": "markdown", "metadata": {},
              "source": spec["intro"].splitlines(keepends=True)}]
    for body in bodies:
        cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                      "outputs": [], "source": body.splitlines(keepends=True)})
    notebook = {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
                "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                            "name": "python3"},
                             "language_info": {"name": "python"}}}
    (target / f"{spec['slug']}.ipynb").write_text(json.dumps(notebook, indent=1) + "\n",
                                                  encoding="utf-8")
    (target / "kernel-metadata.json").write_text(json.dumps({
        "id": f"isaacwjk21/{spec['slug']}",
        "title": spec["slug"],
        "code_file": f"{spec['slug']}.ipynb",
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
    runs = len(spec["splits"]) * len(spec["seeds"]) * len(spec["arms"])
    print("wrote %-40s %2d runs, %d min guard" % (spec["slug"], runs, spec["budget_minutes"]))


def main():
    """Write all four kernel directories."""
    for spec in EXPERIMENTS:
        build(spec)


if __name__ == "__main__":
    main()
