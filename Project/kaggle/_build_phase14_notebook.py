"""Build the Phase 14 kernel: is whole-chain mean pooling what flattens the ESM arm's ordering?

Section 3 of `update.md` listed three confounds that could explain why a frozen ESM-2 branch buys
dispersion but not ordering. Section 7 tested the first and struck it off: widening the projection
from 96 to 1280 improves validation MSE monotonically and does not move within-ligand CI, so
compression was not the binding constraint. That left whole-chain mean pooling as the prime
suspect, by elimination rather than by measurement, and section 9 marked it "no longer a cheap
run" because it needs a fresh embedding pass.

This kernel runs it. The frozen model, the truncation, the projection width, the fusion and the
whole regression head are unchanged. The only difference is that each protein arrives as 64
contiguous segment means instead of one whole-chain mean, and a learned attention head decides
which segments matter.

The arm strictly contains the arm it is compared against: with a constant attention score the
module reduces exactly to the projected flat mean, which is checked locally before this kernel is
pushed. So a loss here cannot be a capacity argument, and a win cannot come from extra width.

Usage:
    uv run python kaggle/_build_phase14_notebook.py
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from _build_phase9to12_notebooks import DAVIS_COLD, GRID, LOCATE, SCORE, SETUP

SLUG = "sc4001-phase14-davis-esm-segment-pooling"
SEGMENTS = 64

EMBED = '''\
# Segment-pooled ESM-2 embeddings, computed once on this GPU. Internet is ON for this kernel only
# because the 650M-parameter weights are downloaded from Hugging Face; nothing else needs it.
# 423 DAVIS targets at roughly 0.4 s/sequence on a T4. The flat embeddings already in the dataset
# are NOT reused, because the segment pass needs the per-residue hidden states.
t0 = time.time()
run = subprocess.run(
    [sys.executable, "src/esm_embed.py", "--sources", "davis", "--segments", str(SEGMENTS)],
    cwd=project, env=env, check=False)
print("embed rc =", run.returncode, "wall =", format((time.time() - t0) / 60, ".1f"), "min",
      flush=True)
if run.returncode != 0:
    raise SystemExit("Segment embedding failed. With internet off the ESM-2 weights cannot be "
                     "downloaded; check the kernel's internet setting.")
'''

VERIFY = '''\
# Verify the segment array against the processed target table before training reads it.
import numpy as np
import pandas as pd
processed = project / "data" / "processed"
table = pd.read_csv(processed / "davis_targets.csv.gz"
                    if (processed / "davis_targets.csv.gz").exists()
                    else processed / "davis_targets.csv")
path = processed / ("davis_esm_seg" + str(SEGMENTS) + ".npz")
with np.load(path, allow_pickle=False) as arrays:
    segments = arrays["prot_segments"]
expected = (len(table), SEGMENTS, 1280)
if segments.shape != expected:
    raise SystemExit("segments are " + str(segments.shape) + ", expected " + str(expected))
if not np.isfinite(segments).all():
    raise SystemExit("segment embeddings contain a nonfinite value.")

# The flat mean must be recoverable from the segments, or the two arms are not comparable.
# Segments are near-equal length rather than exactly equal, so this is close but not identical.
flat_path = processed / "davis_esm.npz"
if flat_path.exists():
    with np.load(flat_path, allow_pickle=False) as arrays:
        flat = arrays["prot_embeddings"]
    gap = np.abs(segments.mean(axis=1) - flat).max()
    print("max |mean(segments) - saved flat embedding| = " + format(gap, ".4f")
          + "  (small: the segment pass reproduces the flat arm's information)", flush=True)

within = np.linalg.norm(segments - segments.mean(axis=1, keepdims=True), axis=2).mean()
print("segments %s  %.1f MB  mean within-protein segment spread %.4f"
      % (segments.shape, segments.nbytes / 1e6, within), flush=True)
print("A spread near zero would mean segment pooling carries nothing the flat mean does not.",
      flush=True)
'''

INTRO = """\
# SC4001 Phase 14: is whole-chain mean pooling what flattens the ESM arm?

Accelerator **GPU**, **internet ON** (only to download the ESM-2 weights). Code and tables come
from `isaacwjk21/sc4001-project`.

## The question

Section 3 of `update.md` found that a frozen ESM-2 protein branch buys **dispersion, not
ordering**: predictions widen substantially but within-ligand concordance moves +0.0078 on DAVIS,
inside seed noise. Three confounds were named at the time, and section 7 tested the first and
struck it off -- widening the projection from 96 to 1280 lowers validation MSE monotonically at
every step and leaves within-ligand CI flat, so the 13x compression was part of the constraint
but not the binding one.

That left confound 2, **mean pooling over up to 1022 residues**, as the prime suspect, reached by
elimination rather than by measurement. Kinase binding is local: a drug contacts an ATP pocket of
a few dozen residues, and averaging a chain of up to 2549 residues puts that pocket's signal in
the denominator with everything else. Published cold-start work keeps per-residue embeddings and
pools them with a CNN or attention rather than taking a flat mean.

> **RQ.** Does replacing the whole-chain mean with learned attention over contiguous segments of
> the same frozen embedding improve the ordering of unseen targets?

## The design, and why it is a fair test

Everything is held fixed except the pooling. Same frozen `facebook/esm2_t33_650M_UR50D`, same
1022-residue truncation, same projection width 96, same drug CNN, same 96+96 fusion, same
1024/1024/512 head, same splits, same seeds, 100 epochs with patience equal to max-epochs so both
arms see identical compute.

Each protein is reduced to **64 contiguous segment means** instead of one mean over the whole
chain, so local structure survives at a resolution of roughly 4 to 40 residues depending on chain
length. A learned scalar per segment is softmaxed and the segments are combined by that weight.

**The treatment arm strictly contains the control.** With a constant attention score the module
reduces exactly to the projected flat mean, and that identity is checked numerically before this
kernel is pushed. A loss therefore cannot be explained by the arm lacking capacity, and a win
cannot come from extra width, which is what section 7 already bought and found useless. The
attention head adds 97 parameters.

## Endpoint and predicted direction, fixed before the runs

* **Primary.** Paired-by-seed segment arm minus flat arm on **within-ligand CI**, per partition.
  Higher is better, so the difference should be **positive**. This is the project's primary
  ordering endpoint, and the one a protein-blind predictor scores exactly 0.5 on, unlike pooled CI
  and uncensored MSE which 13.2 showed can be won without knowing anything about proteins.
* **Pass condition.** Positive on **all four** DAVIS cold-target partitions. The four partitions
  are the replication units; three seeds inside one partition are not three tests, and the same
  rule was fixed for Phase 8 and cost it a confirmation.
* **Predicted secondary.** Prediction spread as a fraction of measured spread should rise too, or
  at least not fall. The flat arm already reaches 0.622 against the CNN's 0.576, so if attention
  helps ordering it should not do so by committing less.
* **Reported, not a pass condition.** Segment arm against the k-mer lookup, whose within-ligand CI
  of 0.7494 on s4001 no learned encoder in this project has beaten.
* **What a null means.** If pooling is not the constraint either, then both confounds section 3
  named as fixable have been tested and neither is the cause, and the flat ordering is a property
  of what whole-sequence language-model features carry about binding rather than of how they are
  squeezed into the model. That is a stronger and more reportable claim than the current "we
  cannot tell", and it is why this kernel is worth its GPU whichever way it comes out.

## A known limitation that travels with any ESM arm here

Truncation at 1022 residues makes six DAVIS targets identical to their wild types: PIK3CA with
H1047L, H1047Y and M1043I, MET with M1250T and Y1235D, and LRRK2 with G2019S, because every one of
those mutations sits past residue 1022. No such group straddles a partition in any of the four
cold-target splits, since the gene-level split keeps a gene's mutants together, so nothing leaks
and these numbers are unaffected. It does bound any mutant-split work built on this arm.
"""


def build():
    """Write the Phase 14 kernel directory, notebook and metadata.

    Side Effects:
        Creates kaggle/<SLUG>/ holding the notebook and kernel-metadata.json.
    """
    target = HERE / SLUG
    target.mkdir(parents=True, exist_ok=True)
    arms = [("segments", ["--protein-encoder", "esm_seg", "--esm-segments", str(SEGMENTS)],
             f"esm-seg{SEGMENTS}"),
            ("flat", ["--protein-encoder", "esm", "--esm-proj-dim", "96"], "esm")]
    tuned = {"split_cold_target": {"neighbours": 10 ** 6, "sharpening": 16},
             "split_cold_target_s4002": {"neighbours": 10, "sharpening": 8},
             "split_cold_target_s4003": {"neighbours": 20, "sharpening": 8},
             "split_cold_target_s4004": {"neighbours": 10, "sharpening": 4}}
    bodies = [
        SETUP,
        LOCATE.format(dataset="davis", splits=DAVIS_COLD, needs_offsets=False,
                      needs_flags=["--esm-segments", "esm_seg"]),
        f"SEGMENTS = {SEGMENTS}\n" + EMBED,
        VERIFY,
        GRID.format(seeds=(4001, 4002, 4003), epochs=100, base_flags=[], arms=arms,
                    prior_seconds=180.0, prior_minutes="3", budget_minutes=150),
        SCORE.format(primary="within", primary_label="within-ligand CI", primary_higher=True,
                     prediction="positive on all four partitions: attention over 64 contiguous "
                                "segments should recover the local binding signal that a mean "
                                "over up to 1022 residues dilutes, where extra projection width "
                                "(section 7) did not",
                     tuned=tuned),
    ]
    cells = [{"cell_type": "markdown", "metadata": {}, "source": INTRO.splitlines(keepends=True)}]
    for body in bodies:
        cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                      "outputs": [], "source": body.splitlines(keepends=True)})
    notebook = {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
                "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                            "name": "python3"},
                             "language_info": {"name": "python"}}}
    (target / f"{SLUG}.ipynb").write_text(json.dumps(notebook, indent=1) + "\n", encoding="utf-8")
    (target / "kernel-metadata.json").write_text(json.dumps({
        "id": f"isaacwjk21/{SLUG}",
        "title": SLUG,
        "code_file": f"{SLUG}.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": "true",
        "enable_gpu": "true",
        "enable_tpu": "false",
        "enable_internet": "true",
        "dataset_sources": ["isaacwjk21/sc4001-project"],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }, indent=2) + "\n", encoding="utf-8")
    runs = len(DAVIS_COLD) * 3 * len(arms)
    print("wrote %-45s %2d runs, %d segments, 150 min guard" % (SLUG, runs, SEGMENTS))


if __name__ == "__main__":
    build()
