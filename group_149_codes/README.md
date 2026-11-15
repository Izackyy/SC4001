# SC4001 Group 149 — code and reproduction instructions

Isaac Wong Jia Kai (U2321120J). Accompanies the report *DAVIS and KIBA Drug-Target Binding*.

Cold-target drug–target affinity regression on DAVIS and KIBA: a DeepDTA baseline, a frozen
ESM-2 protein arm, adversarial domain adaptation, a parameter-free k-mer similarity lookup, a
residual hybrid of the two, and a censoring-aware loss. Every test protein is absent from
training.

---

## 1. Contents

| Path | What it holds |
| --- | --- |
| `src/` | The pipeline. Data loading, models, the two training entry points, the k-mer baseline and its offsets, ESM embedding, mutant evaluation, metrics, unit tests. |
| `analysis/` | Post-hoc studies run on finished checkpoints and metrics: endpoint controls, homology bands, the mutant mechanism, KIBA hybrid scoring. |
| `notebooks/` | `01_data.ipynb` builds every input from the raw files. `02`–`04` are the local baseline, external-kinase probe and split-seed studies. `kaggle_phase2_gpu.ipynb` is the executed notebook pulled back from Kaggle, so its saved outputs are the record of what ran. |
| `kaggle/` | One directory per GPU run: the notebook that ran and the `kernel-metadata.json` it was pushed with. `_build_phase*.py` generate those notebooks rather than hand-editing JSON. |
| `figures/make_report_figures.py` | Builds the report's Figure 1 from `outputs/endpoint-controls/all_partitions.csv`, so the figure cannot drift from the artefact. |
| `report/build_report.py` | Generates the submitted `.docx` body. Every sentence, table cell and caption is a literal string in this file. |
| `jobs/` | Two Slurm scripts from an earlier cluster attempt. Kept for completeness; the reported runs are the Kaggle ones. |
| `outputs/` | The two small analysis artefacts the report reads directly, so `figures/` and the Section 6.2 and 6.6 numbers can be checked without a GPU. |
| `pyproject.toml`, `uv.lock` | Pinned dependencies. |

Every module carries a docstring stating its contract, and every function and class carries one
giving its arguments, return value and any non-obvious behaviour. Where a decision is not
self-evident from the code — why a projection width is held at the CNN's output width, why the
similarity threshold for the leakage check is 0.95 rather than 1.0, why embeddings are
precomputed outside the training loop — the reason is in the docstring or an inline comment at
that line rather than left to the reader.

## 2. Dependencies

Python 3.12 (`>=3.12,<3.13`). From this directory:

```bash
uv sync
```

That installs the exact versions in `uv.lock`: torch 2.x, numpy 2.x, pandas 2.2, scipy, 
matplotlib, seaborn, and the Jupyter tooling used to execute the notebooks. Prefix commands with
`uv run` to use it.

Two optional extras are not in the lock file because they are only needed for one arm and one
transport:

* `transformers` and a CUDA-capable GPU, for `src/esm_embed.py` (frozen ESM-2 embeddings).
* The `kaggle` CLI, to push and pull the GPU runs.

The Kaggle runs need neither `uv` nor an install step: Kaggle preinstalls torch, numpy, pandas
and scipy, and the kernels run with `enable_internet` false.

## 3. Data preparation

Raw data is not included — it is third-party and not ours to redistribute. Download it from the
[DeepDTA data directory](https://github.com/hkmztrk/DeepDTA/tree/master/data) and place:

| File | Into |
| --- | --- |
| `proteins.txt`, `ligands_can.txt` | `data/raw/davis/` and `data/raw/kiba/` |
| `drug-target_interaction_affinities_Kd__Davis_et_al.2011v1.txt` | `data/raw/davis/` |
| `kiba_binding_affinity_v2.txt` | `data/raw/kiba/` |

**The `Y` pickle files in that repository are deliberately not used.** They are Python 2 pickles,
and unpickling a downloaded file executes arbitrary code. The affinity tables above are read as
text instead.

Then build every input:

```bash
uv run jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout=1800 notebooks/01_data.ipynb
```

This needs no network and no GPU. It writes `data/processed/` and prints its own construction
audit: the DAVIS mutant reconstruction, truncation rates, split counts and a reload check of
every file it wrote. Outputs are deterministic — gzip exports use `mtime=0` and seed 4001 fixes
the splits.

What it produces, per dataset `{ds}` in `{davis, kiba}`:

| File | Contents |
| --- | --- |
| `{ds}_ligands.csv.gz` | Deduplicated ligands with their SMILES. |
| `{ds}_targets.csv.gz` | Deduplicated targets with sequence, gene group, mutant flag and wild-type reference. |
| `{ds}_pairs.csv.gz` | One row per measured pair with its score, censoring flag and split columns. |
| `{ds}_tokens.npz` | Integer-encoded SMILES and protein sequences, row-aligned to the two CSVs. |
| `vocab.json` | Character vocabularies and per-dataset maximum lengths. |
| `davis_mutants.csv` | The mutant reconstruction manifest, including the entries judged not constructible and why. |

DAVIS Kd in nM becomes `9 - log10(Kd)`; 10,000 nM is the censored pKd 5.0 screening limit, which
69.8% of DAVIS pairs sit at. KIBA scores are left as published and have no censoring, which is
what makes KIBA the control for anything that might be an artefact of the floor.

Splits: `split_warm` (70/15/15 by pair), `split_cold_target` (disjoint protein sets, a gene and
all its annotated mutants kept on one side), and DAVIS-only `split_mutant` (every reconstructed
mutant held in test with its wild type in training). Three further cold-target partitions per
dataset are drawn under seeds 4002–4004 as `split_cold_target_s400{2,3,4}`.

## 4. Running an experiment

**Training requires a GPU.** `src/train.py` resolves CUDA, then XLA, and refuses to train on CPU:
a measured CPU run costs about two hours per DAVIS seed and seven per KIBA seed. `--allow-cpu` is
accepted only together with `--smoke`, which runs two epochs over two batches purely to check
correctness. All reported numbers come from Kaggle T4 GPUs.

Verify the install without a GPU:

```bash
uv run python src/train.py --dataset davis --split split_cold_target --smoke --allow-cpu
uv run python -m unittest src.test_metrics src.test_dann
```

The smoke run finishes in under a second and writes to an isolated output directory. The five
unit tests cover the chunked concordance index against a double loop, the mean-predictor
baseline, the gradient-reversal layer's sign and scale, the λ schedule, and the DANN leakage
guard.

One real configuration:

```bash
uv run python src/train.py --dataset davis --split split_cold_target --seed 4001
```

Flags: `--dataset {davis,kiba}`, `--split` (any split column above), `--seed`, `--max-epochs`,
`--batch-size`, `--patience`, `--protein-encoder {cnn,esm,esm_seg}`, `--esm-proj-dim`,
`--esm-segments`, `--kmer-residual`, `--censored-loss`, `--resume`. Results land under
`outputs/<phase>/<dataset>/<split>/seed<n>/metrics.json`; set `SC4001_OUTPUT_ROOT` to redirect
that tree. Model selection is on validation MSE, and **test is evaluated once, at the end of a
run** — never during development, selection or tuning.

### How the GPU runs were driven

`src/` and `data/processed/` were published as the Kaggle dataset `isaacwjk21/sc4001-project`.
Each run is a directory under `kaggle/` holding a notebook and a `kernel-metadata.json` with
`enable_gpu` true and `enable_internet` false, pushed with `kaggle kernels push -p kaggle/<slug>`,
polled with `kaggle kernels status`, and pulled with `kaggle kernels output`. Each notebook finds
the project inside `/kaggle/input`, copies it somewhere writable, runs one smoke check before
spending quota, then runs its grid through subprocesses so a single failure does not end the
sweep. A wall-clock guard **skips rather than truncates** a run that would not finish, and every
skip is reported in the log and in the report.

To re-run any of them, publish `src/` and `data/processed/` as a dataset of your own, point the
`dataset_sources` field of the chosen `kernel-metadata.json` at it, and push that directory.

## 5. Reproducing each result in the report

| Report | Result | Command |
| --- | --- | --- |
| Table 2, §6.3 | The k-mer lookup beats the trained CNN on 7 of 8 cold-target partitions | `uv run python -m src.kmer_baseline --dataset {davis,kiba} --split split_cold_target[_s400{2,3,4}]`, against `src/train.py` with `--protein-encoder cnn` on the same partitions |
| Figure 1, §6.2 | Protein-blind controls come within 0.04–0.24 pooled CI of the lookup, beat it on uncensored MSE on 2 of 5 DAVIS partitions, and score exactly 0.5000 within-ligand on all nine | `uv run python -m analysis.endpoint_controls_all`, then `uv run python -m figures.make_report_figures` |
| §6.4 | Adversarial domain adaptation does not help | `uv run python src/train_dann.py --dataset davis --split split_cold_target --seed 4001 --lambda-max 1.0 --discriminator-input protein`, and the λ ablation in `kaggle/sc4001-phase3-davis-lambda/` |
| §6.4 | Neither a wider ESM projection nor 64-segment attention pooling recovers the ordering | `uv run python -m src.esm_embed --sources davis kiba external`, then `src.train --protein-encoder esm --esm-proj-dim {96,512,1280}`; and `src.esm_embed --sources davis --segments 64` with `--protein-encoder esm_seg --esm-segments 64` |
| Table 3, §6.5 | The residual hybrid is positive on 6 of 7 cold-target partitions; the confirmatory grid passed on 2 of 3 | `uv run python -m src.kmer_offsets --dataset davis --split split_cold_target`, then `src.train --protein-encoder esm --esm-proj-dim 1280 --kmer-residual`; KIBA scored with `uv run python -m analysis.score_kiba_hybrid` |
| §6.5 | A censoring-aware loss does not recover the ordering | `src.train --censored-loss`, as pushed in `kaggle/sc4001-phase9-davis-censored-loss/` |
| Table 4, §6.6 | Performance by homology band between each test protein and the training set | `uv run python -m analysis.homology_bands` |
| §6.6 | The hybrid's worst case is single-residue mutants: the lookup hands over a confident wrong answer the network cannot undo | `uv run python -m analysis.mutant_mechanism`, and `uv run python -m src.eval_mutants --run outputs/phase2/davis/split_mutant/seed4001 --run outputs/phase2/davis/split_mutant/seed4002 --out outputs/phase4/stress_test.json` |
| §6.4 | The DANN discriminator's invariance was pool-specific and never reached the test proteins | `uv run python -m src.probe_domain --dataset davis --run <a finished run directory>` |

Two analyses run with no GPU and no data download, from the artefacts included here:

```bash
uv run python -m figures.make_report_figures   # Figure 1, from outputs/endpoint-controls/
cat outputs/endpoint-controls/report.txt       # the nine-partition control tables
cat outputs/mutant-mechanism/report.txt        # the Section 6.6 mechanism numbers
```

The analysis scripts that need checkpoints (`homology_bands`, `mutant_mechanism`,
`score_kiba_hybrid`) read the `.pt` files a training run writes. Those are not included here —
roughly 3 GB — but each script states at its top which run directories it expects.

## 6. Rebuilding the report

```bash
uv run python -m figures.make_report_figures
python report/build_report.py <unpacked-docx-dir> .
```

The `.docx` is generated, not hand-edited, so that no number in it can drift from the recorded
result. Unzip the template to a scratch directory, run the builder against it, rezip with
`zip -XrD`, then open once in Word to refresh the table-of-contents field and export the PDF.
`build_report.py` also enforces the handout's format requirements that the group template did not
meet: A4 rather than US Letter, and Arial 10 pt rather than 11 pt.
