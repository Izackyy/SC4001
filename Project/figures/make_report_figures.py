"""Build the result figures used in the project report.

Reads only committed analysis artefacts, so a figure cannot drift from the numbers in the
write-up: `outputs/endpoint-controls/all_partitions.csv`, written by
`analysis.endpoint_controls_all`.

Usage (from Project/):
    uv run python -m figures.make_report_figures
"""
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  (backend must be set first)

PROJECT = Path(__file__).resolve().parents[1]
CONTROLS = PROJECT / "outputs" / "endpoint-controls" / "all_partitions.csv"
FIGURES = PROJECT / "figures"

CONTROL_COLOUR = "#c44e52"
REFERENCE_COLOUR = "#4c72b0"


def partition_label(row) -> str:
    """Return a short axis label for one partition.

    Args:
        row: A frame row carrying dataset and split.

    Returns:
        Label such as "DAVIS s4001".
    """
    if row.split == "split_mutant":
        return f"{row.dataset.upper()} mutant"
    suffix = row.split.rsplit("_", 1)[-1]
    seed = suffix if suffix.startswith("s") and suffix[1:].isdigit() else "s4001"
    return f"{row.dataset.upper()} {seed}"


def endpoint_validity_figure(frame: pd.DataFrame, destination: Path) -> None:
    """Draw the protein-blind control against the k-mer lookup on two endpoints.

    The left panel is pooled concordance, where the best control comes close to the lookup on
    every partition. The right panel is within-ligand concordance, where every control sits at
    exactly 0.5 because it cannot order anything inside a drug.

    Args:
        frame: The all-partitions control table.
        destination: PNG path to write.
    """
    best = (frame.sort_values("pooled_ci", ascending=False)
            .groupby(["dataset", "split"], as_index=False).first())
    best["label"] = best.apply(partition_label, axis=1)
    best = best.sort_values(["dataset", "split"], ascending=[True, True]).reset_index(drop=True)
    positions = range(len(best))

    figure, axes = plt.subplots(1, 2, figsize=(9.2, 3.4), sharey=True)
    panels = [("Pooled concordance index", best.pooled_ci, best.ref_pooled_ci),
              ("Within-ligand concordance index", best.within_ligand_ci,
               best.ref_within_ligand_ci)]
    for axis, (title, control, reference) in zip(axes, panels):
        for position, low, high in zip(positions, control, reference):
            axis.plot([low, high], [position, position], color="0.75", linewidth=1.4, zorder=1)
        axis.scatter(control, positions, s=34, color=CONTROL_COLOUR, zorder=2,
                     label="protein-blind control")
        axis.scatter(reference, positions, s=34, color=REFERENCE_COLOUR, zorder=2,
                     label="k-mer lookup")
        axis.axvline(0.5, color="0.4", linestyle=":", linewidth=1.0)
        axis.set_title(title, fontsize=10)
        axis.set_xlim(0.44, 0.92)
        axis.set_xlabel("concordance", fontsize=9)
        axis.tick_params(labelsize=8)
        axis.grid(axis="x", alpha=0.25)
    axes[0].set_yticks(list(positions))
    axes[0].set_yticklabels(best.label, fontsize=8)
    axes[0].invert_yaxis()
    axes[1].legend(fontsize=8, loc="lower right", framealpha=0.95)
    figure.tight_layout()
    figure.savefig(destination, dpi=200)
    plt.close(figure)
    print(f"wrote {destination}")


def main():
    """Write every report figure that is built from analysis artefacts."""
    if not CONTROLS.exists():
        raise SystemExit(f"{CONTROLS} is missing; run python -m analysis.endpoint_controls_all.")
    frame = pd.read_csv(CONTROLS)
    endpoint_validity_figure(frame, FIGURES / "endpoint_validity.png")


if __name__ == "__main__":
    main()
