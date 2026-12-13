"""Compute pairwise Sørensen beta diversity (dissimilarity) across sampling plots/transects and export matrix CSV and heatmap PNG."""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import pairwise_distances


def compute_sorensen_dissimilarity(abundance_df: pd.DataFrame) -> pd.DataFrame:
    """Convert an abundance table (rows=sites/transects, cols=taxa) to presence/absence and compute Sørensen dissimilarity."""
    presence_absence = (abundance_df.values > 0).astype(bool)
    # Sørensen dissimilarity equals Dice dissimilarity on binary presence/absence matrices: (b + c) / (2a + b + c)
    sorensen_matrix = pairwise_distances(presence_absence, metric="dice")
    return pd.DataFrame(
        sorensen_matrix,
        index=abundance_df.index,
        columns=abundance_df.index,
    )


def run_beta_diversity_analysis(
    input_csv: str | None,
    output_dir: str,
    site_label: str = "Study Area",
    output_prefix: str = "sorensen_beta_diversity",
) -> pd.DataFrame:
    """Load site-by-species abundance CSV (or synthetic fallback), save Sørensen matrix CSV, and export a 300 DPI heatmap."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    if input_csv and Path(input_csv).exists():
        abundance_df = pd.read_csv(input_csv, index_col=0)
    else:
        # Synthetic example matrix (sites x taxa) for demonstration when no input CSV is provided
        rng = np.random.default_rng(42)
        abundance_df = pd.DataFrame(
            rng.poisson(lam=0.8, size=(8, 6)),
            index=[f"Plot_{i}" for i in range(1, 9)],
            columns=[f"Species_{j}" for j in range(1, 7)],
        )

    beta_df = compute_sorensen_dissimilarity(abundance_df)

    csv_out = out_path / f"{output_prefix}.csv"
    png_out = out_path / f"{output_prefix}.png"

    beta_df.to_csv(csv_out, float_format="%.4f")

    plt.figure(figsize=(10, 8))
    sns.heatmap(
        beta_df,
        annot=True,
        fmt=".2f",
        vmin=0.0,
        vmax=1.0,
        cmap="YlOrRd",
        cbar_kws={"label": "Sørensen Dissimilarity"},
    )
    plt.title(f"Beta Diversity Matrix (Sørensen) - {site_label}", fontsize=13)
    plt.tight_layout()
    plt.savefig(png_out, dpi=300)
    plt.close()

    print(f"Sørensen matrix saved to: {csv_out.as_posix()}")
    print(f"Heatmap saved to: {png_out.as_posix()}")
    return beta_df


if __name__ == "__main__":
    INPUT_CSV = "data/input/species_abundance.csv"
    OUTPUT_DIR = "data/output/diversity"

    run_beta_diversity_analysis(
        input_csv=INPUT_CSV,
        output_dir=OUTPUT_DIR,
        site_label="Sample Transects",
        output_prefix="beta_diversity_sorensen",
    )