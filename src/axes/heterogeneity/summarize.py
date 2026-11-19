"""Summarize saved raw scores across the seeds selected in config.py."""

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from src.analysis.visualization import plot_raw_fragility_whiskers
from src.axes.heterogeneity.scoring import summarize_scores
from src.util.config import heterogeneity_seeds, use_matched_intervals


def read_scores(path, seed, label_column, expected_names):
    """Read one seed's score table, checking labels before combining runs. Needed to retrieve dataa from CSVs with no header and no index column, and to check that everything is present and correct before combining runs."""
    if not path.is_file():
        raise FileNotFoundError(f"Missing results for seed {seed}: {path}")
    df = pd.read_csv(path)
    required = {label_column, "seed", "raw_fragility"}
    if not required.issubset(df.columns):
        raise ValueError(f"Missing required columns in {path}: {required - set(df.columns)}")
    if not (df["seed"] == seed).all():
        raise ValueError(f"Seed labels do not match seed {seed} in {path}")
    if len(df) != len(expected_names) or set(df[label_column]) != set(expected_names):
        raise ValueError(f"Expected one score per name {expected_names} in {path}")
    return df.set_index(label_column)["raw_fragility"]


def main():
    """Print and save test, model, and paired-difference summaries; no simulations. Uses data already saved in src/data/condition/seed_*/fragility_scores.csv and model_fragility_scores.csv."""
    
    seeds = heterogeneity_seeds
    if len(seeds) < 2 or len(set(seeds)) != len(seeds):
        raise ValueError("Choose at least two distinct seeds in config.py.")

    condition = "matched" if use_matched_intervals else "original"
    output_path = Path("src/data") / condition
    test_names = ["FHN a", "FHN tau", "JR v0", "JR q"]
    model_names = ["FHN", "JR"]
    test_scores = {name: [] for name in test_names}
    model_scores = {name: [] for name in model_names}
    differences = []

    for seed in seeds:
        seed_path = output_path / f"seed_{seed}"
        tests = read_scores(seed_path / "fragility_scores.csv", seed, "test_key", test_names)
        models = read_scores(seed_path / "model_fragility_scores.csv", seed, "model", model_names)
        for name in test_names:
            test_scores[name].append(tests[name])
        for name in model_names:
            model_scores[name].append(models[name])
        # Subtract within each seed to preserve the pairing between models.
        differences.append(models["FHN"] - models["JR"])

    rows = []
    for level, scores_by_name in [("test", test_scores), ("model", model_scores)]:
        for name, scores in scores_by_name.items():
            rows.append({"level": level, "name": name, **summarize_scores(scores)})
    rows.append({"level": "difference", "name": "FHN - JR", **summarize_scores(differences)})

    summary = pd.DataFrame(rows)
    summary.insert(0, "condition", condition)
    summary["seeds"] = ",".join(str(seed) for seed in seeds)
    summary.to_csv(output_path / "score_summary.csv", index=False)

    print(f"\n{condition.capitalize()} intervals | seeds: {seeds}")
    print("Raw scores: 95% t confidence intervals for the mean across seeds.\n")
    print(summary.drop(columns=["condition", "seeds"]).to_string(index=False, float_format="{:.6f}".format))
    print("\nPositive FHN - JR means higher FHN raw fragility.")
    print(f"Saved to {output_path / 'score_summary.csv'}")
    fig = plot_raw_fragility_whiskers(summary)
    figure_path = output_path / "raw_fragility_whiskers.pdf"
    fig.savefig(figure_path, bbox_inches="tight")
    print(f"Saved to {figure_path}")
    plt.show()
    return summary


if __name__ == "__main__":
    main()
