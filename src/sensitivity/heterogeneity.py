from pathlib import Path

import pandas as pd

from src.analysis.math import rescale_domain
from src.axes.heterogeneity.scoring import (
    calculate_relative_fragility_scores,
    calculate_range_normalized_scores,
    calculate_model_fragility_scores,
)
from src.util.config import heterogeneity_seeds, use_matched_intervals, simple_h_vals


def print_mean_table(table, name_column, score_column):
    """Rank mean raw scores across seeds"""
    means = table.groupby(name_column)[score_column].mean().sort_values(ascending=False)
    display = means.reset_index().rename(columns={score_column: "Mean raw AUC"})
    display.insert(0, "Rank", means.rank(ascending=False, method="min").astype(int).to_numpy())
    print(display.to_string(index=False, float_format="{:.4f}".format))


def main():
    """Run the existing three sensitivity conditions on saved features for each seed."""

    # need to make sure the sensitivity script uses the same interval condition as the main analysis
    interval_condition = "matched" if use_matched_intervals else "original"
    data_path = Path("src/data") / interval_condition
    seeds = heterogeneity_seeds
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Choose a nonempty list of distinct seeds in config.py.")
    tests = ["FHN a", "FHN tau", "JR v0", "JR q"]

    # check all requested files before calculating or saving scores
    for seed in seeds:
        for test in tests:
            path = data_path / f"seed_{seed}" / f"{test.lower().replace(' ', '_')}_features.csv"
            if not path.is_file():
                raise FileNotFoundError(f"Missing {interval_condition} results for seed {seed}: {path}")

    scores = []
    model_scores = []
    # updated to handle multiple seeds and three scoring conditions, with per-seed output saved to CSVs
    for seed in seeds:
        feature_dataframes = {}
        for test in tests:
            path = data_path / f"seed_{seed}" / f"{test.lower().replace(' ', '_')}_features.csv"
            df = pd.read_csv(path)
            if "seed" not in df or not (df["seed"] == seed).all():
                raise ValueError(f"Incorrect or missing seed labels in {path}")
            if "h" not in df or set(df["h"]) != set(simple_h_vals) or df["h"].duplicated().any():
                raise ValueError(f"Expected one row per configured h level in {path}")
            feature_dataframes[test] = df

        full_raw, full_relative = calculate_relative_fragility_scores(feature_dataframes)
        rescaled_dfs = rescale_domain(feature_dataframes, max_h=0.5)
        inner_raw, inner_relative = calculate_relative_fragility_scores(rescaled_dfs)
        range_raw, range_relative = calculate_range_normalized_scores(feature_dataframes)

        # each of three robustness checks
        conditions = [
            ("baseline_relative", "full", full_raw, full_relative),
            ("baseline_relative", "inner_half", inner_raw, inner_relative),
            ("std_range_normalized", "full", range_raw, range_relative),
        ]
        for method, domain, raw_scores, relative_scores in conditions:
            ranks = pd.Series(raw_scores).rank(ascending=False, method="min").astype(int)
            for test, raw_score in raw_scores.items():
                scores.append(dict(
                    interval_condition=interval_condition, seed=seed, method=method,
                    domain=domain, test_key=test, raw_AUC=raw_score,
                    relative_fragility=relative_scores[test], rank=ranks[test],
                ))

            # aggregate parameter tests inside each seed, as in primary analysis
            model_raw, model_relative = calculate_model_fragility_scores(raw_scores)
            model_ranks = pd.Series(model_raw).rank(ascending=False, method="min").astype(int)
            for model, raw_score in model_raw.items():
                model_scores.append(dict(
                    interval_condition=interval_condition, seed=seed, method=method,
                    domain=domain, model=model, raw_fragility=raw_score,
                    relative_fragility=model_relative[model], rank=model_ranks[model],
                ))

    scores_df = pd.DataFrame(scores)
    model_scores_df = pd.DataFrame(model_scores)
    scores_df.to_csv(data_path / "robustness_scores.csv", index=False)
    model_scores_df.to_csv(data_path / "model_robustness_scores.csv", index=False)

    condition_labels = {
        ("baseline_relative", "full"): "Primary three-feature score — full domain",
        ("baseline_relative", "inner_half"): "Primary three-feature score — inner half (h <= 0.5 rescaled to 0–1)",
        ("std_range_normalized", "full"): "Range-normalized standard-deviation deviation — full domain (spectral distance and RMSE unchanged)",
    }
    print(f"\nSensitivity analysis | {interval_condition} intervals | {len(seeds)} seeds: {seeds}")
    for (method, domain), label in condition_labels.items():
        table = scores_df.loc[(scores_df.method == method) & (scores_df.domain == domain)]
        model_table = model_scores_df.loc[(model_scores_df.method == method) & (model_scores_df.domain == domain)]
        print(f"\n{label}\n")
        print_mean_table(table, "test_key", "raw_AUC")
        print("\nModel-level scores")
        print_mean_table(model_table, "model", "raw_fragility")
    print(f"\nPer-seed raw scores, relative scores, and ranks saved in {data_path}.")



    return scores_df, model_scores_df


if __name__ == "__main__":
    main()
