import pandas as pd
from pathlib import Path

from src.axes.heterogeneity.experiments import hetero_sweep
from src.util.config import (
    base_fhn_params,
    base_jr_params,
    half_widths,
    simple_h_vals,
    heterogeneity_seeds,
    rerun_completed_seeds,
    use_matched_intervals,
)
from src.axes.heterogeneity.hetero_generation import set_a_vals, set_q_vals, set_tau_vals, set_v_vals
from src.models.fhn import simulate_fhn
from src.models.jansenrit import simulate_jr
from src.axes.heterogeneity.scoring import calculate_relative_fragility_scores, calculate_model_fragility_scores


def seed_outputs_complete(output_path, seed):
    """Check that this seed has all ten readable, labeled output tables. Used to determine whether to rerun the analysis."""
    filenames = ["fragility_scores.csv", "model_fragility_scores.csv"]
    for test in ["fhn_a", "fhn_tau", "jr_v0", "jr_q"]:
        filenames.append(f"{test}_features.csv")
        filenames.append(f"{test}_traces.csv")

    for filename in filenames:
        path = output_path / filename
        if not path.is_file():
            return False
        try:
            df = pd.read_csv(path)
        except (OSError, ValueError, pd.errors.ParserError):
            return False
        # Flat signals can have undefined frequency, spectral distance, or normalized RMSE.
        required_values = df
        if filename.endswith("_features.csv"):
            required_values = df.drop(
                columns=["homo_dom_freq", "hetero_dom_freq", "delta_dom_freq", "spectral_distance", "normalized_rmse"],
                errors="ignore",
            )
        if df.empty or required_values.isna().any().any():
            return False
        if "seed" not in df.columns or not (df["seed"] == seed).all():
            return False
        if filename.endswith(("_features.csv", "_traces.csv")):
            if "h" not in df.columns or set(df["h"]) != set(simple_h_vals):
                return False
            counts = df.groupby("h").size()
            if filename.endswith("_features.csv") and not (counts == 1).all():
                return False
            if filename.endswith("_traces.csv") and (counts.min() < 2 or counts.nunique() != 1):
                return False
        elif filename == "fragility_scores.csv":
            if "test_key" not in df.columns or len(df) != 4:
                return False
            if set(df["test_key"]) != {"FHN a", "FHN tau", "JR v0", "JR q"}:
                return False
        elif "model" not in df.columns or len(df) != 2 or set(df["model"]) != {"FHN", "JR"}:
            return False

    return True


def main(seed=37):

    # starts with the default half-widths, then replaces any that have been matched to the other model's spread if that option is selected. this allows the user to run the analysis with either the original or matched intervals using the switch in config.py.
    selected_half_widths = half_widths.copy()

    if use_matched_intervals:
        matched_intervals = pd.read_csv("src/data/matched_intervals.csv")
        for _, row in matched_intervals.iterrows():
            selected_half_widths[row["parameter"]] = row["half_width"]
        output_path = Path("src/data/matched/")
    else:
        output_path = Path("src/data/original/")

    output_path = output_path / f"seed_{seed}"
    if not rerun_completed_seeds and seed_outputs_complete(output_path, seed):
        print(f"Skipping seed {seed}: completed outputs already exist in {output_path}")
        return

    print(f"Saving analysis results to {output_path}")
    output_path.mkdir(parents=True, exist_ok=True)

    # casting to a string removes the trailing slash
    output_path = str(output_path) + '/'

    four_panel_data = {}
    dataframes = {}

    dataframe, plot_data = hetero_sweep(
        baseline_params=base_fhn_params,
        h_vals=simple_h_vals,
        sim_fn=simulate_fhn,
        set_fn=set_tau_vals,
        half_widths=selected_half_widths,
        param_to_vary="tau",
        unit_traces=False,
        four_panel=False,
        seed=seed,
    )
    four_panel_data["FHN tau"] = plot_data
    dataframes["FHN tau"] = dataframe

    dataframe, plot_data = hetero_sweep(
        baseline_params=base_jr_params,
        h_vals=simple_h_vals,
        sim_fn=simulate_jr,
        set_fn=set_v_vals,
        half_widths=selected_half_widths,
        param_to_vary="v0",
        unit_traces=False,
        four_panel=False,
        seed=seed,
    )
    four_panel_data["JR v0"] = plot_data
    dataframes["JR v0"] = dataframe

    dataframe, plot_data = hetero_sweep(
        baseline_params=base_jr_params,
        h_vals=simple_h_vals,
        sim_fn=simulate_jr,
        set_fn=set_q_vals,
        half_widths=selected_half_widths,
        param_to_vary="q",
        unit_traces=False,
        four_panel=False,
        seed=seed,
    )
    four_panel_data["JR q"] = plot_data
    dataframes["JR q"] = dataframe

    dataframe, plot_data = hetero_sweep(
        baseline_params=base_fhn_params,
        h_vals=simple_h_vals,
        sim_fn=simulate_fhn,
        set_fn=set_a_vals,
        half_widths=selected_half_widths,
        param_to_vary="a",
        unit_traces=False,
        four_panel=False,
        seed=seed,
    )
    four_panel_data["FHN a"] = plot_data
    dataframes["FHN a"] = dataframe

    for name, sims_list in four_panel_data.items():
        frames = []
        for sim in sims_list:

            trace_df = pd.DataFrame(
                {
                    "model": sim["model"],
                    "seed": seed,
                    "parameter": sim["parameter"],
                    "h": sim["h"],
                    "time": sim["t"],
                    "homo_trace": sim["homo_trace"],
                    "hetero_trace": sim["hetero_trace"],
                }
            )

            frames.append(trace_df)

        all_frames = pd.concat(frames, ignore_index=True)

        new_name = name.lower().replace(" ", "_")
        filename = f"{output_path}{new_name}_traces.csv"

        all_frames.to_csv(
            filename,
            index=False,
        )

    raw_scores, scores = calculate_relative_fragility_scores(dataframes)

    model_raw_scores, model_scores = calculate_model_fragility_scores(raw_scores)

    # construct test specific export file
    score_rows = []

    for test_key in raw_scores:
        score_rows.append(
            {
                "test_key": str(test_key),
                "seed": seed,
                "raw_fragility": raw_scores[test_key],
                "relative_fragility": scores[test_key],
            }
        )

    scores_df = pd.DataFrame(score_rows)

    scores_df.to_csv(
        f"{output_path}fragility_scores.csv",
        index=False,
    )

    for name, df in dataframes.items():
        df["seed"] = seed
        new_name = name.lower().replace(" ", "_")

        df.to_csv(
            f"{output_path}{new_name}_features.csv",
            index=False,
        )

    # construct model specific export file
    model_score_rows = []

    for model_key in model_raw_scores:
        model_score_rows.append({
            'model': model_key,
            'seed': seed,
            'raw_fragility': model_raw_scores[model_key],
            'relative_fragility': model_scores[model_key]
        })

    model_scores_df = pd.DataFrame(model_score_rows)

    model_scores_df.to_csv(f"{output_path}model_fragility_scores.csv", index=False)


def run_analysis():
    main()




if __name__ == "__main__":
    for seed in heterogeneity_seeds:
        main(seed=seed)
