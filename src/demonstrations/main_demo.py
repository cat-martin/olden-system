from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from src.util.config import (
    # base_fhn_params, simple_h_vals,  # only used by the old sweeps below
    base_jr_params, half_widths, heterogeneity_seeds, use_matched_intervals,
)
from src.axes.heterogeneity.experiments import hetero_sweep
from src.axes.heterogeneity.hetero_generation import set_v_vals
# from src.axes.heterogeneity.hetero_generation import set_a_vals, set_q_vals, set_tau_vals
# from src.models.fhn import simulate_fhn
from src.axes.heterogeneity.scoring import summarize_scores
from src.axes.heterogeneity.summarize import read_scores
from src.models.jansenrit import simulate_jr
from src.analysis.visualization import (
    plot_jr_dephasing,
    plot_cross_model_comparison, plot_degradation_panels, plot_raw_fragility_CIs,
    # plot_fragility_scores,  # replaced by raw-score CI figure
)


def main():
    """
    Show three core figures from saved results to be used in proposal, plus one JR dephasing run.
    
    Saved data is used, so no simulations needed except for the JR dephasing run.
    """

    # set up for proper data loading based on the condition specified in config.py
    condition = "matched" if use_matched_intervals else "original"
    data_path = Path("src/data") / condition
    seeds = heterogeneity_seeds
    trace_seed = 37
    if len(seeds) < 2 or len(set(seeds)) != len(seeds):
        raise ValueError("Choose at least two distinct seeds in config.py.")
    if trace_seed not in seeds:
        raise ValueError("Include seed 37 in config.py for the representative traces.")

    selected_half_widths = half_widths.copy()
    if use_matched_intervals:
        intervals = pd.read_csv("src/data/matched_intervals.csv")
        for _, row in intervals.iterrows():
            selected_half_widths[row["parameter"]] = row["half_width"]

    test_names = ["FHN a", "FHN tau", "JR v0", "JR q"]
    four_panel_data = {}
    dataframes = {}
    # v1 — rerunning these sweeps is not needed; load saved results below.
    # dataframe, plot_data = hetero_sweep(
    #     baseline_params=base_fhn_params,
    #     h_vals=simple_h_vals,
    #     sim_fn=simulate_fhn,
    #     set_fn=set_tau_vals,
    #     half_widths=half_widths,
    #     param_to_vary='tau',
    #     unit_traces=False,
    #     four_panel=False
    # )
    # four_panel_data["FHN tau"] = plot_data
    # dataframes["FHN tau"] = dataframe
    #
    # dataframe, plot_data = hetero_sweep(
    #     baseline_params=base_jr_params,
    #     h_vals=simple_h_vals,
    #     sim_fn=simulate_jr,
    #     set_fn=set_v_vals,
    #     half_widths=half_widths,
    #     param_to_vary='v0',
    #     unit_traces=False,
    #     four_panel=False
    # )
    # four_panel_data["JR v0"] = plot_data
    # dataframes["JR v0"] = dataframe
    #
    # dataframe, plot_data = hetero_sweep(
    #     baseline_params=base_jr_params,
    #     h_vals=simple_h_vals,
    #     sim_fn=simulate_jr,
    #     set_fn=set_q_vals,
    #     half_widths=half_widths,
    #     param_to_vary='q',
    #     unit_traces=False,
    #     four_panel=False
    # )
    # four_panel_data["JR q"] = plot_data
    # dataframes["JR q"] = dataframe
    #
    # dataframe, plot_data = hetero_sweep(
    #     baseline_params=base_fhn_params,
    #     h_vals=simple_h_vals,
    #     sim_fn=simulate_fhn,
    #     set_fn=set_a_vals,
    #     half_widths=half_widths,
    #     param_to_vary='a',
    #     unit_traces=False,
    #     four_panel=False
    # )
    # four_panel_data["FHN a"] = plot_data
    # dataframes["FHN a"] = dataframe

    for test in test_names:
        name = test.lower().replace(" ", "_")
        frames = []
        for seed in seeds:
            path = data_path / f"seed_{seed}" / f"{name}_features.csv"
            df = pd.read_csv(path)
            if "seed" not in df or not (df["seed"] == seed).all():
                raise ValueError(f"Missing or incorrect seed labels in {path}")
            frames.append(df)
        dataframes[test] = pd.concat(frames, ignore_index=True)

        path = data_path / f"seed_{trace_seed}" / f"{name}_traces.csv"
        traces = pd.read_csv(path)
        traces = traces.loc[traces["h"] == 1.0].sort_values("time")
        if traces.empty or not (traces["seed"] == trace_seed).all():
            raise ValueError(f"Missing h=1 traces or incorrect seed labels in {path}")
        four_panel_data[test] = [{
            "model": test.split()[0],
            "h": 1.0,
            "t": traces["time"].to_numpy(),
            "homo_trace": traces["homo_trace"].to_numpy(),
            "hetero_trace": traces["hetero_trace"].to_numpy(),
        }]

    # summarize saved per-seed scores using the existing CI method
    rows = []
    for level, filename, column, names in [
        ("test", "fragility_scores.csv", "test_key", test_names),
        ("model", "model_fragility_scores.csv", "model", ["FHN", "JR"]),
    ]:
        scores = {name: [] for name in names}
        for seed in seeds:
            values = read_scores(data_path / f"seed_{seed}" / filename, seed, column, names)
            for name in names:
                scores[name].append(values[name])
        for name in names:
            rows.append({"level": level, "name": name, **summarize_scores(scores[name])})
    summary = pd.DataFrame(rows)
    summary["condition"] = condition
    summary["seeds"] = ",".join(str(seed) for seed in seeds)

    Path("src/data/visuals").mkdir(parents=True, exist_ok=True)
    print(f"\n{condition.capitalize()} intervals | {len(seeds)} seeds")
    print(f"1. Aggregate traces: seed {trace_seed}, h=1.")
    plot_cross_model_comparison(four_panel_data, target_h=1.0)

    # v1 — single-seed feature curves:
    # plot_degradation_panels(dataframes)
    print("2. Feature means across seeds.")
    fig = plot_degradation_panels(dataframes)
    fig.savefig(data_path / "feature_panels.pdf", bbox_inches="tight")

    # v1 — relative-score bars from the single-seed sweeps:
    # plot_fragility_scores(dataframes)
    print("3. Raw fragility: individual seeds, means and 95% CIs.")
    fig = plot_raw_fragility_CIs(summary)
    fig.savefig(data_path / "raw_fragility_CIs.pdf", bbox_inches="tight")
    plt.show()

    # individual traces are not saved, so only this ensemble is rerun
    # uses interval type specified in config.py
    # longer simulations can keep shorter transients than 20% for the purpose of illustrating dephasing
    print(f"4. JR dephasing: seed {trace_seed}, h=0.75.")
    hetero_sweep(
        baseline_params=base_jr_params,
        h_vals=[0.75],
        sim_fn=simulate_jr,
        set_fn=set_v_vals,
        half_widths=selected_half_widths,
        param_to_vary="v0",
        unit_traces=True,
        seed=trace_seed,
        # added these two arguments to allow extension of JR dephasing while allowing other simulations to run normally
        sim_duration=10.88,
        plot_transient_end=1.088,
        plot_fn=plot_jr_dephasing,
    )
    print("\nDemonstration complete.")


if __name__ == "__main__":
    main()
