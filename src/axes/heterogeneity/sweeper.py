import numpy as np
import argparse
import pandas as pd
from pathlib import Path

from src.analysis.sweeps import persistent_parameter_sweep
from src.util.config import base_jr_params, base_fhn_params
from src.models.jansenrit import simulate_jr
from src.models.fhn import simulate_fhn
from src.axes.heterogeneity.hetero_generation import set_a_vals, set_q_vals, set_tau_vals, set_v_vals

from src.axes.heterogeneity.experiments import (
    functional_effect_sweep,
    find_matched_half_width,
    check_spread_match,
)
from src.util.config import half_widths



def save_matched_intervals(rows):
    """Update the supplied parameters without losing the other probe's intervals."""
    output_path = Path("src/data/matched_intervals.csv")
    if output_path.exists():
        previous = pd.read_csv(output_path)
        previous = previous.loc[~previous["parameter"].isin(rows["parameter"])]
        rows = pd.concat([previous, rows], ignore_index=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows.to_csv(output_path, index=False)
    print(f"Saved matched intervals to {output_path}")


def excitability_sweeps(points=101):
    """Match excitability frequency spreads."""
    a_baseline = base_fhn_params["a"]
    fhn_a_calibration = functional_effect_sweep(
        baseline_params=base_fhn_params,
        parameter_vals=np.linspace(a_baseline - half_widths["a"], a_baseline + half_widths["a"], points),
        parameter_name="a",
        baseline_value=a_baseline,
        set_fn=set_a_vals,
        sim_fn=lambda params: simulate_fhn(params, end=2740),
        model="FHN",
    )

    v_baseline = base_jr_params["v0"]
    jr_v_calibration = functional_effect_sweep(
        baseline_params=base_jr_params,
        parameter_vals=np.linspace(v_baseline - half_widths["v0"], v_baseline + half_widths["v0"], points),
        parameter_name="v0",
        baseline_value=v_baseline,
        set_fn=set_v_vals,
        sim_fn=lambda params: simulate_jr(params, t_end=10.48),
        model="JR",
    )
    sweeps = [("a", a_baseline, fhn_a_calibration), ("v0", v_baseline, jr_v_calibration)]
    spreads = []
    for parameter, baseline, df in sweeps:
        if not np.isfinite(df["oscillation_frequency"]).all():
            raise ValueError(f"{parameter} has undefined frequencies; no intervals were saved.")
        spreads.append(
            (df["oscillation_frequency"].max() - df["oscillation_frequency"].min())
            / df["baseline_frequency"].iloc[0]
        )
    target = min(spreads)
    tolerance = 0.02
    rows = []
    all_passed = True
    print(f"\nExcitability target spread: {target:.2%}")
    for parameter, baseline, df in sweeps:
        width, achieved, difference = find_matched_half_width(df, parameter, baseline, target)
        error, passed = check_spread_match(achieved, target, tolerance)
        all_passed = all_passed and passed
        print(f"{parameter}: half-width {width:g}, interval [{baseline-width:g}, {baseline+width:g}]")
        print(f"Spread {achieved:.2%}; target-relative error {error:.2%}; {'PASS' if passed else 'FAIL — refine the sweep'}")
        rows.append(dict(parameter=parameter, half_width=width, target_spread=target,
                         achieved_spread=achieved, relative_error=error, tolerance=tolerance))
    if all_passed:
        save_matched_intervals(pd.DataFrame(rows))
    else:
        print("Matching failed. No interval file was written or updated.")
    return fhn_a_calibration, jr_v_calibration


def main():

    # Explore the current operational intervals without changing their widths.
    tau_baseline = 1 / base_fhn_params["c"]
    fhn_tau_calibration = functional_effect_sweep(
        baseline_params=base_fhn_params,
        parameter_vals=np.linspace(
            tau_baseline - half_widths["tau"], tau_baseline + half_widths["tau"], 301
        ),
        parameter_name="tau",
        baseline_value=tau_baseline,
        set_fn=set_tau_vals,
        sim_fn=lambda params: simulate_fhn(params, end=2740),
        model="FHN",
    )

    jr_q_calibration = functional_effect_sweep(
        baseline_params=base_jr_params,
        parameter_vals=np.linspace(1 - half_widths["q"], 1 + half_widths["q"], 31),
        parameter_name="q",
        baseline_value=1.0,
        set_fn=set_q_vals,
        sim_fn=lambda params: simulate_jr(params, t_end=10.48),
        model="JR",
    )

    # collect data about frequency spreads
    fhn_changes = fhn_tau_calibration["relative_frequency_change"]
    jr_changes = jr_q_calibration["relative_frequency_change"]

    fhn_spread = fhn_changes.max() - fhn_changes.min()
    jr_spread = jr_changes.max() - jr_changes.min()

    # the smaller spread will constrain the interval
    target_spread = min(fhn_spread, jr_spread)

    fhn_half_width, fhn_achieved_spread, fhn_difference = find_matched_half_width(
        results_df=fhn_tau_calibration,
        parameter_name="tau",
        baseline_value=tau_baseline,
        spread=target_spread,
    )

    # remember that q is a scaling factor and value of 1.0 means leaving base params unchanged
    jr_half_width, jr_achieved_spread, jr_difference = find_matched_half_width(
        results_df=jr_q_calibration,
        parameter_name="q",
        baseline_value=1.0,
        spread=target_spread,
    )

    # using tolerance level of two percent of the target spread to determine if the achieved spread is acceptable
    matching_tolerance = 0.02
    fhn_relative_error, fhn_passed = check_spread_match(
        fhn_achieved_spread, target_spread, matching_tolerance
    )
    jr_relative_error, jr_passed = check_spread_match(
        jr_achieved_spread, target_spread, matching_tolerance
    )

    print(f"\nTarget frequency spread: {target_spread:.2%}")
    print(f"Allowed mismatch: {matching_tolerance:.0%} of the target spread")

    print("\nFHN tau")
    print(f"Selected half-width: {fhn_half_width:g}")
    print(f"Achieved spread: {fhn_achieved_spread:.2%}")
    print(f"Difference from target: {100 * fhn_difference:.2f} percentage points")
    print(f"Error relative to target: {fhn_relative_error:.2%}")
    print("Matching check:", "PASS" if fhn_passed else "FAIL — refine the sweep")

    print("\nJR q")
    print(f"Selected half-width: {jr_half_width:g}")
    print(f"Achieved spread: {jr_achieved_spread:.2%}")
    print(f"Difference from target: {100 * jr_difference:.2f} percentage points")
    print(f"Error relative to target: {jr_relative_error:.2%}")
    print("Matching check:", "PASS" if jr_passed else "FAIL — refine the sweep")

    if fhn_passed and jr_passed:
        matched_intervals = pd.DataFrame([
            {
                "parameter": "tau",
                "half_width": fhn_half_width,
                "target_spread": target_spread,
                "achieved_spread": fhn_achieved_spread,
                "relative_error": fhn_relative_error,
                "tolerance": matching_tolerance,
            },
            {
                "parameter": "q",
                "half_width": jr_half_width,
                "target_spread": target_spread,
                "achieved_spread": jr_achieved_spread,
                "relative_error": jr_relative_error,
                "tolerance": matching_tolerance,
            },
        ])

        save_matched_intervals(matched_intervals)
    else:
        print("Matching failed. No interval file was written or updated.")

    # # keep the sweep results for refined interval selection in the future

    # # shows refined interval of [0.985, 1.015] or half width=0.015
    # jr_q_results = persistent_parameter_sweep(
    #     baseline_params=base_jr_params,
    #     parameter_vals=np.linspace(0.95, 1.05, 51),
    #     parameter_name="q",
    #     set_fn=set_q_vals,
    #     sim_fn=lambda params: simulate_jr(params, t_end=10.48),
    # )

    # # shows refined interval of [5.9, 6.1] or half width=0.1
    # jr_v_results = persistent_parameter_sweep(
    #     baseline_params=base_jr_params,
    #     parameter_vals=np.linspace(5.5, 6.5, 51),
    #     parameter_name="v0",
    #     set_fn=set_v_vals,
    #     sim_fn=lambda params: simulate_jr(params, t_end=10.48),
    # )

    # # supports original range, [-0.27, 0.07], half width = 0.17
    # fhn_a_results = persistent_parameter_sweep(
    #     baseline_params=base_fhn_params,
    #     parameter_vals=np.linspace(-0.35, 0.20, 51),
    #     parameter_name="a",
    #     set_fn=set_a_vals,
    #     sim_fn=lambda params: simulate_fhn(params, end=2740),
    # )

    # # need to revise original range
    # # oscillations appear before tau=5 and continue on to forseeable future
    # # range following convention is [5, 95] with half width=45
    # fhn_tau_results = persistent_parameter_sweep(
    #     baseline_params=base_fhn_params,
    #     parameter_vals=np.linspace(1, 20, 51),
    #     parameter_name="tau",
    #     set_fn=set_tau_vals,
    #     sim_fn=lambda params: simulate_fhn(params, end=2740),
    # )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inspect functional-effect sweeps.")
    probe = parser.add_mutually_exclusive_group()
    probe.add_argument("--excitability", action="store_true", help="Run a/v0 sweeps and save passing matched widths, preserving timescale rows.")
    probe.add_argument("--timescale", action="store_true", help="Run tau and q sweeps and the existing timescale matching/export (also the default).")
    args = parser.parse_args()
    if args.excitability:
        excitability_sweeps()
    else:
        main()
