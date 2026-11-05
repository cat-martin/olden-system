import numpy as np
import pandas as pd

from src.axes.heterogeneity.hetero_generation import hetero_vals
from src.analysis.sweeps import stats
from src.analysis.visualization import (
    plot_homo_vs_hetero,
    plot_four_panel_hetero,
)

# internals of hetero_sweep
def hetero_sim(
        baseline_params, 
        h, 
        half_widths, 
        param_to_vary,
        sim_fn, 
        set_fn, 
        num_units=100, 
        seed=37):
    '''Generates hetero ensembles, informs the user of what's going on, simulates the hetero units, collects the traces, and returns them along with the ensemble pointwise mean.'''
    
    # handle special cases where hetero params are derived
    if param_to_vary == "tau":
        baseline = 1/baseline_params["c"]
    elif param_to_vary == "q":
        baseline = 1
    else:
        baseline = baseline_params[param_to_vary]

    # generate hetero parameters
    vals = hetero_vals(
        baseline=baseline, 
        half_width=half_widths[param_to_vary], 
        h=h, 
        num_units=num_units, 
        seed=seed)

    V_traces = []

    print(
    f"Simulating {num_units} units for "
    f"{param_to_vary} heterogeneity at h={h:.2f}...",
    flush=True,
    )

    # create new parameter sets & simulate individual units
    for val in vals:
        unit_params = set_fn(baseline_params, val)
        t, V = sim_fn(unit_params)

        V_traces.append(V)

    V_traces = np.array(V_traces)
    pop_mean_V = np.mean(V_traces, axis=0)

    return t, pop_mean_V, V_traces, vals

# this stores post transient results and raw traces at the same time and i probably want to change that later for cleanliness
# i also might want to refactor to remove the four_panel argument
# and create a way for the sim that shows dephasing to run without forcing the user to change the duration in config.py
def hetero_sweep(
    baseline_params,
    h_vals,
    sim_fn,
    set_fn,
    half_widths,
    param_to_vary,
    unit_traces=True,
    four_panel=False,
    seed=37,
):
    """
    Model agnostic heterogeneous sweep fn. Simulates heterogeneous ensembles for each h level, creates dataframe of records from the runs, and assists with plotting four panel diagram if unit_traces is False and four_panel is True
    """

    if param_to_vary == "a" or param_to_vary == "tau":
        model = "FHN"
    else:
        model = "JR"

    plot_data = []

    t_homo, V = sim_fn(baseline_params)
    homo_stats = stats(t_homo, V)

    records = []

    for h in h_vals:
        t, pop_mean_V, V_traces, _ = hetero_sim(
            baseline_params=baseline_params,
            h=h,
            half_widths=half_widths,
            sim_fn=sim_fn,
            set_fn=set_fn,
            param_to_vary=param_to_vary,
            seed=seed,
        )

        hetero_stats = stats(t, pop_mean_V)

        record = {
            "model": model,
            "parameter": param_to_vary,
            "h": h,
            "homo_mean": homo_stats["mean"],
            "homo_std": homo_stats["std"],
            "homo_dom_freq": homo_stats["dom_freq"],
            "homo_peak_to_peak": homo_stats["peak to peak"],
            "hetero_mean": hetero_stats["mean"],
            "hetero_std": hetero_stats["std"],
            "hetero_dom_freq": hetero_stats["dom_freq"],
            "hetero_peak_to_peak": hetero_stats["peak to peak"],
        }

        record["delta_mean"] = abs(hetero_stats["mean"] - homo_stats["mean"])

        record["delta_std"] = abs(hetero_stats["std"] - homo_stats["std"])

        record["delta_dom_freq"] = abs(
            hetero_stats["dom_freq"] - homo_stats["dom_freq"]
        )

        record["delta_peak_to_peak"] = abs(
            hetero_stats["peak to peak"] - homo_stats["peak to peak"]
        )

        records.append(record)

        if unit_traces:
            plot_homo_vs_hetero(
                model=model,
                param_to_vary=param_to_vary,
                h=h,
                t=t,
                V_traces=V_traces,
                pop_mean_V=pop_mean_V,
                V=V,
                unit_traces=unit_traces,
            )
        else:
            plot_data.append(
                {
                    "model": model,
                    "parameter": param_to_vary,
                    "h": h,
                    "t": t,
                    "homo_trace": V,
                    "hetero_trace": pop_mean_V,
                }
            )

    if not unit_traces and four_panel:
        plot_four_panel_hetero(plot_data=plot_data)

    results_df = pd.DataFrame(records)

    return results_df, plot_data
