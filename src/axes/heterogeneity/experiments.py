from functools import partial
import numpy as np
import pandas as pd

# for functional effect matching
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from scipy.signal import find_peaks

from src.axes.heterogeneity.hetero_generation import hetero_vals
from src.analysis.sweeps import stats
from src.analysis.math import jensen_shannon_spectral_distance, baseline_normalized_rmse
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
    sim_duration=None,  # optional longer horizon for the dephasing demonstration
    plot_transient_end=None,  # plot cutoff only
    plot_fn=plot_homo_vs_hetero,  # allow the demo to select its dedicated plot
):
    """
    Model agnostic heterogeneous sweep fn. Simulates heterogeneous ensembles for each h level, creates dataframe of records from the runs, and assists with plotting four panel diagram if unit_traces is False and four_panel is True
    """

    if param_to_vary == "a" or param_to_vary == "tau":
        model = "FHN"
    else:
        model = "JR"

    # apply the same optional duration to the baseline and every heterogeneous unit
    if sim_duration is not None:
        # partial creates a new function with the specified t_end argument pre-filled, will be used each time sim_fn is called from here on out
        sim_fn = partial(sim_fn, t_end=sim_duration)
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

        # for the new feature extraction set, make sure everything is valid
        if t.shape != t_homo.shape or not np.allclose(t, t_homo, rtol=1e-10, atol=1e-12):
            raise ValueError("Baseline and heterogeneous traces must share the same time grid.")
        spectral_distance = jensen_shannon_spectral_distance(t, V, pop_mean_V)
        if not np.isfinite(spectral_distance):
            print(
                f"WARNING: undefined spectral distance — {model} {param_to_vary}, "
                f"seed={seed}, h={h:g}. A trace may be flat or have unusable spectral power. "
                "No substitute value will be used; scoring will stop for review.",
                flush=True,
            )
        normalized_rmse = baseline_normalized_rmse(t, V, pop_mean_V)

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
            "spectral_distance": spectral_distance,
            "normalized_rmse": normalized_rmse,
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
            plot_fn(
                model=model,
                param_to_vary=param_to_vary,
                h=h,
                t=t,
                V_traces=V_traces,
                pop_mean_V=pop_mean_V,
                V=V,
                unit_traces=unit_traces,
                transient_end=plot_transient_end,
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


def functional_effect_sweep(
    baseline_params,
    parameter_vals,
    parameter_name,
    baseline_value,
    set_fn,
    sim_fn,
    model,
):
    """Sweep a parameter and show its sampled frequency range relative to baseline.
    baseline_params: canonical param dictionary
    parameter_vals: list of test values to sweep for the parameter
    parameter_name: name used in output DF and plot
    baseline_value: the canonical value of the parameter
    set_fn: creates a copy of the parameter dictionary with the specified value set
    sim_fn: function to run the simulation with the given parameters, returns time and trace arrays
    model: identifier for the model being used, for printing and figures

    Returns:
        results_df: DataFrame containing the results of the sweep
        plot_data: list of dictionaries containing the plot data for each parameter value
    
    """

    # simulates the baseline condition, no heterogeneity
    t_base, trace_base = sim_fn(set_fn(baseline_params, baseline_value))
    # make sure the baseline trace is continuously useful
    baseline_ptp = np.ptp(trace_base[int(0.8 * len(trace_base)):])
    if baseline_ptp <= 1e-12:
        raise ValueError("The baseline needs measurable late oscillations.")


    def measure(t, trace):
        # calculate p2p amplitude of mid and final sections of the trace
        n = len(trace)
        previous = trace[int(0.6 * n):int(0.8 * n)]
        final = trace[int(0.8 * n):]
        previous_ptp = np.ptp(previous)
        final_ptp = np.ptp(final)

        # use the last 40% for frequency measurements so more cycles are available
        # find_peaks imported from scipy.signal, returns the indices of the peaks and their properties
        # prominence: minimum height of the peak relative to the surrounding signal
        late_t = t[int(0.6 * n):]
        late_trace = trace[int(0.6 * n):]
        prominence = max(0.1 * np.ptp(late_trace), 0.001 * baseline_ptp)
        peaks, _ = find_peaks(late_trace, prominence=prominence)

        # tiny traces or too few peaks should mean no estimate of frequency
        frequency = np.nan
        if len(peaks) >= 3 and final_ptp > 0.001 * baseline_ptp:
            frequency = 1.0 / np.median(np.diff(late_t[peaks]))

        return {
            "oscillation_frequency": frequency,
            "peak_count": len(peaks),
            "previous_peak_to_peak": previous_ptp,
            "final_peak_to_peak": final_ptp,
            # stability ratio: ratio of the final peak-to-peak amplitude to the previous peak-to-peak amplitude, shows how much ptp changes
            "stability_ratio": final_ptp / previous_ptp if previous_ptp > 1e-12 else np.nan,
        }

    # capture the baseline frequency using the baseline trace
    baseline_frequency = measure(t_base, trace_base)["oscillation_frequency"]
    if not np.isfinite(baseline_frequency):
        raise ValueError("Baseline peaks are not clear enough to estimate frequency.")

    
    records = [] # will hold one measurement dictionary per parameter value
    # build unique list of parameter vals + baseline value
    values = np.sort(np.unique(np.append(parameter_vals, baseline_value)))
    # run the parameter sweep!
    for index, value in enumerate(values, start=1):
        # flush = True makes it display immediately
        print(f"{model} {parameter_name} calibration: {index}/{len(values)}", flush=True)
        if value == baseline_value:
            t, trace = t_base, trace_base
        else:
            t, trace = sim_fn(set_fn(baseline_params, value))

        # add frequency info
        record = measure(t, trace)
        record[parameter_name] = value
        record["baseline_frequency"] = baseline_frequency
        record["relative_frequency_change"] = (
            record["oscillation_frequency"] - baseline_frequency
        ) / baseline_frequency
        records.append(record)

    results_df = pd.DataFrame(records)

    # make sure whole frequency range is valid
    if results_df["oscillation_frequency"].isna().any():
        range_label = "Frequency range incomplete: some points have no reliable estimate."
    else:
        minimum_frequency = results_df["oscillation_frequency"].min()
        maximum_frequency = results_df["oscillation_frequency"].max()
        relative_spread = (maximum_frequency - minimum_frequency) / baseline_frequency
        range_label = f"Total spread: {relative_spread:.2%} of baseline frequency"

    print(f"\n{model} {parameter_name}: interval [{values.min():g}, {values.max():g}]")
    print(range_label, flush=True)

    # plotting
    # one figure with two subplots: relative frequency change and late-window peak-to-peak
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(7, 6))
    axes[0].plot(results_df[parameter_name], results_df["relative_frequency_change"], marker="o")
    axes[0].axhline(0, color="gray", linestyle=":")
    axes[0].yaxis.set_major_formatter(PercentFormatter(xmax=1))
    axes[0].set_ylabel("Frequency change from baseline")
    axes[0].set_title(range_label, fontsize=10)
    axes[1].plot(results_df[parameter_name], results_df["final_peak_to_peak"], marker="o")
    axes[1].set_ylabel("Late-window peak-to-peak")
    axes[1].set_xlabel(parameter_name)
    for ax in axes:
        ax.axvline(baseline_value, color="gray", linestyle="--", label="Baseline parameter")
    axes[0].legend()
    fig.suptitle(f"{model} {parameter_name} functional effect matching sweep")
    fig.tight_layout(rect=(0, 0, 1, 0.93))

    # keep the plots sequential
    plt.show(block=False)
    while plt.fignum_exists(fig.number):
        plt.pause(0.1)

    return results_df


def find_matched_half_width(results_df, parameter_name, baseline_value, spread):
    """
    Find the half-width of the parameter interval that matches the given spread of relative frequency changes.
    This function is only used for the stricter matching criteria, where the intervals between models must share the same frequency spread while remaining symmetric to enable mean preservation.

    Parameters:
    results_df (pd.DataFrame): DataFrame containing the sweep results.
    parameter_name (str): Name of the parameter being swept.
    baseline_value (float): Baseline value of the parameter.
    spread (float): Target spread of relative frequency changes.

    Returns:
    tuple: Selected half-width, achieved relative frequency spread, and absolute difference from the target spread.
    """

    # doesn't change the original
    df = results_df.sort_values(by=parameter_name)
    # takes the first row's baseline frequency as the reference
    baseline_frequency = df["baseline_frequency"].iloc[0]
    lower_limit = baseline_value - df[parameter_name].min()
    upper_limit = df[parameter_name].max() - baseline_value
    # min because symmetric interval should stay inside the valid range
    max_half_width = min(lower_limit, upper_limit)

    # build a list of candidate half-widths that also function as the upper bound of the interval
    half_widths = [0.0]
    for value in df[parameter_name]:
        width = value - baseline_value

        if width > 0 and width <= max_half_width + 1e-10:
            half_widths.append(width)

    best_half_width = None
    best_spread = None
    smallest_difference = float("inf")

    # check if we have a matching simulation at the lower bound of the interval
    for half_width in half_widths:
        lower_bound = baseline_value - half_width
        upper_bound = baseline_value + half_width

        lower_sampled = np.isclose(df[parameter_name], lower_bound, rtol=0, atol=1e-10).any()

        if not lower_sampled:
            continue

        # loc selects the rows within the interval, including a small tolerance for floating-point errors
        interval_df = df.loc[
            (df[parameter_name] >= lower_bound - 1e-10) & (df[parameter_name] <= upper_bound + 1e-10)
        ]

        frequencies = interval_df["oscillation_frequency"]
        if frequencies.isna().any():
            continue

        min_frequency = frequencies.min()
        max_frequency = frequencies.max()
        candidate_spread = (max_frequency - min_frequency) / baseline_frequency
        difference = abs(candidate_spread - spread)
        if difference < smallest_difference:
            smallest_difference = difference
            best_half_width = half_width
            best_spread = candidate_spread


    if best_half_width is None:
        raise ValueError("No valid symmetric interval was found.")
    
    return best_half_width, best_spread, smallest_difference


def check_spread_match(achieved_spread, target_spread, tolerance=0.02):
    """Return the error relative to the target and whether it meets the tolerance.
       Helps to determine whether the half width selected for the model(s) with the larger frequency spreads are appropriate.
    """
    if not np.isfinite(target_spread) or target_spread <= 0:
        raise ValueError("Target spread must be a positive, finite number.")
    if not np.isfinite(achieved_spread) or achieved_spread < 0:
        raise ValueError("Achieved spread must be a nonnegative, finite number.")
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Tolerance must be a nonnegative, finite number.")

    relative_error = abs(achieved_spread - target_spread) / target_spread
    passed = relative_error <= tolerance
    # allow tiny rounding differences exactly at the tolerance boundary
    if np.isclose(relative_error, tolerance, rtol=0, atol=1e-12):
        passed = True

    return relative_error, passed
