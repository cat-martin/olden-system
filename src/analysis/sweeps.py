import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from src.analysis.math import cut_transient

def stats(t, y_axis, transient_frac=0.2):
    """
    A function that takes the output of a sim and produces a record of the sim's stats.
    The transient_frac parameter calculates the percentage of the simulation data to remove from the beginning.
    """
    # assumes sim doesn't start at zero just in case
    mask = cut_transient(t, transient_frac)
    # cut out the transient
    t_cut = t[mask]
    y_cut = y_axis[mask]

    y_mean = np.mean(y_cut)
    y_std = np.std(y_cut)

    # leave frequency undefined when the trace is effectively flat
    dominant_freq = np.nan

    if not np.allclose(y_cut, y_mean, rtol=0, atol=1e-12):
        # Estimate the peak between FFT bins using its two neighbors.
        dt = t_cut[1] - t_cut[0]
        freqs = np.fft.rfftfreq(len(y_cut), d=dt)
        spectrum = np.abs(np.fft.rfft(y_cut - y_mean))

        dominant_idx = np.argmax(spectrum[1:]) + 1
        # Keep the bin-center estimate unless interpolation is usable.
        dominant_freq = freqs[dominant_idx]

        # to do interpolation the peak needs both neighbors (can't be at the edges)
        if 1 < dominant_idx < len(spectrum) - 1:
            # extract magnitudes of three points
            left = spectrum[dominant_idx - 1]
            center = spectrum[dominant_idx]
            right = spectrum[dominant_idx + 1]
            # do the three points bend up or down
            curvature = left - 2 * center + right

            # if it's finite and they bend down, do the interpolation
            if np.isfinite(curvature) and curvature < 0:
                # offset is how far the peak of the parabola is from the center bin, in units of bins
                offset = 0.5 * (left - right) / curvature
                # offset is measured in bins, bounded by the two neighbors, so it should be between -0.5 and 0.5
                if np.isfinite(offset) and abs(offset) <= 0.5:
                    bin_width = freqs[1] - freqs[0]
                    dominant_freq = freqs[dominant_idx] + offset * bin_width


    amplitude = np.ptp(y_cut)

    return {
        "mean": y_mean,
        "std": y_std,
        "dom_freq": dominant_freq,
        "peak to peak": amplitude,
    }

# revision of sweep logic, improved from initial sweeps to consider late amplitude changes rather than absolute amplitude
def persistent_parameter_sweep(
    baseline_params,
    parameter_vals,
    parameter_name,
    set_fn,
    sim_fn,
):

    '''
    model agnostic improved sweep fn
    call it like:
    jr_v_results = persistent_parameter_sweep(
        baseline_params=base_jr_params,
        parameter_vals=np.linspace(5.5, 6.5, 51),
        parameter_name="v0",
        set_fn=set_v_vals,
        sim_fn=lambda params: simulate_jr(params, t_end=10.48),
    )
    '''
    records = []

    for value in parameter_vals:
        sweep_params = set_fn(baseline_params, value)
        t, trace = sim_fn(sweep_params)

        n = len(trace)

        prev = trace[int(0.60 * n) : int(0.80 * n)]
        final = trace[int(0.80 * n) :]

        # peak to peak range of 2nd to last and last 20% of the sim
        prev_ptp = np.ptp(prev)
        final_ptp = np.ptp(final)

        # not using this yet, but want a number to tell me how much oscillations are changing so i can refine operating intervals later
        # avoiding zero issue
        stability_ratio = (
            final_ptp / prev_ptp
            if prev_ptp > 1e-12
            else np.nan
        )

        records.append(
            {
                parameter_name: value,
                "previous_peak_to_peak": prev_ptp,
                "final_peak_to_peak": final_ptp,
                "stability_ratio": stability_ratio,
            }
        )

    results_df = pd.DataFrame(records)

    model = ""

    if parameter_name in ("a", "tau"):
        model = "FHN"
    else:
        model = "JR"

    # get rid of any stale figure state
    plt.close("all")

    fig, ax = plt.subplots()

    ax.plot(
        results_df[parameter_name],
        results_df["final_peak_to_peak"],
        marker="o",
    )

    ax.set_xlabel(parameter_name)
    ax.set_ylabel("Late-window peak-to-peak")
    ax.set_title(
        f"Late Window Oscillation Persistence Sweep for "
        f"{model} {parameter_name}"
    )

    # this next part gets the windows to behave correctly - they are chaotic without it
    # don't rely on default blocking behavior. doesn't always work
    plt.show(block=False)

    # force it to wait until the figure is closed
    while plt.fignum_exists(fig.number):
        plt.pause(0.1)

    # refresh the figure state again
    plt.close("all")

    return results_df

