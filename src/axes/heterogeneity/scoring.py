import numpy as np
from statsmodels.stats.weightstats import DescrStatsW


def summarize_scores(scores):
    """Summarize seed-level raw scores with a 95% t interval for their mean."""
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 1 or scores.size < 2:
        raise ValueError("At least two seed scores are needed.")
    if not np.isfinite(scores).all():
        raise ValueError("Scores must not contain missing or infinite values.")

    # create a DescrStatsW object to calculate the mean, std, and confidence interval
    stats = DescrStatsW(scores, ddof=1)
    lower, upper = stats.tconfint_mean(alpha=0.05)
    return {
        "n_seeds": len(scores),
        "mean": stats.mean,
        "std": stats.std,
        "ci_lower": lower,
        "ci_upper": upper,
    }


# based on distance from baseline normalization
def calculate_relative_fragility_scores(dataframes):
    """Takes dataframes dictionary with one dataframe for each test, and calculates relative fragility scores for each model-parameter test using distance-from-reference normalization"""
    raw_scores = {}

    for test_key, df_original in dataframes.items():
        df = df_original.copy().sort_values("h")

        # catch division by zero errors
        # boolean condition on pandas df creates a series
        # any asks if any val in the series is true
        if (df["homo_std"].abs() <= 1e-12).any():
            raise ValueError(
                f"{test_key} has a zero homogeneous standard deviation ---> normalized distance from reference is undefined"
            )

        if (df["homo_peak_to_peak"].abs() <= 1e-12).any():
            raise ValueError(
                f"{test_key} has a zero homogeneous peak-to-peak range ---> normalized distance from reference is undefined"
            )

        # calculate distance from reference
        std_deviation = (df["hetero_std"] - df["homo_std"]).abs() / df["homo_std"].abs()

        ptp_deviation = (
            df["hetero_peak_to_peak"] - df["homo_peak_to_peak"]
        ).abs() / df["homo_peak_to_peak"].abs()

        # equal weighting mean
        combined_degradation = (std_deviation + ptp_deviation) / 2

        # area under degradation-versus-h curve
        raw_scores[test_key] = np.trapezoid(combined_degradation, df["h"])

    maximum_score = max(raw_scores.values())

    relative_scores = {
        test_key: 10 * raw_score / maximum_score
        for test_key, raw_score in raw_scores.items()
    }

    return raw_scores, relative_scores


# this borrows denominator from min-max normalization
def calculate_range_normalized_scores(dataframes):
    """
    Will be used in robustness.py to test an alternate feature normalization method to see if the main results hold.

    dataframes - the per-test feature dataframes pulled from the official analysis CSVs; has structure:
    {
    "FHN a": dataframe,
    "FHN tau": dataframe,
    "JR v0": dataframe,
    "JR q": dataframe,
    }
    """

    raw_scores = {}

    for test_key, df_original in dataframes.items():
        # sort just in case something got shuffled on the way here
        df = df_original.copy().sort_values("h")

        # for the v 1.0 analysis run, we don't need to include the homo stats here but it's safe for later
        std_min = min(
            df["homo_std"].min(),
            df["hetero_std"].min(),
        )
        std_max = max(
            df["homo_std"].max(),
            df["hetero_std"].max(),
        )
        std_range = std_max - std_min

        ptp_min = min(
            df["homo_peak_to_peak"].min(),
            df["hetero_peak_to_peak"].min(),
        )
        ptp_max = max(
            df["homo_peak_to_peak"].max(),
            df["hetero_peak_to_peak"].max(),
        )
        ptp_range = ptp_max - ptp_min

        # check for div zero errors
        if std_range <= 1e-12:
            raise ValueError(
                f"{test_key} has zero std. dev. range ---> range normalized deviation is undefined"
            )
        if ptp_range <= 1e-12:
            raise ValueError(
                f"{test_key} has a zero peak to peak range ---> range normalized deviation is undefined"
            )

        # results are pandas series w/ one value per retained h level
        # |X_h - X_0| / (X_max - X_min)
        std_dev = (df["hetero_std"] - df["homo_std"]).abs() / std_range

        ptp_dev = (
            df["hetero_peak_to_peak"] - df["homo_peak_to_peak"]
        ).abs() / ptp_range

        combined_degradation = (std_dev + ptp_dev) / 2

        # calculates area under curve of combined deg as h increases
        # area stored under current test name
        raw_scores[test_key] = np.trapezoid(
            combined_degradation,
            df["h"],
        )

    # now we do max relative scaling for the final scores
    max_score = max(raw_scores.values())

    # calculates 10(S_raw/ (S_raw_max))
    # largest score becomes exactly 10
    relative_scores = {
        test_key: 10 * raw_score / max_score
        for test_key, raw_score in raw_scores.items()
    }

    return raw_scores, relative_scores


# combines the test scores per model using equal weighting of raw AUC values
def calculate_model_fragility_scores(raw_scores):
    """
    Accepts raw AUC dictionary indexed by test key, calculates one fragility score per model & performs max normalization on the AUC
    """

    model_tests = {
        "FHN": ["FHN a", "FHN tau"],
        "JR": ["JR q", "JR v0"],
    }

    required_keys = {"FHN a", "FHN tau", "JR v0", "JR q"}

    # make sure this doesn't fail silently
    missing_keys = required_keys - raw_scores.keys()
    if missing_keys:
        raise KeyError(
            f"Missing required test scores for model-level fragility calculation: {missing_keys}"
        )

    model_raw_scores = {
        "FHN": [],
        "JR": [],
    }

    for test_key, score in raw_scores.items():
        if test_key in model_tests["FHN"]:
            model_raw_scores["FHN"].append(score)
        elif test_key in model_tests["JR"]:
            model_raw_scores["JR"].append(score)

    # averages raw AUC for each model
    # remember that iterating directly over a dict returns keys
    for model in model_tests:
        model_raw_scores[model] = np.mean(model_raw_scores[model])

    # max normalize them
    max_score = max(model_raw_scores.values())

    # calculates 10(S_raw/ (S_raw_max))
    # largest score becomes exactly 10
    relative_scores = {
        model_key: 10 * raw_score / max_score
        for model_key, raw_score in model_raw_scores.items()
    }

    return model_raw_scores, relative_scores
