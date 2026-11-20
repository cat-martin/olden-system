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
    """Integrate equally weighted std deviation, spectral distance, and normalized RMSE."""
    if not dataframes:
        raise ValueError("No feature tables were supplied.")
    raw_scores = {}

    for test_key, df_original in dataframes.items():
        df = df_original.copy().sort_values("h")

        # adjust scoring for three features: std deviation, spectral distance, and normalized RMSE
        required = {"h", "homo_std", "hetero_std", "spectral_distance", "normalized_rmse"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(
                f"{test_key} is missing features {sorted(missing)}. "
                "Recalculate features from saved traces before using three-feature scoring."
            )
        if len(df) < 2 or df["h"].duplicated().any():
            raise ValueError(f"{test_key} needs at least two distinct h levels, one row per level.")
        if not np.isfinite(df[sorted(required)].to_numpy(dtype=float)).all():
            raise ValueError(f"{test_key} has undefined or nonfinite required features; cannot calculate a three-feature score.")
        if (df[["hetero_std", "spectral_distance", "normalized_rmse"]] < 0).any().any():
            raise ValueError(f"{test_key} has negative feature values.")

        # catch division by zero errors
        # boolean condition on pandas df creates a series
        # any asks if any val in the series is true
        if (df["homo_std"] <= 1e-12).any():
            raise ValueError(
                f"{test_key} has a zero homogeneous standard deviation ---> normalized distance from reference is undefined"
            )

        # former two-feature baseline check, retained for reference:
        # if (df["homo_peak_to_peak"].abs() <= 1e-12).any():
        #     raise ValueError(
        #         f"{test_key} has a zero homogeneous peak-to-peak range ---> normalized distance from reference is undefined"
        #     )

        # calculate distance from reference
        std_deviation = (df["hetero_std"] - df["homo_std"]).abs() / df["homo_std"].abs()

        # Spectral distance and RMSE are already normalized during extraction.
        combined_degradation = (
            std_deviation + df["spectral_distance"] + df["normalized_rmse"]
        ) / 3

        # Former two-feature score, retained for reference:
        # ptp_deviation = (
        #     df["hetero_peak_to_peak"] - df["homo_peak_to_peak"]
        # ).abs() / df["homo_peak_to_peak"].abs()
        # combined_degradation = (std_deviation + ptp_deviation) / 2

        # area under degradation-versus-h curve
        raw_scores[test_key] = np.trapezoid(combined_degradation, df["h"])

    maximum_score = max(raw_scores.values())

    relative_scores = {
        test_key: 10 * raw_score / maximum_score if maximum_score > 0 else 0.0
        for test_key, raw_score in raw_scores.items()
    }

    return raw_scores, relative_scores


# this borrows denominator from min-max normalization
def calculate_range_normalized_scores(dataframes):
    """
    Change only std-deviation normalization to its observed range per test/seed.
    Spectral distance and normalized RMSE keep their primary definitions.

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

        # validity checks for the three-feature scoring method
        required = {"h", "homo_std", "hetero_std", "spectral_distance", "normalized_rmse"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"{test_key} is missing features {sorted(missing)}; recalculate features from saved traces.")
        if len(df) < 2 or df["h"].duplicated().any():
            raise ValueError(f"{test_key} needs at least two distinct h levels, one row per level.")
        if not np.isfinite(df[sorted(required)].to_numpy(dtype=float)).all():
            raise ValueError(f"{test_key} has undefined or nonfinite required features.")
        if (df[["homo_std", "hetero_std", "spectral_distance", "normalized_rmse"]] < 0).any().any():
            raise ValueError(f"{test_key} has negative feature values.")

        # range across homogeneous and heterogeneous std values for this test/seed
        std_min = min(
            df["homo_std"].min(),
            df["hetero_std"].min(),
        )
        std_max = max(
            df["homo_std"].max(),
            df["hetero_std"].max(),
        )
        std_range = std_max - std_min

        # former peak-to-peak range (replaced with RMSE and Jensen-Shannon):
        # ptp_min = min(df["homo_peak_to_peak"].min(), df["hetero_peak_to_peak"].min())
        # ptp_max = max(df["homo_peak_to_peak"].max(), df["hetero_peak_to_peak"].max())
        # ptp_range = ptp_max - ptp_min

        # check for div zero errors
        if std_range <= 1e-12:
            raise ValueError(
                f"{test_key} has zero std. dev. range ---> range normalized deviation is undefined"
            )
        # if ptp_range <= 1e-12:
        #     raise ValueError(f"{test_key} has a zero peak-to-peak range.")

        # results are pandas series w/ one value per retained h level
        # |X_h - X_0| / (X_max - X_min)
        std_dev = (df["hetero_std"] - df["homo_std"]).abs() / std_range

        combined_degradation = (std_dev + df["spectral_distance"] + df["normalized_rmse"]) / 3

        # former two-feature composite:
        # ptp_dev = (df["hetero_peak_to_peak"] - df["homo_peak_to_peak"]).abs() / ptp_range
        # combined_degradation = (std_dev + ptp_dev) / 2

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
        test_key: 10 * raw_score / max_score if max_score > 0 else 0.0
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
