def cut_transient(t, transient_frac=0.2):
    """Return a Boolean mask excluding the initial transient fraction of t"""
    end = t[0] + transient_frac * (t[-1] - t[0])
    return t >= end


def rescale_domain(dataframes, max_h=0.5):
    """Takes a percent of the heterogeneity levels domain, keeps only the data that falls within that range, and rescales the new h range to 0-1. Retains original h values just in case"""
    # so we don't alter the input data
    restricted = {}

    for test_key, df_original in dataframes.items():

        # also so we don't alter the input data
        df = df_original.copy()
        # keep only rows where h is <= max_h
        # .loc keeps only the true rows in the mask
        # and we copy to make sure we don't mess with the original
        df = df.loc[df["h"] <= max_h].copy()

        # puts original h values in a special new column
        df["original_h"] = df["h"]
        # rescales working h from 0-0.5 to 0-1
        # prevents the inner-domain raw area under curve from being smaller just because its horizontal axis ends at 0.5
        df["h"] = df["h"] / max_h

        restricted[test_key] = df

    return restricted


