"""
Statistical distributions convenience functions
"""


def scipy_negbin_parameters(**kwargs: float) -> dict[str, float]:
    """
    Put negative binomial parameters into scipy-canonical form.

    Args:
        kwargs: Keys are one of `mean` and `variance`, or `mu` and `k`

    Returns:
        dict with keys `p` and `n`, compatible with scipy.stats.nbinom
    """
    assert set(kwargs.keys()) in [{"mean", "variance"}, {"mu", "k"}]
    if "mean" in kwargs:
        mu = kwargs["mean"]
        k = mu**2 / (kwargs["variance"] - mu)
    elif "mu" in kwargs:
        mu = kwargs["mu"]
        k = kwargs["k"]

    p = 1.0 / (1.0 + mu / k)
    return {"p": p, "n": k}
