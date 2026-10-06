from arbtools.dist import scipy_negbin_parameters


def test_scipy_negbin_parameters():
    assert scipy_negbin_parameters(mu=2.0, k=4.0) == {"p": 2.0 / 3, "n": 4.0}
    assert scipy_negbin_parameters(mean=2.0, variance=4.0) == {"p": 0.5, "n": 2.0}
