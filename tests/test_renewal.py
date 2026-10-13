import numpy as np
import numpy.typing as npt
import pytest
from numpy.testing import assert_allclose

from arbtools.renewal import DiscreteRenewal


class TestSolveInitialGrowthIncrement:
    @pytest.mark.parametrize("delta_t", [0.1, 1.0, 2.0])
    @pytest.mark.parametrize("kstar", [2, 5])
    @pytest.mark.parametrize("R0", [0.75, 1.0, 2.0])
    def test_simple(self, R0: float, kstar: int, delta_t: float):
        """
        When all the g.i. mass is in a single slice at index k*, then you can solve the
        root finding equation by hand
        """

        w = np.zeros(kstar + 1)
        w[kstar] = 1.0

        current = DiscreteRenewal.solve_initial_growth_rate(w=w, delta_t=delta_t, R0=R0)
        expected = (np.log(R0) + np.log(1.0)) / (kstar * delta_t)

        assert np.isclose(current, expected)

    @pytest.mark.parametrize("delta_R0", [0.1, 0.2])
    @pytest.mark.parametrize("w", [[0.0, 1.0], [0.0, 0.1, 0.3, 0.6, 0.1]])
    def test_sign(self, w: npt.ArrayLike, delta_R0: float):
        """If R(0) < 1, then r(0) < 0. If R(0) > 1, then r(0) > 0. If R(0) = 1, then r(0) = 0."""
        w = np.array(w)
        delta_t = 1.0

        def f(R0: float) -> float:
            return DiscreteRenewal.solve_initial_growth_rate(
                w=w, delta_t=delta_t, R0=R0
            )

        assert f(1.0 - delta_R0) < 0.0
        assert f(1.0 + delta_R0) > 0.0
        assert_allclose(f(1.0), 0.0)


class TestRenewal:
    @pytest.mark.parametrize("inc0", [0.5, 1.0, 2.0])
    @pytest.mark.parametrize("R", [0.9, 1.0, 1.1])
    def test_simple(self, inc0: float, R: float, T: int = 6):
        """For a trivial g.i. distribution, growth is exponential, according to R"""
        r = DiscreteRenewal(
            gi_dist=np.array([0.0, 1.0]),
            initial_incidence_rate=inc0,
            reproduction_number=np.array([R] * T),
            delta_t=1.0,
        )

        t, inc = r.run()

        assert_allclose(t, np.linspace(0.0, float(T) - 1.0, num=T))
        assert_allclose(inc, inc0 * R ** np.arange(0, T))
