import numpy as np
from numpy.testing import assert_allclose

from arbtools.renewal import DiscreteRenewal


class TestSolveInitialGrowthIncrement:
    def test_zero_R0(self):
        """R(0) = 0 ==> growth rate = 0"""
        assert (
            DiscreteRenewal.solve_initial_growth_rate(
                w=np.array([0.0, 0.0, 1.0]), delta_t=1.0, R0=1.0
            )
            == 0.0
        )

    def test_simple(self):
        """
        When all the g.i. mass is in a single slice at index k*, then you can solve the
        root finding equation by hand
        """
        delta_t = 0.1
        kstar = 2
        R0 = 2.0

        w = np.zeros(kstar + 1)
        w[kstar] = 1.0

        current = DiscreteRenewal.solve_initial_growth_rate(w=w, delta_t=delta_t, R0=R0)
        expected = (np.log(R0) + np.log(1.0)) / (kstar * delta_t)

        assert np.isclose(current, expected)


class TestRenewal:
    def test_simple(self):
        r = DiscreteRenewal(
            gi_dist=np.array([0.0, 1.0]),
            initial_incidence_rate=1.0,
            reproduction_number=np.array([1.1] * 6),
            delta_t=1.0,
        )

        t, inc = r.run()

        assert_allclose(t, [0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
        assert_allclose(inc, [1.0, 1.0, 1.1, 1.1, 1.21, 1.21])
