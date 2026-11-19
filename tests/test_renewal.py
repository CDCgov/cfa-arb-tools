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
    def test_simple(self, inc0: float, R: float, n_simulation_slices: int = 6):
        """For a trivial g.i. distribution, growth is exponential, according to R"""
        r = DiscreteRenewal(
            gi_dist=np.array([0.0, 1.0]),
            initial_incidence_rate=inc0,
            reproduction_number=np.array([R] * n_simulation_slices),
            delta_t=1.0,
        )

        times, incidence = r.run()

        assert_allclose(
            times,
            np.linspace(
                0.0,
                float(n_simulation_slices) - 1.0,
                num=n_simulation_slices,
            ),
        )
        assert_allclose(
            incidence,
            inc0 * R ** np.arange(0, n_simulation_slices),
        )

    def test_longer_prezero_initialization(self):
        r = DiscreteRenewal(
            gi_dist=np.array([0.0, 0.25, 0.75]),
            initial_incidence_rate=1.0,
            reproduction_number=np.array([1.0] * 4),
            delta_t=1.0,
            n_prezero_slices=5,
        )

        times, incidence = r.run()

        assert_allclose(times, np.arange(4.0))
        assert_allclose(incidence, np.ones(4))
        assert r.zero_time_array_index == 5
        assert r._time_indices.tolist() == list(range(-5, 4))

    @pytest.mark.parametrize("n_prezero_slices", [0, 1])
    def test_prezero_initialization_must_cover_gi(self, n_prezero_slices: int):
        with pytest.raises(ValueError, match="n_prezero_slices"):
            DiscreteRenewal(
                gi_dist=np.array([0.0, 0.25, 0.75]),
                initial_incidence_rate=1.0,
                reproduction_number=np.array([1.0]),
                delta_t=1.0,
                n_prezero_slices=n_prezero_slices,
            )
