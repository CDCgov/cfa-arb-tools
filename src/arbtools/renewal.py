try:
    import numpy as np
    import numpy.typing as npt
    import scipy.optimize

    HAS_IMPORTS = True
except Exception:
    HAS_IMPORTS = False


class DiscreteRenewal:
    def __init__(
        self,
        gi_dist: npt.ArrayLike,
        initial_incidence_rate: float,
        reproduction_number: npt.ArrayLike,
        delta_t: float,
    ):
        """
        A discrete-time renewal equation solver. Given a generation interval distribution,
        initial incidence rate, and time-varying reproduction number, solve for future
        incidence counts.

        The length of `reproduction_number`, call it T, determines the length of the
        simulation. The simulation runs from t=0 to t=T*Δt; the last time slice begins at
        time (T-1)*Δt.

        Args:
            gi_pmf: Generation interval distribution, discretized to the mass per time slice.
              Note that these are masses, *not* densities!
            initial_incidence_rate: Note this is the incidence *rate* per unit time, which is
              not equal to the incident number of infections in the first slice unless Δt = 1.
            reproduction_number: R_t ~= R(t * Δt)
            delta_t: Duration of time slices, measured in time units. Write as Δt.
        """
        if not HAS_IMPORTS:
            raise ImportError("NumPy is required")

        self.gi_dist: npt.NDArray[np.float64] = np.array(gi_dist, dtype=float)
        self.K = len(self.gi_dist)
        assert self.K > 0
        assert self.gi_dist[0] == 0.0

        self.reproduction_number: npt.NDArray[np.float64] = np.array(
            reproduction_number, dtype=float
        )
        self.T = len(self.reproduction_number)
        self._reproduction_number = np.concat(
            (np.zeros(self.K - 1), self.reproduction_number)
        )
        assert len(self._reproduction_number) == self.K + self.T - 1

        self.delta_t = delta_t
        assert self.delta_t > 0.0

        self.initial_growth_increment = (
            self.solve_initial_growth_rate(
                w=self.gi_dist, R0=self.reproduction_number[0], delta_t=self.delta_t
            )
            * self.delta_t
        )

        self.initial_incidence_rate = initial_incidence_rate
        assert self.initial_incidence_rate >= 0.0

    def run(self) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """
        Internally, this function infers incidence for times before the start. This
        initialization period is one slice shorter than the length of the gi pmf. To
        see why, consider the reproduction numbers and gi pmf we have at the start:

        ```
        xxRRRR...
        wwwxxx...
        ```

        We infer the initial growth rate and project that back in time to get
        initialized infections:

        ```
        xxRRRR...
        IIIxxx...
        wwwxxx...
        ```

        Returns:
            Array of the times at the start of each time slice, and array of the number of
            incident infections in each time slice
        """
        # the time at the *start* of each slice
        t = (
            np.linspace(-(self.K - 1), self.T - 1, num=self.K + self.T - 1)
            * self.delta_t
        )
        assert 0.0 in t

        # incidence vector
        incidence = np.empty_like(t)
        # for t<0, set an initial incidence series, by sending the growth
        # increment backwards in time. Note that the initial per-slice incidence is
        # the initial *rate* times Δt, i.e., we assume the rate is constant over the first
        # slice.
        incidence[0 : self.K] = (
            self.initial_incidence_rate
            * self.delta_t
            * np.exp(
                self.initial_growth_increment
                * np.linspace(-(self.K - 1), 0.0, num=self.K)
                * self.delta_t
            )
        )

        self._convolve(Ii=incidence, w=self.gi_dist, Ri=self._reproduction_number)
        t_out = t[self.K - 1 :]
        incidence_out = incidence[self.K - 1 :]
        assert len(t_out) == self.T, (
            f"Output length {len(t_out)} does not match input length {self.T}"
        )
        assert len(t_out) == len(incidence_out)

        return (t_out, incidence_out)

    @staticmethod
    def solve_initial_growth_rate(
        w: npt.NDArray[np.float64], R0: float, delta_t: float, sup_r0: float = 1e6
    ) -> float:
        """
        Args:
            w: gi pmf
            R0: initial reproduction number R(t=0)
            delta_t: Δt
            sup_r0: Upper bound on r(0), used for bracketed root finding

        Returns:
            initial growth rate r(t=0)
        """
        K = len(w)
        k = np.arange(0, K, step=1)
        assert len(k) == K

        def f(r0: float) -> float:
            return 1.0 / R0 - np.dot(np.exp(-r0 * k * delta_t), w)

        sol = scipy.optimize.root_scalar(f=f, bracket=(0.0, sup_r0))
        if sol.converged:
            return sol.root
        else:
            raise RuntimeError(sol.flag)

    @staticmethod
    def _convolve(
        Ii: npt.NDArray[np.float64],
        w: npt.NDArray[np.float64],
        Ri: npt.NDArray[np.float64],
    ) -> None:
        """
        In-place discrete convolution

        The input incidence, which must have the first `len(w)` items initialized,
        is convolved with `w` in-place.

        Args:
            Ii: incidence (infections per time slice)
            w: gi pmf
            Ri: reproduction number for each time slice
        """
        K = len(w)

        if not (Ii[: (K + 1)] >= 0.0).all():
            raise ValueError("Negative values in initial incidence")

        for i in range(len(w), len(Ii)):
            Ii[i] = Ri[i] * np.dot(Ii[(i - K) : i], w[::-1])
