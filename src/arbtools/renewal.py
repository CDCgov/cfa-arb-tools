import numpy as np
import numpy.typing as npt
import scipy.optimize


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
            gi_dist: Generation interval distribution, discretized to the mass per time slice.
                Note that these are masses, *not* densities!
            initial_incidence_rate: Note this is the incidence *rate* per unit time, which is
                not equal to the incident number of infections in the first slice unless Δt = 1.
            reproduction_number: R_t ~= R(t * Δt)
            delta_t: Duration of time slices, measured in time units. Write as Δt.
        """
        self.gi_dist: npt.NDArray[np.float64] = np.array(gi_dist, dtype=float)
        self.K = len(self.gi_dist)
        assert self.K > 0
        assert self.gi_dist[0] == 0.0

        self.reproduction_number: npt.NDArray[np.float64] = np.array(
            reproduction_number, dtype=float
        )
        self.T = len(self.reproduction_number)

        self.delta_t = delta_t
        assert self.delta_t > 0.0

        self.initial_growth_rate = self.solve_initial_growth_rate(
            w=self.gi_dist, R0=self.reproduction_number[0], delta_t=self.delta_t
        )
        self.initial_growth_increment = self.initial_growth_rate * self.delta_t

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
        # use _prefix for time series with t<0 initialization
        # steps are indexed: -(K-1), -(K-2), ..., 0, 1, ..., T-1
        self._steps = np.arange(-(self.K - 1), self.T, step=1)
        # note that the array indices and the step indices are not the same!
        # the first K-1 steps are initialization, and the K-th index is step zero
        assert self._steps[self.K - 1] == 0

        # incidence vector
        self._incidence = np.empty_like(self._steps, dtype=float)
        # for t<0, set an initial incidence series, by sending the growth
        # increment backwards in time
        self._incidence[0 : self.K] = (
            self.initial_incidence_rate
            * self.delta_t
            * np.exp(self.initial_growth_increment * np.arange(-(self.K - 1), 1))
        )
        # Note that the initial per-slice incidence (in the K-th slice, with is step zero) is
        # the initial *rate* times Δt, i.e., we assume the rate is constant over the first
        # slice.
        assert self._incidence[self.K - 1] == self.initial_incidence_rate * self.delta_t

        # the zeros for R(t<0) are arbitrary; they should never be accessed
        self._reproduction_number = np.concat(
            (np.zeros(self.K - 1), self.reproduction_number)
        )
        assert len(self._reproduction_number) == self.K + self.T - 1

        self._integrate(
            Ii=self._incidence, w=self.gi_dist, Ri=self._reproduction_number
        )

        # the time at the *start* of each slice
        self.t = self.delta_t * np.arange(self.T, dtype=np.float64)
        # incidence, with the initialization cut off
        self.incidence = self._incidence[self.K - 1 :]
        assert len(self.t) == self.T, "Wrong output length"
        assert len(self.t) == len(self.incidence), "Output lengths do not match"

        return (self.t, self.incidence)

    @staticmethod
    def solve_initial_growth_rate(
        w: npt.NDArray[np.float64], R0: float, delta_t: float, exp_bound: float = 10.0
    ) -> float:
        """
        Args:
            w: gi pmf
            R0: initial reproduction number R(t=0)
            delta_t: Δt
            exp_bound: In root finding, r(0) is bracketed by ±`exp_bound`/KΔt. This
                ensures that `np.exp` does not overflow.

        Returns:
            initial growth rate r(t=0)
        """
        if R0 == 1.0:
            return 0.0

        K = len(w)
        k = np.arange(0, K, step=1)
        assert len(k) == K
        r0_bound = exp_bound / (K * delta_t)

        def f(r0: float) -> float:
            return 1.0 / R0 - np.dot(np.exp(-r0 * k * delta_t), w)

        sol = scipy.optimize.root_scalar(f=f, bracket=(-r0_bound, r0_bound))
        if sol.converged:
            return sol.root
        else:
            raise RuntimeError(sol.flag)

    @staticmethod
    def _integrate(
        Ii: npt.NDArray[np.float64],
        w: npt.NDArray[np.float64],
        Ri: npt.NDArray[np.float64],
    ) -> None:
        """
        In-place, discrete solution of the renewal equation

        The input incidence, which must have the first `len(w)` items initialized,
        is convolved with `w` in-place.

        Args:
            Ii: incidence (infections per time slice)
            w: gi pmf
            Ri: reproduction number for each time slice
        """
        K = len(w)
        if not w[0] == 0.0:
            raise ValueError("First entry in gi pmf must be zero")

        # check that the first K elements Ii[0], ..., Ii[K-1] are nonnegative
        # this is K-1 elements for the initialization, and the Kth element, the
        # time=zero incidence
        if not (Ii[:K] >= 0.0).all():
            raise ValueError("Negative values in initial incidence")

        # check that the seeding worked so that we get the time=zero incidence correct
        # Ii[K-1] = Ri[K-1] * (Ii[0] * w[last] + ... + Ii[K-1] * w[0])
        # note that w[0]=0 so that last term drops out
        assert np.isclose(Ii[K - 1], Ri[K - 1] * np.dot(Ii[:K], w[::-1]))

        # start with i=K
        # set Ii[K], with is the (K+1)-th element, the first after the time=zero
        # Ii[1] * w[last] + ... + Ii[K-1] * w[1] * Ii[K] * w[0]
        for i in range(K, len(Ii)):
            # note that the np.dot is equivalent to, but more performant than,
            # arbtools.numpy.convolve(Ii[: i + 1], w)[i]
            Ii[i] = Ri[i] * np.dot(Ii[(i - K + 1) : (i + 1)], w[::-1])
