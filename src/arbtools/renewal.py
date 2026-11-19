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
        n_prezero_slices: int | None = None,
    ):
        """
        A discrete-time renewal equation solver. Given a generation interval distribution,
        initial incidence rate, and time-varying reproduction number, solve for future
        incidence counts.

        The length of `reproduction_number` determines the number of simulation slices.
        The simulation runs from t=0 through that number of slices times Δt.

        Args:
            gi_dist: Generation interval distribution, discretized to the mass per time slice.
                Note that these are masses, *not* densities!
            initial_incidence_rate: Note this is the incidence *rate* per unit time, which is
                equivalent to the incident number of infections in the first slice only if Δt = 1.
            reproduction_number: R_t ~= R(t * Δt)
            delta_t: Duration of time slices, measured in time units. Write as Δt.
            n_prezero_slices: Number of initialization slices with negative time indices.
                Defaults to one fewer than the number of generation interval slices.
        """
        self.gi_dist: npt.NDArray[np.float64] = np.array(gi_dist, dtype=float)
        if self.gi_dist[0] != 0.0:
            raise ValueError("gi_dist[0] must be zero")

        self.n_gi_slices = len(self.gi_dist)
        if not self.n_gi_slices > 0:
            raise ValueError("gi_dist must have at least one slice")

        self.reproduction_number: npt.NDArray[np.float64] = np.array(
            reproduction_number, dtype=float
        )
        self.n_simulation_slices = len(self.reproduction_number)

        self.delta_t = delta_t
        if not self.delta_t > 0.0:
            raise ValueError("delta_t must be positive")

        if n_prezero_slices is None:
            # The prezero period defaults to one slice shorter than the gi pmf, so that
            # gi_dist[maximum index] contributes to incidence at t=0 and gi_dist[0] just
            # would, if we did not require gi_dist[0]==0
            self.n_prezero_slices = self.n_gi_slices - 1
        else:
            if n_prezero_slices != int(n_prezero_slices):
                raise TypeError("n_prezero_slices must be an integer (or None)")
            if n_prezero_slices < self.n_gi_slices - 1:
                raise ValueError("n_prezero_slices must be at least n_gi_slices - 1")

            self.n_prezero_slices = int(n_prezero_slices)

        self.initial_growth_rate = self.solve_initial_growth_rate(
            w=self.gi_dist, R0=self.reproduction_number[0], delta_t=self.delta_t
        )
        self.initial_growth_increment = self.initial_growth_rate * self.delta_t

        self.initial_incidence_rate = initial_incidence_rate
        assert self.initial_incidence_rate >= 0.0

    def run(self) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """
        Infer the incidence for the simulation period given the reproduction numbers and
        generation interval distribution. First, infer an initial growth rate, and use this
        to initialize a pre-zero incidence period.

        Returns:
            Array of the times at the start of each time slice, and array of the number of
            incident infections in each time slice
        """
        # Mathematical time indices are -n_prezero_slices, ..., -1, 0, ..., n_simulation_slices-1.
        self._time_indices = np.arange(
            -self.n_prezero_slices,
            self.n_simulation_slices,
            step=1,
        )
        # Array indices start at zero and differ from time indices.
        self.zero_time_array_index = self.n_prezero_slices
        assert self._time_indices[self.zero_time_array_index] == 0

        # incidence vector, including the pre-zero period
        self._incidence = np.empty_like(self._time_indices, dtype=float)
        # Set the pre-zero incidence and the incidence at time zero by sending the
        # initial growth increment backwards in time.
        self._incidence[: self.zero_time_array_index + 1] = (
            self.initial_incidence_rate
            * self.delta_t
            * np.exp(
                self.initial_growth_increment * np.arange(-self.n_prezero_slices, 1)
            )
        )
        # The initial incidence at mathematical time index zero is the initial rate times
        # Δt; we assume that rate is constant over the first slice.
        assert (
            self._incidence[self.zero_time_array_index]
            == self.initial_incidence_rate * self.delta_t
        )

        # the zeros for R(t<0) are arbitrary; they should never be accessed
        self._reproduction_number = np.concat(
            (np.zeros(self.n_prezero_slices), self.reproduction_number)
        )
        assert len(self._reproduction_number) == (
            self.n_prezero_slices + self.n_simulation_slices
        )

        self._integrate(
            Ii=self._incidence,
            w=self.gi_dist,
            Ri=self._reproduction_number,
            zero_time_array_index=self.zero_time_array_index,
        )

        # create positive time outputs

        # the time at the *start* of each slice
        self.times = self.delta_t * np.arange(
            self.n_simulation_slices, dtype=np.float64
        )
        self.incidence = self._incidence[self.zero_time_array_index :]
        self.reproduction_number = self._reproduction_number[
            self.zero_time_array_index :
        ]

        assert len(self.times) == self.n_simulation_slices, "Wrong output length"
        assert len(self.times) == len(self.incidence), "Output lengths do not match"
        assert len(self.times) == len(self.reproduction_number), (
            "Output lengths do not match"
        )

        return (self.times, self.incidence)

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

        n_gi_slices = len(w)
        gi_time_indices = np.arange(0, n_gi_slices, step=1)
        assert len(gi_time_indices) == n_gi_slices
        r0_bound = exp_bound / (n_gi_slices * delta_t)

        def f(r0: float) -> float:
            return 1.0 / R0 - np.dot(np.exp(-r0 * gi_time_indices * delta_t), w)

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
        zero_time_array_index: int,
    ) -> None:
        """
        In-place, discrete solution of the renewal equation

        The input incidence, initialized through the zero-time array index, is convolved
        with `w` in-place.

        Args:
            Ii: incidence (infections per time slice)
            w: gi pmf
            Ri: reproduction number for each time slice
            zero_time_array_index: Array index corresponding to mathematical time index 0.
        """
        n_gi_slices = len(w)
        if not w[0] == 0.0:
            raise ValueError("First entry in gi pmf must be zero")

        if zero_time_array_index < n_gi_slices - 1:
            raise ValueError("Insufficient pre-zero incidence slices")

        if not (Ii[: zero_time_array_index + 1] >= 0.0).all():
            raise ValueError("Negative values in initial incidence")

        def _step(i: int) -> float:
            # This dot product is equivalent to, but more performant than, convolution.
            return Ri[i] * np.dot(
                Ii[i - n_gi_slices + 1 : i + 1],
                w[::-1],
            )

        # Check that the seeded incidence at time zero satisfies the renewal equation.
        assert np.isclose(
            Ii[zero_time_array_index],
            _step(zero_time_array_index),
        )

        for i in range(zero_time_array_index + 1, len(Ii)):
            Ii[i] = _step(i)
