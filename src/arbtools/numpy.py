import numpy as np
import numpy.typing as npt


def convolve(
    a: npt.NDArray[np.float64], v: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """
    Convolve two 1D arrays $a$ and $v$ to produce $(a*v)_i = \\sum_{j=0}^{\\min(i, V-1)} a_{i-j} v_j$,
    where $V$ is the length of $v$

    Implemented as `np.convolve(a, v, mode="full")[:len(a)]`.
    Note that this is:

    - equivalent to `scipy.signal.convolve(a, v, mode="full", method="direct")[: len(a)]`
    - sometimes equivalent to `expected = scipy.signal.convolve(a, v, mode="same", method="direct")`
      (when the length of `v` is less than 3)
    - never equivalent to `expected = scipy.signal.convolve(a, v, mode="valid", method="direct")`
      (which returns an array of length `len(a) - len(v) + 1`)

    Args:
        a: First array, must be non-empty
        v: Second array, must be non-empty and no longer than `a`

    Returns: array of length `len(a)`
    """
    if len(a) == 0:
        raise ValueError("a cannot be empty")

    if len(v) == 0:
        raise ValueError("v cannot be empty")

    if len(a) < len(v):
        raise ValueError("a must be at least as long as v")

    return np.convolve(a, v, mode="full")[: len(a)]
