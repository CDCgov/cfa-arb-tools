import numpy as np
import numpy.typing as npt
import pytest
import scipy.signal

import arbtools.numpy


def test_simple():
    """Simple, hand-solved case"""
    a = np.array([1.0, 2.0, 3.0, 4.0])
    v = np.array([0.0, 1.0, 0.5])
    expected = np.array([0.0, 1.0, 2.5, 4.0])
    assert np.allclose(arbtools.numpy.convolve(a, v), expected)


# Vectors (including random ones) for test cases
rng = np.random.default_rng(42)
parameters = (
    ["a", "v"],
    [
        (np.array([1.0, 2.0, 3.0, 4.0]), np.array([0.0, 1.0, 0.5])),
        (rng.random(10), rng.random(10)),
        (rng.random(10), rng.random(6)),
        (rng.random(10), rng.random(4)),
        (rng.random(4), rng.random(3)),
        (rng.random(6), rng.random(2)),
        (rng.random(3), rng.random(1)),
    ],
)


def manual_convolve(
    a: npt.NDArray[np.float64], v: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Hand-rolled convolution"""
    assert len(a) > 0
    assert len(v) > 0
    if len(a) < len(v):
        a, v = v, a

    out = np.empty_like(a)
    for i in range(len(a)):
        a_start = max(0, i - len(v) + 1)
        v_end = min(len(v), i + 1)
        out[i] = np.dot(a[a_start : i + 1][::-1], v[:v_end])

    return out


@pytest.mark.parametrize(*parameters)
def test_manual(a, v):
    """Compare arbtools against the manual implementation"""
    current = arbtools.numpy.convolve(a, v)
    expected = manual_convolve(a, v)
    assert np.allclose(current, expected)


@pytest.mark.parametrize(*parameters)
def test_numpy_comparison_full(a, v):
    """Compare numpy's "full" mode, with truncation, which is correct"""
    current = arbtools.numpy.convolve(a, v)
    expected = np.convolve(a, v, mode="full")[: len(a)]
    assert np.allclose(current, expected)


@pytest.mark.parametrize(*parameters)
def test_scipy_comparison_full(a, v):
    """Compare scipy's "full" mode, with truncation, which is correct"""
    current = arbtools.numpy.convolve(a, v)
    expected = scipy.signal.convolve(a, v, mode="full", method="direct")[: len(a)]
    assert np.allclose(current, expected)


@pytest.mark.parametrize(*parameters)
def test_scipy_comparison_same(a, v):
    """Compare scipy's "same" mode, which is correct only sometimes"""
    current = arbtools.numpy.convolve(a, v)
    expected = scipy.signal.convolve(a, v, mode="same", method="direct")
    assert len(current) == len(expected)

    all_close = np.allclose(current, expected)
    if len(v) < 3:
        assert all_close
    else:
        assert not all_close


@pytest.mark.parametrize(*parameters)
def test_numpy_comparison_same(a, v):
    """Dito numpy "same" mode"""
    current = arbtools.numpy.convolve(a, v)
    expected = np.convolve(a, v, mode="same")
    assert len(current) == len(expected)

    all_close = np.allclose(current, expected)
    if len(v) < 3:
        assert all_close
    else:
        assert not all_close


@pytest.mark.parametrize(*parameters)
def test_scipy_comparison_valid(a, v):
    """Scipy's "valid" mode is never right"""
    current = scipy.signal.convolve(a, v, mode="valid")
    assert len(current) == len(a) - len(v) + 1


@pytest.mark.parametrize(*parameters)
def test_numpy_comparison_valid(a, v):
    """Ditto numpy"""
    current = np.convolve(a, v, mode="valid")
    assert len(current) == len(a) - len(v) + 1
