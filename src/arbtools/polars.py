"""
Polars convenience functions
"""

try:
    import polars as pl

    HAS_POLARS = True
except Exception:
    HAS_POLARS = False


def diff_no_null(x: pl.Expr, start=0) -> pl.Expr:
    """
    The standard polars diff returns a null in the first slot:
    (x1, x2, ..., xn) -> (null, x2-x1, ..., xn-x[n-1])

    This function puts a value in the first slot:
    (x1, x2, ..., xn) -> (x1-start, x2-x1, ..., xn-x[n-1])

    For `start=0`, the first value of the input and output are the same.
    """
    return pl.when(pl.int_range(0, pl.len()) == 0).then(x - start).otherwise(x.diff())
