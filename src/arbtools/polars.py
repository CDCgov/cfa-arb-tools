"""
# Polars convenience functions
"""

try:
    import polars as pl

    HAS_POLARS = True
except Exception:
    HAS_POLARS = False


def diff_no_null(x: pl.Expr, start: float | int = 0) -> pl.Expr:
    """
    The standard polars diff returns a null in the first slot. This function puts
    inserts an implicit starting value before taking the diff, putting a finite value
    in the first slot.

    For `start`=0, the first value of the input and output are the same.

    Args:
        x: expression to be diff'ed, $(x_1, x_2, ..., x_n)$
        start: Implicit starting value $x_0$

    Returns:
        $(x_1-x_0, x_2-x_1, ..., x_n-x_{n-1})$
    """
    return pl.when(pl.int_range(0, pl.len()) == 0).then(x - start).otherwise(x.diff())
