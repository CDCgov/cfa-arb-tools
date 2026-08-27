import polars as pl


def diff_no_null(x: pl.Expr) -> pl.Expr:
    """
    The standard polars diff returns a null in the first slot:
    (x1, x2, ..., xn) -> (null, x2-x1, ..., xn-x[n-1])

    This function maintains the first value in the first slot:
    (x1, x2, ..., xn) -> (x1, x2-x1, ..., xn-x[n-1])
    """
    return pl.when(pl.int_range(0, pl.len()) == 0).then(x).otherwise(x.diff())
