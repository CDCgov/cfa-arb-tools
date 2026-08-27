import polars as pl

import arb_polars as apl


def test_diff():
    df = pl.DataFrame({"x": [1, 1, 3, 7]})
    out = df.select(pl.col("x").pipe(apl.diff_no_null)).to_series().to_list()
    assert out == [1, 0, 2, 4]
