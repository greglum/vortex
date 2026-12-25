# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

"""Test for timestamp filtering with DuckDB via vortex extension and PyArrow dataset interface."""

from datetime import datetime
from pathlib import Path

import duckdb
import pyarrow as pa
import pyarrow.compute as pc
import pytest

import vortex as vx


def test_duckdb_via_substrait(tmp_path: Path) -> None:
    con = duckdb.connect()

    arr = pa.array([datetime(2024, 1, 1), datetime(2024, 6, 15), datetime(2024, 12, 31)])
    table = pa.table({"ts": arr})
    path = str(tmp_path / "test_timestamp.vortex")
    vx.io.write(table, path)

    ds = vx.open(path).to_dataset()  # noqa: F841 - used by duckdb via SQL
    result = con.execute("SELECT * FROM ds WHERE ts > '2024-06-01'").fetchall()
    assert result == [(datetime(2024, 6, 15),), (datetime(2024, 12, 31),)]


@pytest.mark.parametrize("condition", ["i IN (1, 3)", "i NOT IN (1, 3)", "i IN (1, 3) OR i IS NULL"])
def test_duckdb_in_list(tmp_path: Path, condition: str) -> None:
    arrow_table = pa.table({"i": pa.array([1, 2, None, 3], pa.int64())})
    path = str(tmp_path / "in_list.vortex")
    vx.io.write(arrow_table, path)

    ds = vx.open(path).to_dataset()  # noqa: F841 - used by duckdb via SQL
    con = duckdb.connect()
    actual = con.execute(f"SELECT i FROM ds WHERE {condition}").fetchall()
    assert actual == con.execute(f"SELECT i FROM arrow_table WHERE {condition}").fetchall()


def test_filter_case_when_on_null_checks(tmp_path: Path) -> None:
    table = pa.table({"x": pa.array([1, None, 3], pa.int32())})
    path = tmp_path / "case_when.vortex"
    vx.io.write(table, str(path))
    ds = vx.open(str(path)).to_dataset()
    x = pc.field("x")

    # Without a default, a row that matches no condition is null.
    assert ds.to_table(filter=pc.case_when(pc.make_struct(pc.is_valid(x)), x > 1))["x"].to_pylist() == [3]
    # PyArrow writes if_else and case_when alike, but they differ on a null condition.
    with pytest.raises(NotImplementedError, match="null checks"):
        ds.to_table(filter=pc.if_else(x > 1, pc.scalar(False), pc.scalar(True)))
