"""The names in adbasfor.schema against the files of the original BASFOR."""

import re

import polars as pl
from conftest import BASFOR

from adbasfor.schema import Output, Param, Weather

BASFOR_F90 = (BASFOR / "model/BASFOR.f90").read_text()


def test_params_follow_the_parameter_file():
    table = pl.read_csv(BASFOR / "parameters/parameters.txt", separator="\t")
    assert table.to_series(0).to_list() == [param.name for param in Param]


def test_params_follow_set_params():
    source = (BASFOR / "model/set_params.f90").read_text()
    read = [(name, int(slot)) for name, slot in re.findall(r"^\s*(\w+)\s*=\s*pa\((\d+)\)", source, re.M)]
    assert read == [(param.name, param + 1) for param in Param]


def test_outputs_follow_the_r_names():
    source = (BASFOR / "initialisation/initialise_BASFOR_general.R").read_text()
    names = re.search(r"outputNames\s*<-\s*c\((.*?)\)", source, re.S).group(1)
    assert re.findall(r'"(\w+)"', names) == [output.name for output in Output]


def test_outputs_follow_the_fortran_output_order():
    """Each output BASFOR writes as one variable, or names in a comment, has that name and column."""
    lines = re.findall(r"^\s*y\(day,\s*(\d+)\)\s*=\s*([^!\n]*?)\s*(?:!(.*))?$", BASFOR_F90, re.M)
    assert [int(column) for column, _, _ in lines] == [output + 1 for output in Output]
    named = 0
    for column, value, comment in lines:
        quoted = re.search(r'"(\w+)"', comment)
        name = value if re.fullmatch(r"\w+", value) else quoted.group(1) if quoted else None
        if name is not None:
            assert Output(int(column) - 1).name == name
            named += 1
    assert named == 32  # the other four (Cwood, WC, Csoil, Nsoil) are sums, named only in R


def test_weather_follows_the_fortran_columns():
    columns = re.findall(r"^\s*(\w+)I\s*=\s*MATRIX_WEATHER\(:,(\d)\)", BASFOR_F90, re.M)
    assert [(name, int(column)) for name, column in columns] == [(w.name.upper(), w + 1) for w in Weather]
