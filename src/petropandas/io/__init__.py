"""Readers for analytical data files.

`read_epma` reads microprobe analyses exported to Excel (e.g. JEOL summary
sheets): the header row is found by its oxide names, so preambles and
statistics footers of any length are skipped, and names and text are
stripped of padding. See its docstring.

The other readers take geochemical reports of commercial laboratories.

Each reader returns the client samples of one report as a DataFrame indexed
by ``"Sample"``, with one column per analyte, ready for ``df.bulk`` and
``df.oxides``. Quality-control rows (standards, duplicates, blanks) are
skipped.

Column names follow petropandas conventions: total iron as ``Fe2O3``
(Actlabs ``Fe2O3(T)``), ``Total`` for the analytical sum, ``C`` and ``S``
for Bureau Veritas ``TOT/C`` and ``TOT/S``. A method that re-reports an
analyte already given by an earlier method is a secondary package (Bureau
Veritas aqua-regia AQ200/1DX next to the LF200/4A-4B fusion, Actlabs TD-MS
next to the lithogeochemistry fusion): every column of it gets the method as
a suffix (``Ni_AQ200``, ``Au_AQ200``, ``Al_TD-MS``). Suffixed columns are not
formula columns, so ``df.bulk`` leaves them out of the composition and
nothing is counted twice. Use ``methods=`` to read only some methods; a
secondary method read on its own keeps plain names, and
``df.bulk.use_method("AQ200", analytes=["Ni"])`` swaps a method's columns
in (and the displaced ones out, ``Ni`` -> ``Ni_LF200``) after reading.

Values below the detection limit are kept as ``"<dl"`` strings (``"<0.01"``),
so nothing reported is lost: the accessors read them as 0 for oxide
calculations, and as censored values with their limit in
``df.bulk.censored()`` / ``replace_zeros()``. Columns without such cells are
float.

The report metadata travels in ``df.attrs``:

- ``petro_part_units``: unit of each column (``"wt%"``, ``"ppm"``,
  ``"ppb"``), used by ``df.bulk`` instead of guessing from the name;
- ``petro_dl``: detection limit of each column in its own unit, used by
  ``df.bulk.censored()`` / ``replace_zeros()`` when no ``dl=`` is given;
- ``petro_methods``: analytical method of each column;
- ``petro_source``: lab, file name, job/report number, dates, client, ...

``LOI`` is not a formula column; pass ``columns=["LOI"]`` to the ``df.bulk``
methods to include it in a composition.
"""

from petropandas.io._actlabs import parse_actlabs, read_actlabs
from petropandas.io._bureau_veritas import (
    parse_bureau_veritas,
    read_acme,
    read_bureau_veritas,
)
from petropandas.io._epma import parse_epma, read_epma

__all__ = [
    "parse_actlabs",
    "parse_bureau_veritas",
    "parse_epma",
    "read_acme",
    "read_actlabs",
    "read_bureau_veritas",
    "read_epma",
]
