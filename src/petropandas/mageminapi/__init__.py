"""Equilibria and pseudosections with MAGEMin, as DataFrames.

Optional: needs ``pip install petropandas[magemin]`` and the MAGEMin library
(``magemin-install``). Suggested import::

    from petropandas import mageminapi as mm

    s = mm.System("mp", rock)
    s.assemblage(mm.Point(P=8, T=650))
    s.mode(mm.Path.linear((4, 500), (8, 650)))
    s.pt(P=(2, 12), T=(450, 750)).show(isopleths=mm.Isopleth("g", "mode_vol"))

``mm.Isopleth``, ``mm.Quality`` and ``mm.Style`` are those of magemin.
"""

from petropandas.mageminapi._section import Pseudosection
from petropandas.mageminapi._system import System, require_magemin
from petropandas.mageminapi._where import Path, Point

__all__ = ["Path", "Point", "Pseudosection", "System"]

_FROM_MAGEMIN = ("Isopleth", "Quality", "Style")


def __getattr__(name: str) -> object:
    if name in _FROM_MAGEMIN:
        return getattr(require_magemin(), name)
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)
