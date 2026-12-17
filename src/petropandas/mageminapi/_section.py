"""Pseudosections of a `System`, with points and paths drawn on them."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path as FilePath
from typing import TYPE_CHECKING

import pandas as pd

from petropandas.mageminapi._where import Path, Point

if TYPE_CHECKING:
    from magemin import Isopleth

    from petropandas.mageminapi._system import System, Unit, Where

Paths = Point | Path | Sequence[Point | Path]


def _path_list(paths: Paths) -> list[Point | Path]:
    if isinstance(paths, Point | Path):
        return [paths]
    return list(paths)


class Pseudosection:
    """A pseudosection of a `System`; made by `System.pt`, `px` or `tx`.

    Attributes:
        section: The ``magemin.Pseudosection`` itself.
        system: The `System` it was built from.
    """

    def __init__(self, section: object, system: System) -> None:
        self.section = section
        self.system = system

    def __repr__(self) -> str:
        return f"<Pseudosection {self.kind} of {self.system.db!r}, {len(self.section.fields)} fields>"  # type: ignore[attr-defined]

    @property
    def kind(self) -> str:
        """``"PT"``, ``"PX"`` or ``"TX"``."""
        return self.section.kind  # type: ignore[attr-defined]

    @property
    def report(self) -> dict:
        """Quality report of the build."""
        return self.section.report  # type: ignore[attr-defined]

    @property
    def fields(self) -> pd.DataFrame:
        """A row per field: its assemblage and label point."""
        x, y = self.section.axis_names  # type: ignore[attr-defined]
        rows = {
            f.number: {
                "assemblage": " ".join(f.assemblage),
                "phases": f.assemblage,
                "n_phases": len(f.assemblage),
                x: f.label_point[0],
                y: f.label_point[1],
            }
            for f in self.section.fields  # type: ignore[attr-defined]
        }
        df = pd.DataFrame.from_dict(rows, orient="index").sort_index()
        df.index.name = "field"
        return df

    # -- computing -----------------------------------------------------------

    def _fill(self, where: Where, need_x: bool = False) -> Where:
        """*where* with the coordinate the section holds fixed filled in."""
        kind = self.kind
        if isinstance(where, Path) and "X" in kind and where.X is None:
            msg = f"a path on a {kind} section needs X"
            raise ValueError(msg)
        if kind == "PT":
            return where
        name = "T" if kind == "PX" else "P"
        fixed = self.section.fixed_value  # type: ignore[attr-defined]
        given = getattr(where, name)
        if given is None:
            n = len(where.points)
            return replace(
                where, **{name: fixed if isinstance(where, Point) else (fixed,) * n}
            )
        if any(getattr(p, name) != fixed for p in where.points):
            msg = f"this section has {name} = {fixed:g}"
            raise ValueError(msg)
        return where

    def calculate(self, where: Where, *args: object, **kwargs: object) -> pd.DataFrame:
        """`System.calculate` at a point or path of the section.

        The coordinate the section holds fixed may be left out.
        """
        return self.system.calculate(self._fill(where), *args, **kwargs)  # type: ignore[arg-type]

    def assemblage(
        self, where: Where, details: Sequence[str] | str = ()
    ) -> pd.DataFrame:
        """`System.assemblage` at a point or path of the section."""
        return self.system.assemblage(self._fill(where), details)

    def mode(self, where: Where, unit: Unit = "vol") -> pd.DataFrame:
        """`System.mode` at a point or path of the section."""
        return self.system.mode(self._fill(where), unit)

    def field_at(self, **coords: float) -> object:
        """The field at a point, e.g. ``field_at(T=600, P=6)`` of a P-T section."""
        return self.section.field_at(**coords)  # type: ignore[attr-defined]

    # -- drawing --------------------------------------------------------------

    def _coords(self, where: Point | Path) -> tuple[list[float], list[float]]:
        """Horizontal and vertical coordinates of *where* on this section."""
        filled = self._fill(where)
        xname, yname = self.section.axis_names  # type: ignore[attr-defined]
        points = filled.points
        x = [getattr(p, xname) for p in points]
        y = [getattr(p, yname) for p in points]
        if None in x or None in y:
            msg = f"{where} does not give both {xname} and {yname}"
            raise ValueError(msg)
        return x, y

    def plot(
        self,
        paths: Paths = (),
        isopleths: Isopleth | Sequence[Isopleth] = (),
        **kwargs: object,
    ) -> object:
        """Draw the section with matplotlib.

        Args:
            paths: Points and paths drawn over the section.
            isopleths: magemin ``Isopleth`` (one or a list) drawn under them, e.g.
                ``mm.Isopleth("g", "mode_vol")``.
            **kwargs: As for ``magemin.Pseudosection.plot`` (``width``, ``height``,
                ``legend``, ``title``, ``style``).

        Returns:
            The figure; its first axes are in physical units.

        Raises:
            ValueError: If a point or path does not fit the section.

        Examples:
            >>> section.plot(path, isopleths=mm.Isopleth("g", "mode_vol"))  # doctest: +SKIP
        """
        drawn = [(o, self._coords(o)) for o in _path_list(paths)]
        figure = self.section.plot(isopleths=isopleths, **kwargs)  # type: ignore[attr-defined]
        axes = figure.axes[0]
        labelled = False
        for item, (x, y) in drawn:
            if isinstance(item, Point):
                axes.plot(x, y, "o", color="black", zorder=5)
                continue
            axes.plot(
                x,
                y,
                color=item.color or "black",
                marker=item.marker,
                label=item.label,
                linewidth=1.5,
                zorder=5,
            )
            labelled |= item.label is not None
        if labelled:
            axes.legend()
        return figure

    def to_plotly(
        self,
        paths: Paths = (),
        isopleths: Isopleth | Sequence[Isopleth] = (),
        **kwargs: object,
    ) -> object:
        """The section as a plotly figure.

        Args:
            paths: Points and paths drawn over the section.
            isopleths: magemin ``Isopleth`` (one or a list).
            **kwargs: ``style``.

        Returns:
            The figure.
        """
        drawn = [(o, self._coords(o)) for o in _path_list(paths)]
        figure = self.section.to_plotly(isopleths=isopleths, **kwargs)  # type: ignore[attr-defined]
        for item, (x, y) in drawn:
            import plotly.graph_objects as go

            if isinstance(item, Point):
                trace = go.Scatter(x=x, y=y, mode="markers", marker={"color": "black"})
            else:
                trace = go.Scatter(
                    x=x,
                    y=y,
                    mode="lines+markers",
                    name=item.label or "path",
                    line={"color": item.color or "black"},
                )
            figure.add_trace(trace)
        return figure

    def save(
        self,
        path: str | FilePath,
        paths: Paths = (),
        isopleths: Isopleth | Sequence[Isopleth] = (),
        **kwargs: object,
    ) -> None:
        """Write the section to ``.pdf``, ``.svg``, ``.png`` or ``.html``.

        The interactive ``.html`` page holds isopleths but not points and paths; use
        ``to_plotly(paths).write_html(path)`` for those.

        Args:
            path: File to write.
            paths: Points and paths drawn over the section.
            isopleths: magemin ``Isopleth`` (one or a list).
            **kwargs: As for `plot`.

        Raises:
            ValueError: For an unknown suffix, or points and paths on ``.html``.
        """
        paths = _path_list(paths)
        if not paths:
            self.section.save(path, isopleths=isopleths, **kwargs)  # type: ignore[attr-defined]
            return
        suffix = FilePath(path).suffix.lower()
        if suffix not in (".pdf", ".svg", ".png"):
            msg = (
                f"cannot save points and paths as {suffix!r}, use .pdf, .svg or .png "
                "(or to_plotly(paths).write_html(path)); isopleths alone are fine"
            )
            raise ValueError(msg)
        import matplotlib.pyplot as plt

        figure = self.plot(paths, isopleths, **kwargs)
        try:
            figure.savefig(path, dpi=300)  # type: ignore[attr-defined]
        finally:
            plt.close(figure)  # type: ignore[arg-type]

    def show(
        self,
        paths: Paths = (),
        isopleths: Isopleth | Sequence[Isopleth] = (),
        interactive: bool = False,
        **kwargs: object,
    ) -> None:
        """Display the section.

        Args:
            paths: Points and paths drawn over the section.
            isopleths: magemin ``Isopleth`` (one or a list).
            interactive: Show the plotly figure instead of the matplotlib one.
            **kwargs: As for `plot` or `to_plotly`.
        """
        paths = _path_list(paths)
        if interactive:
            if paths:
                self.to_plotly(paths, isopleths, **kwargs).show()  # type: ignore[attr-defined]
            else:
                self.section.show(interactive=True, isopleths=isopleths, **kwargs)  # type: ignore[attr-defined]
            return
        import matplotlib.pyplot as plt

        self.plot(paths, isopleths, **kwargs)
        plt.show()
