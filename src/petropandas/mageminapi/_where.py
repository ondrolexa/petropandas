"""Where to compute: a `Point` or a `Path` in pressure, temperature and composition."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Point:
    """One point in pressure, temperature and composition.

    Args:
        P: Pressure in kbar.
        T: Temperature in °C.
        X: Position between ``bulk`` (0) and ``bulk_b`` (1) of the `System`.

    ``P`` or ``T`` may be left out only for a section that holds it fixed.

    Examples:
        >>> Point(P=8, T=650)
        Point(P=8, T=650, X=0.0)
    """

    P: float | None = None
    T: float | None = None
    X: float = 0.0

    @property
    def points(self) -> tuple[Point, ...]:
        """The point itself, so that a `Point` and a `Path` can be used alike."""
        return (self,)


def _values(values: object) -> tuple[float, ...] | float | None:
    if values is None:
        return None
    if np.ndim(values) == 0:
        return float(values)  # type: ignore[arg-type]
    return tuple(float(v) for v in values)  # type: ignore[union-attr]


@dataclass(frozen=True)
class Path:
    """A sequence of points, such as a metamorphic P-T path.

    Scalars are repeated to the length of the sequences.

    Args:
        P: Pressures in kbar.
        T: Temperatures in °C.
        X: Positions between ``bulk`` (0) and ``bulk_b`` (1); needed on PX and TX sections.
        label: Name in the legend of a section.
        color: Line colour on a section.
        marker: Marker of the points on a section.

    Raises:
        ValueError: If the sequences differ in length or nothing is a sequence.

    Examples:
        >>> Path(P=[4, 6, 8], T=[500, 550, 600]).to_frame()
             P      T
        0  4.0  500.0
        1  6.0  550.0
        2  8.0  600.0
    """

    P: Sequence[float] | float | None = None
    T: Sequence[float] | float | None = None
    X: Sequence[float] | float | None = None
    label: str | None = None
    color: str | None = None
    marker: str | None = None

    def __post_init__(self) -> None:
        coords = {name: _values(getattr(self, name)) for name in ("P", "T", "X")}
        lengths = {len(v) for v in coords.values() if isinstance(v, tuple)}
        if len(lengths) != 1:
            msg = "a Path needs at least one sequence, and all of equal length"
            raise ValueError(msg)
        n = lengths.pop()
        for name, value in coords.items():
            if isinstance(value, float):
                value = (value,) * n
            object.__setattr__(self, name, value)

    @classmethod
    def linear(
        cls,
        start: Sequence[float | None],
        end: Sequence[float | None],
        n: int = 20,
        **kwargs: object,
    ) -> Path:
        """A straight path of *n* points.

        Args:
            start: ``(P, T)`` or ``(P, T, X)`` of the first point.
            end: The same of the last point.
            n: Number of points.
            **kwargs: ``label``, ``color`` and ``marker`` of the path.

        Returns:
            The path.

        Raises:
            ValueError: If *start* and *end* do not give the same coordinates.
        """
        if len(start) != len(end):
            msg = "start and end must give the same coordinates"
            raise ValueError(msg)
        coords: dict[str, object] = {}
        for name, a, b in zip(("P", "T", "X"), start, end, strict=False):
            if (a is None) != (b is None):
                msg = f"{name} is given for only one end of the path"
                raise ValueError(msg)
            coords[name] = None if a is None else np.linspace(a, b, n)
        return cls(**coords, **kwargs)  # type: ignore[arg-type]

    @classmethod
    def from_frame(
        cls,
        df: pd.DataFrame,
        P: str = "P",
        T: str = "T",
        X: str | None = None,
        **kwargs: object,
    ) -> Path:
        """A path from the columns of a DataFrame.

        Args:
            df: Table with a row per point.
            P: Name of the pressure column (kbar).
            T: Name of the temperature column (°C).
            X: Name of the composition column, if any.
            **kwargs: ``label``, ``color`` and ``marker`` of the path.

        Returns:
            The path.
        """
        return cls(
            df[P].to_numpy(),
            df[T].to_numpy(),
            None if X is None else df[X].to_numpy(),
            **kwargs,  # type: ignore[arg-type]
        )

    def __len__(self) -> int:
        return len(next(v for v in (self.P, self.T, self.X) if v is not None))  # type: ignore[arg-type]

    @property
    def points(self) -> tuple[Point, ...]:
        """The path as `Point` objects."""
        n = len(self)
        P = self.P if self.P is not None else (None,) * n
        T = self.T if self.T is not None else (None,) * n
        X = self.X if self.X is not None else (0.0,) * n
        return tuple(Point(p, t, x) for p, t, x in zip(P, T, X, strict=True))  # type: ignore[arg-type]

    def to_frame(self) -> pd.DataFrame:
        """The coordinates of the path as a DataFrame."""
        data = {
            n: getattr(self, n) for n in ("P", "T", "X") if getattr(self, n) is not None
        }
        return pd.DataFrame(data)
