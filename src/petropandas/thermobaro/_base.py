"""Common machinery for thermometer and barometer calibrations."""

from __future__ import annotations

import functools
import warnings
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, ClassVar, Literal

import numpy as np
import pandas as pd

from petropandas.thermobaro._pairing import align_phases

R_J = 8.3145  # J mol-1 K-1

# Argument types accepted for every numeric input: scalar, array-like, Series
# or the name of a column of ``data``.
Values = Any


def index_of(value: Values, data: pd.DataFrame | None) -> pd.Index:
    """Row index of the result: from ``data``, else from a Series, else a RangeIndex."""
    if isinstance(data, pd.DataFrame):
        return data.index
    if isinstance(value, pd.Series):
        return value.index
    return pd.RangeIndex(1 if np.isscalar(value) else len(value))


def deprecated(old: str, new: str) -> None:
    """Warn that ``old`` is deprecated (removed in 0.4.0) in favour of ``new``."""
    import warnings

    warnings.warn(
        f"{old} is deprecated and will be removed in 0.4.0; use {new}",
        DeprecationWarning,
        stacklevel=3,
    )


def deprecated_builder(
    new: str,
) -> Callable[[Callable[..., pd.DataFrame]], Callable[..., pd.DataFrame]]:
    """Mark a public ``compositions()`` as deprecated; the package calls its ``__wrapped__``."""

    def decorate(fn: Callable[..., pd.DataFrame]) -> Callable[..., pd.DataFrame]:
        old = f"{fn.__module__.rsplit('.', 1)[-1]}.compositions()"

        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> pd.DataFrame:
            deprecated(old, new)
            return fn(*args, **kwargs)

        return wrapper

    return decorate


def resolve(value: Values, data: pd.DataFrame | None, index: pd.Index) -> np.ndarray:
    """Scalar, array-like, Series or column name -> float array of ``len(index)``."""
    if isinstance(value, str):
        if data is None or value not in data.columns:
            msg = f"column {value!r} not found in data"
            raise KeyError(msg)
        return data[value].to_numpy(dtype=float)
    if isinstance(value, pd.Series):
        if value.index.equals(index):
            return value.to_numpy(dtype=float)
        if len(value) == len(index) and not value.index.isin(index).any():
            # a Series with its own, unrelated index (e.g. a default RangeIndex): by position
            return value.to_numpy(dtype=float)
        return value.reindex(index).to_numpy(dtype=float)
    return np.broadcast_to(np.asarray(value, dtype=float), len(index)).copy()


@dataclass(frozen=True)
class Role:
    """One phase (or melt) a calibration takes as input.

    Args:
        name: Keyword of the front door, e.g. ``"grt"`` in ``cal.temperature(grt=..., bt=...)``.
        mineral: Name of the default `Mineral` instance of `petropandas` (``"Grt"``), or ``None`` for
            a melt or a phase without one. ``minerals={"grt": Grt.variant(fe3="droop")}`` overrides it.
        kind: ``"mineral"``, ``"melt"`` or ``"trace"`` (a ppm content read through ``df.elements``).
        optional: Whether the method runs without this phase.
        element: Element of a trace role (``"Ti"`` for zircon).
    """

    name: str
    mineral: str | None = None
    kind: Literal["mineral", "melt", "trace"] = "mineral"
    optional: bool = False
    element: str | None = None


@dataclass(frozen=True)
class MethodSpec:
    """The inputs of one method and how raw analyses become its component table.

    Args:
        roles: The phases the method takes.
        build: ``build(frames, minerals, **options) -> DataFrame`` of the component columns, from
            analyses already paired row by row; ``minerals`` maps every present role to its `Mineral`
            (``None`` for a melt). Not used for trace roles.
        options: Names of the keyword options of ``build`` (e.g. ``"fe"``), accepted by the front door.
        defaults: Returns the `Mineral` variants the method needs instead of the plain instances of its roles
            (e.g. a garnet with a fixed Fe3+ fraction); ``minerals=`` still overrides them.
    """

    roles: tuple[Role, ...]
    build: Callable[..., pd.DataFrame] | None = None
    options: tuple[str, ...] = ()
    defaults: Callable[[], Mapping[str, Any]] | None = field(
        default=None, compare=False, hash=False, repr=False
    )

    @property
    def names(self) -> tuple[str, ...]:
        """Names of the roles, i.e. the phase keywords of the front door."""
        return tuple(r.name for r in self.roles)

    def minerals(self, overrides: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """The `Mineral` of every role: the default instance, or the override.

        Args:
            overrides: ``{role: Mineral}`` replacing the default of a role.

        Returns:
            ``{role: Mineral or None}``; a melt role maps to ``None``.

        Raises:
            TypeError: If ``overrides`` names a role the method does not have.
        """
        import petropandas

        out: dict[str, Any] = {}
        for r in self.roles:
            out[r.name] = (
                getattr(petropandas, r.mineral) if r.mineral is not None else None
            )
        unknown = set(overrides or {}) - set(out)
        if unknown:
            msg = f"minerals names unknown role(s) {sorted(unknown)}; roles are {list(out)}"
            raise TypeError(msg)
        if self.defaults is not None:
            out.update(self.defaults())
        out.update(overrides or {})
        return out


def _front_door(fn: Callable[..., pd.DataFrame]) -> Callable[..., pd.DataFrame]:
    """Let ``temperature``/``pressure`` take raw phase analyses by role as well as a prebuilt table.

    ``cal.temperature(grt=g, bt=b, pressure_kbar=5)`` (or ``phases={"grt": g, "bt": b}``) pairs the
    analyses, builds the component table with the method's `MethodSpec` and passes it on as the table
    (or, for a trace role, the ppm content) that the calibration's own method expects; every
    other call goes through untouched.
    """
    if getattr(fn, "_front_door", False):
        return fn

    @functools.wraps(fn)
    def wrapper(
        self: Calibration,
        *args: Any,
        phases: Mapping[str, pd.DataFrame] | None = None,
        pair_on: str | None = None,
        align: str | None = None,
        minerals: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> pd.DataFrame:
        spec = self.spec
        names = spec.names if spec is not None else ()
        frames = {n: kwargs.pop(n) for n in names if n in kwargs}
        if phases:
            unknown = set(phases) - set(names)
            if unknown:
                msg = f"{self.method} has no phase role(s) {sorted(unknown)}; roles are {list(names)}"
                raise TypeError(msg)
            dup = set(phases) & set(frames)
            if dup:
                msg = f"role(s) {sorted(dup)} given twice"
                raise TypeError(msg)
            frames.update(phases)
        if not frames:
            if pair_on is not None or align is not None or minerals is not None:
                msg = "pair_on, align and minerals apply to phases given by role (grt=..., bt=...)"
                raise TypeError(msg)
            return fn(self, *args, **kwargs)
        if spec is None:
            msg = f"{self.method} takes no phase roles"
            raise TypeError(msg)
        if args or kwargs.get("data") is not None:
            msg = "give the phases by role or a prebuilt table (data=), not both"
            raise TypeError(msg)
        missing = [r for r in self.roles_needed if r not in frames]
        if missing:
            msg = f"{self.name} needs the phase(s) {missing}; pass them as {', '.join(m + '=...' for m in missing)}"
            raise TypeError(msg)
        build_opts = {k: kwargs.pop(k) for k in spec.options if k in kwargs}
        used = {n: frames[n] for n in spec.names if n in frames}
        aligned, info = align_phases(used, pair_on=pair_on, align=align)
        mins = spec.minerals(minerals)
        trace = [r for r in spec.roles if r.kind == "trace" and r.name in aligned]
        if trace:
            role = trace[0]
            table = aligned[role.name]
            first = table.elements("ppm")
            if role.element not in first.columns:
                msg = (
                    f"{role.name!r} analyses give no {role.element} (an oxide or element column "
                    f"such as TiO2 or Ti_ppm is needed); got {list(first.columns)}"
                )
                raise KeyError(msg)
            out = fn(self, first[role.element], **kwargs)
        else:
            assert spec.build is not None
            table = spec.build(aligned, mins, **build_opts)
            out = fn(self, table, **kwargs)
        out.attrs["minerals"] = {
            r: repr(m) for r, m in mins.items() if r in aligned and m is not None
        }
        out.attrs["pairing"] = info
        return out

    wrapper._front_door = True  # type: ignore[attr-defined]
    return wrapper


@dataclass(frozen=True)
class Calibration:
    """One published calibration of a thermometer or barometer.

    Subclasses implement ``_temperature_c`` (and ``_pressure_kbar`` where the
    calibration can be solved for pressure). Temperatures are returned in °C,
    pressures are given in kbar, contents are ppm by weight.

    Args:
        name: Author-year name, unique within a method.
        method: Method name, e.g. ``"Ti-in-zircon"``.
        reference: Citation of the calibration equation.
        t_range_c: Calibrated temperature range in °C.
        p_range_kbar: Calibrated pressure range in kbar, or ``None``.
        kelvin_offset: Constant subtracted by the published equation to give °C.
        uncertainty: Description of the printed uncertainty, if any.
    """

    name: str
    method: str
    reference: str
    t_range_c: tuple[float, float]
    p_range_kbar: tuple[float, float] | None = None
    kelvin_offset: float = 273.15
    uncertainty: str = ""

    accepts_sio2: ClassVar[bool] = False
    accepts_tio2: ClassVar[bool] = False
    options: ClassVar[tuple[str, ...]] = ()
    #: Phase roles and the builder of the component table; ``None`` for calibrations that take only a content.
    spec: ClassVar[MethodSpec | None] = None

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        for meth in ("temperature", "pressure"):
            if meth in cls.__dict__:
                setattr(cls, meth, _front_door(cls.__dict__[meth]))

    @property
    def solves_for(self) -> Literal["T", "P"]:
        """The quantity the calibration returns: ``"T"`` (thermometer) or ``"P"`` (barometer)."""
        return "T"

    @property
    def roles_needed(self) -> tuple[str, ...]:
        """Roles this calibration cannot run without (the non-optional roles of its spec)."""
        spec = self.spec
        return tuple(r.name for r in spec.roles if not r.optional) if spec else ()

    @property
    def pressure_mode(self) -> Literal["none", "optional", "required"]:
        """Whether ``temperature`` takes no, an optional or a required ``pressure_kbar``."""
        if not self.accepts_pressure:
            return "none"
        return "required" if self.needs_pressure else "optional"

    # -- capabilities, overridden per calibration -------------------------------
    @property
    def accepts_pressure(self) -> bool:
        """Whether ``temperature()`` takes a ``pressure_kbar`` (the equation has a pressure term)."""
        return False

    @property
    def needs_pressure(self) -> bool:
        """Whether ``temperature()`` cannot run without a ``pressure_kbar``."""
        return False

    # -- public API -------------------------------------------------------------
    @_front_door
    def temperature(
        self,
        x: Values,
        *,
        data: pd.DataFrame | None = None,
        pressure_kbar: Values = None,
        a_sio2: Values = 1.0,
        a_tio2: Values = 1.0,
        **options: Any,
    ) -> pd.DataFrame:
        """Temperature from the measured content ``x`` (ppm by weight).

        Args:
            x: Ti or Zr content: scalar, array-like, Series, or a column name of ``data``.
            data: DataFrame holding the columns named in any argument.
            pressure_kbar: Pressure in kbar; required or optional depending on the calibration.
            a_sio2: Silica activity (calibrations that accept it).
            a_tio2: TiO2 activity (calibrations that accept it).
            **options: Calibration-specific options (see ``options``).

        Returns:
            DataFrame with ``T_C``, ``in_range`` and, when given, ``P_kbar``;
            ``attrs`` holds the calibration name, reference and uncertainty text.

        Raises:
            ValueError: If an argument the calibration does not use is not at its default,
                or a required pressure is missing.
        """
        index = index_of(x, data)
        xv = resolve(x, data, index)
        p = None if pressure_kbar is None else resolve(pressure_kbar, data, index)
        a_s, a_t = resolve(a_sio2, data, index), resolve(a_tio2, data, index)
        self._validate(p, a_s, a_t, options)
        t_c = self._temperature_c(xv, p, a_s, a_t, **options)
        return self._result(index, t_c, p)

    @_front_door
    def pressure(
        self,
        x: Values,
        temperature_c: Values,
        *,
        data: pd.DataFrame | None = None,
        a_tio2: Values = 1.0,
    ) -> pd.DataFrame:
        """Pressure in kbar from content ``x`` (ppm) and temperature in °C (where the calibration allows).

        Args:
            x: Content (ppm): scalar, array-like, Series, or a column name of ``data``.
            temperature_c: Temperature in °C, same forms as ``x``.
            data: DataFrame holding the columns named in any argument.
            a_tio2: TiO2 activity (calibrations that accept it).

        Returns:
            DataFrame with ``P_kbar`` and ``in_range``.

        Raises:
            ValueError: If the calibration cannot be solved for pressure.
        """
        msg = f"{self.name} cannot be solved for pressure"
        raise ValueError(msg)

    # -- internals --------------------------------------------------------------
    def _validate(
        self,
        p: np.ndarray | None,
        a_s: np.ndarray,
        a_t: np.ndarray,
        options: dict[str, Any],
    ) -> None:
        if self.needs_pressure and p is None:
            msg = f"{self.name} needs pressure_kbar"
            raise ValueError(msg)
        if p is not None and not self.accepts_pressure:
            msg = f"{self.name} has no pressure term"
            raise ValueError(msg)
        if not self.accepts_sio2 and (a_s != 1).any():
            msg = f"{self.name} has no a_sio2 argument"
            raise ValueError(msg)
        if not self.accepts_tio2 and (a_t != 1).any():
            msg = f"{self.name} has no a_tio2 argument"
            raise ValueError(msg)
        unknown = set(options) - set(self.options)
        if unknown:
            msg = f"{self.name} has no option(s) {sorted(unknown)}"
            raise TypeError(msg)

    def _temperature_c(
        self,
        x: np.ndarray,
        p: np.ndarray | None,
        a_sio2: np.ndarray,
        a_tio2: np.ndarray,
        **options: Any,
    ) -> np.ndarray:
        raise NotImplementedError

    def _result(
        self,
        index: pd.Index,
        t_c: np.ndarray,
        p: np.ndarray | None,
        extra: dict[str, np.ndarray] | None = None,
        extra_ok: np.ndarray | None = None,
    ) -> pd.DataFrame:
        lo, hi = self.t_range_c
        ok = np.isfinite(t_c) & (t_c >= lo) & (t_c <= hi)
        if extra_ok is not None:
            ok &= extra_ok
        if p is not None and self.p_range_kbar is not None:
            ok &= (p >= self.p_range_kbar[0]) & (p <= self.p_range_kbar[1])
        out = pd.DataFrame({"T_C": t_c}, index=index)
        if p is not None:
            out["P_kbar"] = p
        for key, val in (extra or {}).items():
            out[key] = val
        out["in_range"] = ok
        out.attrs.update(
            calibration=self.name,
            method=self.method,
            reference=self.reference,
            uncertainty=self.uncertainty,
        )
        if (~ok).any():
            warnings.warn(
                f"{self.name}: {int((~ok).sum())} value(s) outside the calibrated range",
                stacklevel=3,
            )
        return out
