"""Run every applicable thermobarometer on the phases of an assemblage: ``run`` and ``compare``."""

from __future__ import annotations

import inspect
import warnings
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from petropandas import ima
from petropandas.thermobaro._base import Calibration
from petropandas.thermobaro._pairing import align_phases
from petropandas.thermobaro._registry import DEFAULTS, registry

#: IMA symbols (lower case) that name a role differently
_ROLE_ALIASES = {
    "kfs": "afs", "san": "afs", "or": "afs", "mag": "mt", "hbl": "amp", "gl": "liq",
    "glass": "liq", "melt": "liq", "zrc": "zrn", "rut": "rt", "qtz": "qz",
}  # fmt: skip
_PHASE_COLUMNS = ("Mineral", "Phase", "mineral", "phase")


def role_of(label: str) -> str:
    """Role name of a phase label: ``"Garnet"`` -> ``"grt"``, ``"K-feldspar"`` -> ``"afs"``."""
    text = str(label).strip()
    try:
        sym = ima.symbol(text)
    except Exception:  # noqa: BLE001 - unknown labels fall through to the lower-cased text
        sym = text
    sym = str(sym).lower()
    return _ROLE_ALIASES.get(sym, sym)


def _split(
    phases: Mapping[str, pd.DataFrame] | pd.DataFrame, phase_col: str | None
) -> dict[str, pd.DataFrame]:
    if isinstance(phases, Mapping):
        return {
            role_of(k) if k not in _all_roles() else k: v for k, v in phases.items()
        }
    col = phase_col or next((c for c in _PHASE_COLUMNS if c in phases.columns), None)
    if col is None or col not in phases.columns:
        msg = f"a long table needs phase_col= naming the column of phase names; columns are {list(phases.columns)}"
        raise ValueError(msg)
    out: dict[str, pd.DataFrame] = {}
    for label, group in phases.groupby(col, sort=False):
        role = role_of(label)
        out[role] = pd.concat([out[role], group]) if role in out else group
    return out


def _all_roles() -> set[str]:
    return {r for c in registry if c.spec is not None for r in c.spec.names}


def methods_for(roles: Iterable[str]) -> list[str]:
    """Methods whose calibrations can run with the given phase roles.

    Args:
        roles: Role names such as ``"grt"``, ``"bt"``, ``"liq"``, or a mapping keyed by them
            (for example the dict of phases you would pass to ``run``).

    Returns:
        Names of the methods you can run, in registration order. See ``registry.methods_for``.

    Examples:
        >>> tb.methods_for(["grt", "bt"])
        ['Grt-Bt', 'Ti-in-biotite']
    """
    return registry.methods_for(roles)


def _forward(cal: Calibration, meth: str, kwargs: Mapping[str, Any]) -> dict[str, Any]:
    """The keyword arguments of ``kwargs`` that ``cal.<meth>`` takes."""
    fn = getattr(cal, meth)
    params = inspect.signature(fn).parameters
    out = {}
    for k, v in kwargs.items():
        named = k in params and params[k].kind is not inspect.Parameter.VAR_KEYWORD
        if k == "a_sio2":
            ok = cal.accepts_sio2
        elif k == "a_tio2":
            ok = cal.accepts_tio2
        elif named:
            ok = True
        else:
            ok = k in cal.options
        if ok:
            out[k] = v
    return out


def _select(method: str, calibrations: str | Sequence[str]) -> list[Calibration]:
    cals = registry.by_method(method)
    if calibrations == "all":
        return cals
    if calibrations == "default":
        name = DEFAULTS.get(cals[0].method)
        return [c for c in cals if c.name == name] if name else cals[:1]
    names = [calibrations] if isinstance(calibrations, str) else list(calibrations)
    chosen = [c for c in cals if c.name in names]
    return chosen


#: mineral-liquid method -> the crystal whose equilibrium with the liquid the method assumes
_METHOD_MINERAL = {
    "Ol-Liq": "ol",
    "Opx-Liq": "opx",
    "Cpx-Liq": "cpx",
    "Cpx-Liq-P": "cpx",
    "Pl-Liq": "pl",
    "Pl-Liq-P": "pl",
    "Amp-Liq": "amp",
    "Amp-Liq-P": "amp",
}


def _equilibrium_column(
    aligned: Mapping[str, pd.DataFrame],
    cal: Calibration,
    res: pd.DataFrame,
    temperature_c: Any,
) -> pd.Series:
    """``in_equilibrium`` of the rows of ``res``: the test of the crystal the method assumes in equilibrium, else NaN.

    A saturation thermometer such as Ol-Liq needs no olivine analysis, but its result is only good for a liquid
    that is in equilibrium with the olivine; when the olivine is given, it is tested.
    """
    from petropandas.thermobaro._equilibrium import check_equilibrium

    role = _METHOD_MINERAL.get(cal.method)
    nan = pd.Series(np.nan, index=res.index, dtype=object)
    if role is None or role not in aligned or "liq" not in aligned:
        return nan
    t = res["T_C"] if "T_C" in res.columns else temperature_c
    if role == "pl" and t is None:
        return nan
    chk = check_equilibrium(
        liq=aligned["liq"], temperature_c=t, align="index", **{role: aligned[role]}
    )
    return chk["in_equilibrium"].astype(object)


def run(
    phases: Mapping[str, pd.DataFrame] | pd.DataFrame,
    *,
    phase_col: str | None = None,
    pair_on: str | None = None,
    align: str | None = None,
    methods: Sequence[str] | None = None,
    calibrations: str | Sequence[str] = "default",
    pressure_kbar: Any = None,
    temperature_c: Any = None,
    minerals: Mapping[str, Any] | None = None,
    equilibrium: bool = False,
    **options: Any,
) -> pd.DataFrame:
    """Run every thermobarometer the phases allow and return one tidy table.

    Args:
        phases: Analyses (oxide wt%) by phase, either a dict ``{"grt": df, "bt": df}`` (keys may also
            be mineral names, resolved with ``petropandas.ima``) or one long table, as read by
            ``read_epma``, with a column of phase names.
        phase_col: Column of phase names of a long table; default the first of
            ``Mineral``, ``Phase``.
        pair_on: Column or index level that pairs the analyses of the phases (e.g. ``"Sample"``).
        align: ``"index"`` or ``"position"`` when no key is given; see ``align_phases``.
        methods: Only these methods; default every method the phases allow.
        calibrations: ``"default"`` (the documented default of each method), ``"all"`` or a list of
            calibration names.
        pressure_kbar: Pressure for the thermometers that take one.
        temperature_c: Temperature for the barometers.
        minerals: Other `Mineral` variants by role, e.g. ``{"grt": Grt.variant(fe3="droop")}``.
        equilibrium: Add a boolean column ``in_equilibrium`` to the rows of mineral-liquid methods (``ol``, ``cpx``,
            ``opx``, ``amp`` or ``pl`` with ``liq``), from
            [`check_equilibrium`][petropandas.thermobaro._equilibrium.check_equilibrium]; other rows hold ``NaN``.
            The test of plagioclase needs the temperature of the row (a thermometer's ``T_C``, or ``temperature_c``).
        **options: Further arguments (``h2o``, ``a_tio2``, ``fe``, ...), passed to the calibrations
            that take them.

    Returns:
        DataFrame, one row per assemblage and calibration, indexed by the pair key (named ``pair``),
        with ``method``, ``calibration``, ``T_C``, ``P_kbar``, ``in_range``. A thermometer
        row holds the pressure it was run at, a barometer row the temperature it was given. Methods
        that need a pressure or temperature that was not given are left out and listed in
        ``attrs["skipped"]``.
    """
    frames = _split(phases, phase_col)
    if not frames:
        msg = "no phases given"
        raise ValueError(msg)
    aligned, info = align_phases(frames, pair_on=pair_on, align=align)
    avail = registry.methods_for(aligned)
    if methods is not None:
        unknown = [
            m for m in methods if m.lower() not in {a.lower() for a in registry.methods}
        ]
        if unknown:
            msg = f"unknown method(s) {unknown}; known: {registry.methods}"
            raise ValueError(msg)
        keep = {m.lower() for m in methods}
        avail = [m for m in avail if m.lower() in keep]
    parts: list[pd.DataFrame] = []
    skipped: list[dict[str, str]] = []
    for method in avail:
        for cal in _select(method, calibrations):
            needed = [r for r in cal.roles_needed if r not in aligned]
            if needed:
                continue
            meth = "temperature" if cal.solves_for == "T" else "pressure"
            kw = _forward(cal, meth, options)
            if cal.solves_for == "T" and cal.pressure_mode != "none":
                if pressure_kbar is None and cal.pressure_mode == "required":
                    skipped.append(
                        {
                            "method": method,
                            "calibration": cal.name,
                            "reason": "needs pressure_kbar",
                        }
                    )
                    continue
                if pressure_kbar is not None:
                    kw["pressure_kbar"] = pressure_kbar
            if cal.solves_for == "P":
                if temperature_c is None:
                    skipped.append(
                        {
                            "method": method,
                            "calibration": cal.name,
                            "reason": "needs temperature_c",
                        }
                    )
                    continue
                kw["temperature_c"] = temperature_c
            roles = (
                {n: aligned[n] for n in cal.spec.names if n in aligned}
                if cal.spec
                else {}
            )
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    res = getattr(cal, meth)(**roles, minerals=minerals, **kw)
            except (
                KeyError
            ) as err:  # an element the analyses do not give (Zr of a melt, ...)
                skipped.append(
                    {
                        "method": method,
                        "calibration": cal.name,
                        "reason": str(err.args[0]) if err.args else "missing input",
                    }
                )
                continue
            cols = [c for c in ("T_C", "P_kbar", "in_range") if c in res.columns]
            tidy = res[cols].copy()
            if equilibrium:
                tidy["in_equilibrium"] = _equilibrium_column(
                    aligned, cal, res, temperature_c
                )
            tidy.insert(0, "calibration", cal.name)
            tidy.insert(0, "method", cal.method)
            parts.append(tidy)
    if parts:
        out = pd.concat(parts)
    else:
        out = pd.DataFrame(
            columns=["method", "calibration", "T_C", "P_kbar", "in_range"]
        )
    if equilibrium and "in_equilibrium" not in out:
        out["in_equilibrium"] = pd.Series(dtype=object)
    out.index.name = "pair"
    out.attrs.update(pairing=info, skipped=skipped)
    return out


def compare(
    method: str,
    phases: Mapping[str, pd.DataFrame] | pd.DataFrame | None = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """Every calibration of one method side by side.

    Takes the arguments of [`run`][petropandas.thermobaro._run.run]. Returns one row per assemblage with
    columns ``(calibration, quantity)``: ``T_C`` (or ``P_kbar``) and ``in_range`` of each calibration,
    so ``result.xs("T_C", axis=1, level=1)`` is the table of temperatures.

    Args:
        method: Method name, e.g. ``"Grt-Bt"``.
        phases: Oxide analyses (wt%) by role, ``{"grt": df_grt, "bt": df_bt}``, or one long
            table with a column of phase names (then pass ``phase_col=`` and, to pair rows, ``pair_on=``).
        **kwargs: Forwarded to ``run``: ``pressure_kbar``, ``temperature_c``, ``pair_on``,
            ``minerals``, ``equilibrium``, ... (``calibrations`` and ``methods`` are set here).

    Returns:
        DataFrame with two-level columns; empty if no calibration of the method can run.

    Raises:
        TypeError: If ``phases`` is not given.

    Examples:
        >>> tb.compare("Grt-Bt", {"grt": grt, "bt": bt}, pressure_kbar=5.0).xs("T_C", axis=1, level=1)
    """
    if phases is None:
        msg = "give the phases (a dict of analyses by role, or a long table)"
        raise TypeError(msg)
    kwargs.pop("calibrations", None)
    kwargs.pop("methods", None)
    long = run(phases, methods=[method], calibrations="all", **kwargs)
    if long.empty:
        return pd.DataFrame()
    solved = (
        "T_C" if long["T_C"].notna().any() and method not in _p_methods() else "P_kbar"
    )
    wide = {}
    for name, grp in long.groupby("calibration", sort=False):
        wide[(name, solved)] = grp[solved]
        wide[(name, "in_range")] = grp["in_range"]
    out = pd.DataFrame(wide)
    out.columns = pd.MultiIndex.from_tuples(
        out.columns, names=["calibration", "quantity"]
    )
    out.attrs.update(long.attrs)
    return out


def _p_methods() -> set[str]:
    return {c.method for c in registry if c.solves_for == "P"}
