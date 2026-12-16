"""Temperature and pressure of one assemblage from a thermometer and a barometer solved together."""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from petropandas.thermobaro._base import Calibration
from petropandas.thermobaro._pairing import align_phases


def _tables(
    thermometer: Calibration,
    barometer: Calibration,
    frames: dict[str, pd.DataFrame],
    minerals: Mapping[str, Any] | None,
    build_options: Mapping[str, Any],
    pair_on: str | None,
    align: str | None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any], dict[str, str]]:
    """Component tables of the two calibrations from analyses given by role (paired once)."""
    for cal in (thermometer, barometer):
        if cal.spec is None:
            msg = f"{cal.method} takes no phase roles; pass a prebuilt table with data="
            raise TypeError(msg)
        missing = [r for r in cal.roles_needed if r not in frames]
        if missing:
            msg = f"{cal.name} needs the phase(s) {missing}"
            raise TypeError(msg)
    aligned, info = align_phases(frames, pair_on=pair_on, align=align)
    built: dict[int, pd.DataFrame] = {}
    used: dict[str, str] = {}
    out = []
    for cal in (thermometer, barometer):
        spec = cal.spec
        assert spec is not None and spec.build is not None
        mins = spec.minerals(minerals)
        key = id(spec)
        if key not in built:
            opts = {k: v for k, v in build_options.items() if k in spec.options}
            sub = {n: aligned[n] for n in spec.names if n in aligned}
            built[key] = spec.build(sub, mins, **opts)
        out.append(built[key])
        used.update(
            {r: repr(m) for r, m in mins.items() if r in aligned and m is not None}
        )
    return out[0], out[1], info, used


def solve_pt(
    thermometer: Calibration,
    barometer: Calibration,
    data: pd.DataFrame | None = None,
    *,
    thermometer_options: Mapping[str, Any] | None = None,
    barometer_options: Mapping[str, Any] | None = None,
    p0_kbar: float | None = None,
    t0_c: float | None = None,
    tol: float = 1e-6,
    max_iter: int = 200,
    phases: Mapping[str, pd.DataFrame] | None = None,
    pair_on: str | None = None,
    align: str | None = None,
    minerals: Mapping[str, Any] | None = None,
    build_options: Mapping[str, Any] | None = None,
    **roles: pd.DataFrame,
) -> pd.DataFrame:
    """Pressure and temperature of every assemblage from a thermometer and a barometer solved together.

    The thermometer is evaluated at the current pressure and the barometer at the resulting temperature
    until neither changes by more than ``tol`` (kbar, °C). Any thermometer that takes a pressure can be
    paired with any barometer that takes a temperature, for example Grt-Cpx with Al-in-Opx, or
    Opx-Cpx with Opx-Cpx-P.

    The analyses are given either as one prebuilt component table (``data=``, which must hold the columns of
    both calibrations) or by role, as in ``Calibration.temperature``: ``solve_pt(t, b, opx=o, cpx=c)``. The
    phases are paired once, and each calibration gets its own component table.

    Args:
        thermometer: A calibration whose ``temperature`` takes ``pressure_kbar``.
        barometer: A calibration with a ``pressure`` that takes ``temperature_c``.
        data: Prebuilt component table.
        thermometer_options: Keyword arguments of ``thermometer.temperature`` (e.g. ``{"h2o": 2.0}``).
        barometer_options: Keyword arguments of ``barometer.pressure``.
        p0_kbar: Start pressure in kbar (thermometer first); default 10.
        t0_c: Start temperature in °C (barometer first). Give at most one of ``p0_kbar`` and ``t0_c``.
        tol: Convergence limit in kbar and °C.
        max_iter: Maximum number of iterations.
        phases, pair_on, align, minerals: As in ``Calibration.temperature``.
        build_options: Options of the component builders (e.g. ``{"fe": "fe2"}``).
        **roles: Phase analyses by role.

    Returns:
        DataFrame with ``T_C``, ``P_kbar``, ``converged``, ``n_iter`` and ``in_range`` (both calibrations at
        the solution). Rows are never dropped; a row that does not converge, or ends at a non-positive
        pressure or temperature, keeps its last iterate with ``converged=False``. A barometer that scatters around
        zero by design (``p_min_kbar = -inf``, e.g. Putirka 2005 model C) keeps its slightly negative pressures,
        which ``in_range`` flags instead. ``attrs`` holds
        ``thermometer``, ``barometer`` and, for analyses given by role, ``minerals`` and ``pairing``.

    Raises:
        ValueError: If ``p0_kbar`` and ``t0_c`` are both given, or a calibration cannot take the coupled quantity.
        TypeError: For phases the calibrations do not take, or missing ones.
    """
    if p0_kbar is not None and t0_c is not None:
        msg = "give p0_kbar or t0_c, not both"
        raise ValueError(msg)
    if not thermometer.accepts_pressure:
        msg = f"{thermometer.name} takes no pressure and cannot be coupled with a barometer"
        raise ValueError(msg)
    t_opts, p_opts = dict(thermometer_options or {}), dict(barometer_options or {})
    frames = dict(phases or {})
    names = set()
    for cal in (thermometer, barometer):
        if cal.spec is not None:
            names |= set(cal.spec.names)
    frames.update({n: roles.pop(n) for n in list(roles) if n in names})
    if roles:
        msg = f"unexpected argument(s) {sorted(roles)}"
        raise TypeError(msg)
    info: dict[str, Any] = {}
    used: dict[str, str] = {}
    if frames:
        if data is not None:
            msg = "give the phases by role or a prebuilt table (data=), not both"
            raise TypeError(msg)
        t_table, p_table, info, used = _tables(
            thermometer,
            barometer,
            frames,
            minerals,
            build_options or {},
            pair_on,
            align,
        )
    elif data is None:
        msg = "give the analyses by role (e.g. opx=..., cpx=...) or a component table with data="
        raise TypeError(msg)
    else:
        t_table = p_table = data
    index = t_table.index
    n = len(index)

    def run_t(p: np.ndarray) -> pd.DataFrame:
        return thermometer.temperature(t_table, pressure_kbar=p, **t_opts)

    p_takes_t = getattr(barometer, "needs_temperature", True)

    def run_p(t: np.ndarray) -> pd.DataFrame:
        if not p_takes_t:  # e.g. Putirka (2008) eq. 38
            return barometer.pressure(p_table, **p_opts)
        return barometer.pressure(p_table, temperature_c=t, **p_opts)

    barometer_first = t0_c is not None
    t = np.full(n, float(t0_c) if barometer_first else np.nan)
    p = np.full(
        n,
        np.nan if barometer_first else float(p0_kbar if p0_kbar is not None else 10.0),
    )
    done = np.zeros(n, dtype=bool)
    n_iter = np.zeros(n, dtype=int)
    with warnings.catch_warnings(), np.errstate(divide="ignore", invalid="ignore"):
        warnings.simplefilter("ignore", UserWarning)
        for _ in range(max_iter):
            if barometer_first:
                p_new = run_p(t)["P_kbar"].to_numpy(dtype=float)
                t_new = run_t(p_new)["T_C"].to_numpy(dtype=float)
            else:
                t_new = run_t(p)["T_C"].to_numpy(dtype=float)
                p_new = run_p(t_new)["P_kbar"].to_numpy(dtype=float)
            now = (np.nan_to_num(np.abs(p_new - p), nan=np.inf) < tol) & (
                np.nan_to_num(np.abs(t_new - t), nan=np.inf) < tol
            )
            n_iter = np.where(done, n_iter, n_iter + 1)
            # keep the last finite iterate of rows that fail
            p = np.where(np.isfinite(p_new) | ~np.isfinite(p), p_new, p)
            t = np.where(np.isfinite(t_new) | ~np.isfinite(t), t_new, t)
            done = done | now
            if done.all():
                break
        p_min = getattr(barometer, "p_min_kbar", 0.0)
        converged = done & np.isfinite(p) & np.isfinite(t) & (p > p_min) & (t > 0)
        rt = run_t(p)["in_range"].to_numpy(dtype=bool)
        rp = run_p(t)["in_range"].to_numpy(dtype=bool)
    out = pd.DataFrame(
        {
            "T_C": t,
            "P_kbar": p,
            "converged": converged,
            "n_iter": n_iter,
            "in_range": converged & rt & rp,
        },
        index=index,
    )
    out.attrs.update(thermometer=thermometer.name, barometer=barometer.name)
    if frames:
        out.attrs.update(minerals=used, pairing=info)
    return out


def masked(result: pd.DataFrame, *, keep_in_range: bool = True) -> pd.DataFrame:
    """The legacy form of a `solve_pt` result: NaN T and P where the row did not converge."""
    out = result.copy()
    bad = ~out["converged"].to_numpy(dtype=bool)
    out.loc[bad, ["T_C", "P_kbar"]] = np.nan
    cols = ["T_C", "P_kbar", "converged"] + (["in_range"] if keep_in_range else [])
    out = out[cols]
    out.attrs.update(result.attrs)
    return out
