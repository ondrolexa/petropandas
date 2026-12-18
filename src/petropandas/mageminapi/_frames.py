"""Turn MAGEMin equilibrium results into rows of tables.

Nothing here imports magemin: a result is anything with the attributes of
``magemin.EquilibriumResult``.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
from dataclasses import fields, is_dataclass

import pandas as pd

from petropandas._accessors import _sort_oxide_columns
from petropandas._core import MW

#: System properties of ``System.calculate`` when none are asked for.
DEFAULT_PROPS = (
    "rho",
    "vp",
    "vs",
    "frac_m_vol",
    "frac_s_vol",
    "frac_f_vol",
    "a_h2o",
    "d_qfm",
)
UNITS = {"vol": "ph_frac_vol", "wt": "ph_frac_wt", "mol": "ph_frac"}
DETAILS = ("em", "sf", "apfu")
#: Convergence status of results whose phases are meaningless.
FAILED = (-1, 5)
_PHASE_VARIABLES = (
    ("rho", "rho"),
    ("volume", "v"),
    ("volume_fu", "v_fu"),
    ("Vp", "vp"),
    ("Vs", "vs"),
)


def check_unit(unit: str) -> str:
    """Return *unit* if it is a mode unit."""
    if unit not in UNITS:
        msg = f"Invalid unit: {unit!r} (choose from {sorted(UNITS)})"
        raise ValueError(msg)
    return unit


def check_details(details: Sequence[str] | str) -> tuple[str, ...]:
    """Return *details* as a tuple of known detail names."""
    details = (details,) if isinstance(details, str) else tuple(details)
    unknown = [d for d in details if d not in DETAILS]
    if unknown:
        msg = f"Invalid details: {unknown} (choose from {list(DETAILS)})"
        raise ValueError(msg)
    return details


def failed(result: object) -> bool:
    """True if the minimisation failed and the phases mean nothing."""
    return result.status in FAILED  # type: ignore[attr-defined]


def warn_failed(results: Sequence[object]) -> None:
    """Warn once about the failed points among *results*."""
    bad = [i for i, r in enumerate(results) if failed(r)]
    if bad:
        warnings.warn(
            f"MAGEMin failed at point(s) {bad}; their values are NaN (see 'status')",
            UserWarning,
            stacklevel=3,
        )


def system_record(
    result: object, props: Sequence[str] | str | None
) -> dict[str, float]:
    """System properties of one result; NaN for a failed one.

    Args:
        result: A MAGEMin result.
        props: Names of numeric attributes, ``"all"`` for every one, or None for
            `DEFAULT_PROPS`.
    """
    if props is None:
        names: Sequence[str] = DEFAULT_PROPS
    elif props == "all":
        names = [n for n in _attribute_names(result) if _is_number(getattr(result, n))]
        names = [n for n in names if n not in ("p", "t", "status")]
    else:
        names = [props] if isinstance(props, str) else props
        for name in names:
            if not _is_number(getattr(result, name, None)):
                msg = f"{name!r} is not a numeric property of a MAGEMin result"
                raise ValueError(msg)
    bad = failed(result)
    return {n: math.nan if bad else getattr(result, n) for n in names}


def _attribute_names(result: object) -> list[str]:
    if is_dataclass(result):
        return [f.name for f in fields(result)]
    return list(vars(result))


def _is_number(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def _stable(result: object) -> list[int]:
    """Indices of the stable phases, leaving out the buffer; empty if failed."""
    if failed(result):
        return []
    return [
        i
        for i, name in enumerate(result.ph)  # type: ignore[attr-defined]
        if not (name == getattr(result, "buffer", None) and result.ph_type[i] == 0)  # type: ignore[attr-defined]
    ]


def phase_keys(result: object) -> dict[str, int]:
    """Map the name of every stable phase to its index in the result.

    Coexisting compositions with one name are numbered (``ilm``, ``ilm#2``),
    the most abundant first. The names are in alphabetical order, ignoring case,
    as MAGEMin's own order of phases is not guaranteed.
    """
    order = sorted(_stable(result), key=lambda i: -result.ph_frac[i])  # type: ignore[attr-defined]
    seen: dict[str, int] = {}
    keys = {}
    for i in order:
        name = result.ph[i]  # type: ignore[attr-defined]
        seen[name] = seen.get(name, 0) + 1
        keys[i] = name if seen[name] == 1 else f"{name}#{seen[name]}"
    ordered = sorted(order, key=lambda i: result.ph[i].lower())  # type: ignore[attr-defined]
    return {keys[i]: i for i in ordered}


def recast_iron(oxides: dict[str, float]) -> dict[str, float]:
    """Express MAGEMin's ``FeO`` + ``O`` (or ``Fe`` + ``O``) as ``FeO`` + ``Fe2O3``.

    Args:
        oxides: Composition in wt%. ``O`` is the oxygen in excess of ``FeO``, or,
            where the iron is given as ``Fe``, all the oxygen bound to it.

    Returns:
        The composition with the same total mass.
    """
    out = dict(oxides)
    oxygen = max(out.pop("O", 0.0), 0.0) / MW("O")
    if "Fe" in out:  # sb24: metal and the oxygen bound to it
        fe = out.pop("Fe") / MW("Fe")
        bound = min(fe, oxygen)
        out["FeO"] = bound * MW("FeO")
        oxygen -= bound
        if fe > bound:
            out["Fe"] = (fe - bound) * MW("Fe")
    if "FeO" not in out:
        if oxygen:
            out["O"] = oxygen * MW("O")
        return out
    feo = out["FeO"] / MW("FeO")
    ferric = min(oxygen, feo / 2)
    out["FeO"] = (feo - 2 * ferric) * MW("FeO")
    out["Fe2O3"] = ferric * MW("Fe2O3")
    if oxygen - ferric > 1e-12:
        out["O"] = (oxygen - ferric) * MW("O")
    return out


def phase_record(
    result: object, i: int, details: Sequence[str] = ()
) -> dict[str, float]:
    """Modes (%), composition (wt%) and variables of the stable phase *i*."""
    solution = result.ph_type[i] == 1  # type: ignore[attr-defined]
    phases = result.solution_phases if solution else result.pure_phases  # type: ignore[attr-defined]
    phase = phases[result.ph_id[i]]  # type: ignore[attr-defined]
    record = {f"mode_{u}": getattr(result, a)[i] * 100 for u, a in UNITS.items()}
    oxides = {ox: w * 100 for ox, w in zip(result.oxides, phase.comp_wt, strict=True)}  # type: ignore[attr-defined]
    record.update(recast_iron(oxides))
    record.update({column: getattr(phase, attr) for column, attr in _PHASE_VARIABLES})
    if "em" in details and solution:
        record.update(
            {f"em:{n}": v for n, v in zip(phase.em_names, phase.em_frac, strict=True)}
        )
    if "sf" in details and solution:
        record.update(
            {
                f"sf:{n}": v
                for n, v in zip(
                    phase.site_fraction_names, phase.site_fractions, strict=True
                )
            }
        )
        record.update(
            {
                f"var:{n}": v
                for n, v in zip(
                    phase.comp_variable_names, phase.comp_variables, strict=True
                )
            }
        )
    if "apfu" in details:
        apfu = dict(zip(result.elements, phase.comp_apfu, strict=True))  # type: ignore[attr-defined]
        record.update({f"apfu:{n}": v for n, v in apfu.items()})
        femg = apfu.get("Mg", 0.0) + apfu.get("Fe", 0.0)
        record["mg#"] = apfu.get("Mg", 0.0) / femg if femg > 1e-9 else math.nan
    return record


def phase_table(records: Sequence[dict[str, float]], index: pd.Index) -> pd.DataFrame:
    """Records of phases as a DataFrame with modes, oxides and variables in order."""
    df = pd.DataFrame(records, index=index)
    modes = [f"mode_{u}" for u in UNITS]
    variables = [column for column, _ in _PHASE_VARIABLES]
    rest = [c for c in df.columns if c not in (*modes, *variables)]
    detail = [c for c in rest if ":" in c or c == "mg#"]
    oxides = _sort_oxide_columns([c for c in rest if c not in detail])
    columns = [c for c in (*modes, *oxides, *variables) if c in df.columns]
    df = df.reindex(columns=columns + detail)
    # A phase without an oxide has none of it, not an unknown amount; a row without
    # a phase stays unknown
    present = df[oxides].notna().any(axis=1)
    df.loc[present, oxides] = df.loc[present, oxides].fillna(0.0)
    return df


def mode_table(results: Sequence[object], unit: str, index: pd.Index) -> pd.DataFrame:
    """Modes (%) with a column per phase name, in alphabetical order, and a row per result."""
    attr = UNITS[check_unit(unit)]
    rows = []
    for result in results:
        row: dict[str, float] = {}
        for i in _stable(result):
            name = result.ph[i]  # type: ignore[attr-defined]
            row[name] = row.get(name, 0.0) + getattr(result, attr)[i] * 100
        rows.append(row)
    df = pd.DataFrame(rows, index=index).fillna(0.0)
    df = df[sorted(df.columns, key=str.lower)]
    df.loc[[failed(r) for r in results]] = math.nan
    return df


def phase_of_name(result: object, name: str, unit: str, details: Sequence[str]) -> dict:
    """Record of the phase *name* in one result, empty if it is not stable.

    The modes of coexisting compositions of one name are added; the composition
    is that of the most abundant.
    """
    found = [i for i in _stable(result) if result.ph[i] == name]  # type: ignore[attr-defined]
    if not found:
        return {}
    main = max(found, key=lambda i: result.ph_frac[i])  # type: ignore[attr-defined]
    record = phase_record(result, main, details)
    record[f"mode_{unit}"] = sum(getattr(result, UNITS[unit])[i] for i in found) * 100
    return {
        k: v
        for k, v in record.items()
        if k == f"mode_{unit}" or not k.startswith("mode_")
    }
