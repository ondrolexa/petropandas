"""Pure calculation functions for EMPA oxide wt% data."""

from __future__ import annotations

import math
import re

import numpy as np
import pandas as pd

from petropandas._core import (
    MW,
    _cations_per,
    _detect_col,
    _element_charge,
    _element_of,
    _formula_cols,
    _ion_name,
    _ion_to_oxide,
    _is_oxide,
    _oxide_cols,
    _oxygens_per,
    _parse_ion,
)

# Matches an expr that is *only* a single column reference (bare identifier or one
# backtick-quoted name) with nothing else - used to tell "reference this one column"
# (a missing name should raise) apart from a genuine multi-term expression (a missing
# name should default to 0, see `eval_expr`).
_SINGLE_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$|^`[^`]+`$")
_NAME_TOKEN_RE = re.compile(r"`([^`]+)`|\b([A-Za-z_][A-Za-z0-9_]*)\b")
# Python/numexpr keywords and function names DataFrame.eval() resolves itself - must
# not be mistaken for missing columns and zero-filled.
_EVAL_RESERVED = {
    "and",
    "or",
    "not",
    "in",
    "is",
    "if",
    "else",
    "True",
    "False",
    "None",
    "abs",
    "sqrt",
    "log",
    "log10",
    "log1p",
    "exp",
    "sin",
    "cos",
    "tan",
    "arcsin",
    "arccos",
    "arctan",
    "sinh",
    "cosh",
    "tanh",
    "where",
    "arctan2",
}


def _referenced_names(expr: str) -> set[str]:
    """Bare/backtick-quoted identifiers referenced in a `DataFrame.eval()` expression."""
    names = set()
    for backtick, ident in _NAME_TOKEN_RE.findall(expr):
        name = backtick or ident
        if backtick or name not in _EVAL_RESERVED:
            names.add(name)
    return names


# Element symbol immediately followed by a `{charge}` suffix, e.g. "Fe{2+}", "Al{3+}",
# "Na{+}" — the ion-notation convention used for column names throughout this library.
# Validated against `_parse_ion` before quoting to reject false positives (curly braces
# aren't otherwise meaningful in an eval expression, so false positives should be rare
# in practice).
_ION_TOKEN_RE = re.compile(r"[A-Z][a-z]?\{[^{}]*\}")


def _autoquote_ions(expr: str) -> str:
    """Backtick-quote ion-notation column references (e.g. ``Fe{2+}``) not already quoted."""
    parts = re.split(r"(`[^`]*`)", expr)
    for i, part in enumerate(parts):
        if part.startswith("`"):
            continue
        parts[i] = _ION_TOKEN_RE.sub(
            lambda m: f"`{m.group(0)}`" if _parse_ion(m.group(0)) else m.group(0),
            part,
        )
    return "".join(parts)


def eval_expr(expr: str, data: pd.DataFrame) -> pd.Series:
    """Evaluate a column expression against a DataFrame.

    Args:
        expr: A column name of ``data`` (matched directly, so exotic
            names like ion notation ``"Al{3+}"`` work with no
            escaping), or a ``DataFrame.eval()`` expression. Ion-notation
            names (``Elem{charge}``, e.g. ``"Mg{2+} + Fe{2+}"``) are
            auto-quoted and need no backticks; any other
            special-character column name must be wrapped in backticks
            to combine it with the rest of the expression (e.g.
            ``` "`My Col` + `Fe{2+}`" ```). A name missing from ``data``
            defaults to 0 *within a multi-term expression*; a single
            column reference that's entirely missing still raises.
        data: Samples in rows, variables in columns.

    Returns:
        The per-row values as a ``pandas.Series``.

    Raises:
        TypeError: If ``expr`` evaluates to something other than a
            ``pandas.Series`` (e.g. a constant expression).
    """
    stripped = expr.strip()
    if stripped in data.columns:
        result = data[stripped]
    else:
        auto_expr = _autoquote_ions(stripped)
        if _SINGLE_NAME_RE.fullmatch(auto_expr):
            result = data.eval(auto_expr)
        else:
            missing = _referenced_names(auto_expr) - set(data.columns)
            if missing:
                data = data.copy()
                for name in missing:
                    data[name] = 0.0
            result = data.eval(auto_expr)
    if not isinstance(result, pd.Series):
        raise TypeError(
            f"Expression {expr!r} must evaluate to a pandas Series, "
            f"got {type(result).__name__}"
        )
    return result


def molecular_weights(cols: pd.Index | list[str]) -> pd.Series:
    """Return molecular weight for each oxide column name.

    Args:
        cols: List or index of oxide formula strings.

    Returns:
        Series of molecular weights keyed by column name.
    """

    return pd.Series({c: MW(c) for c in cols}, dtype=float)


# ---------------------------------------------------------------------------
# Unit conversion
# ---------------------------------------------------------------------------


def _get_moles(df: pd.DataFrame, units: str) -> pd.DataFrame:
    """Return molar proportions from either wt% or mole data.

    Args:
        df: DataFrame with oxide columns.
        units: Current units (``"wt%"`` or ``"moles"``).
    """
    cols = _formula_cols(df)
    if units == "moles":
        return df[cols]
    return to_moles(df)


def to_moles(df: pd.DataFrame) -> pd.DataFrame:
    """Convert oxide wt% to moles by dividing by molecular weight.

    Args:
        df: DataFrame with oxide columns in wt%.

    Returns:
        DataFrame of molar proportions.
    """
    cols = _formula_cols(df)
    mw = molecular_weights(cols)
    return df[cols].div(mw)


def to_oxides(df: pd.DataFrame) -> pd.DataFrame:
    """Convert molar proportions back to oxide wt%.

    Args:
        df: DataFrame with oxide columns in moles.

    Returns:
        DataFrame of oxide weight percentages.
    """
    cols = _formula_cols(df)
    mw = molecular_weights(cols)
    return df[cols].mul(mw)


_VALID_UNITS = {"wt%", "moles", "apfu"}


def _resolve_apfu_params(
    df: pd.DataFrame,
    n_oxygens: float | None,
    n_cations: float | None,
) -> tuple[int | float | None, int | float | None]:
    """Resolve exactly one of n_oxygens/n_cations, falling back to df.attrs.

    Args:
        df: DataFrame whose ``attrs`` may hold ``petro_n_oxygens``/
            ``petro_n_cations`` fallback values.
        n_oxygens: Explicit oxygen denominator, or *None*.
        n_cations: Explicit cation total, or *None*.

    Returns:
        The resolved ``(n_oxygens, n_cations)`` pair, with exactly one set.

    Raises:
        ValueError: If neither or both are resolvable.
    """
    if (n_oxygens is None) == (n_cations is None):
        n_oxygens = n_oxygens or df.attrs.get("petro_n_oxygens")
        n_cations = n_cations or df.attrs.get("petro_n_cations")
    if (n_oxygens is None) == (n_cations is None):
        msg = (
            "Specify exactly one of n_oxygens or n_cations "
            "(or set petro_n_oxygens/petro_n_cations in attrs)"
        )
        raise ValueError(msg)
    return n_oxygens, n_cations


def convert(
    df: pd.DataFrame,
    to_unit: str,
    *,
    from_unit: str | None = None,
    n_oxygens: float | None = None,
    n_cations: float | None = None,
    total: float | pd.Series | None = None,
) -> pd.DataFrame:
    """Convert a DataFrame between unit systems (wt%, moles, APFU).

    This is the single entry-point for all unit conversions.

    Args:
        df: DataFrame with oxide or ion columns.
        to_unit: Target unit — ``"wt%"``, ``"moles"``, or ``"apfu"``.
        from_unit: Current unit of *df*.  When *None* (default) assumed
            to be ``"wt%"``.
        n_oxygens: Oxygen denominator for APFU normalisation.
            Required when *to_unit* or *from_unit* is ``"apfu"``
            (unless found in ``df.attrs``).
        n_cations: Cation total for APFU normalisation.
            Mutually exclusive with *n_oxygens*.
        total: When converting *from* ``"apfu"``, the analytical total to
            rescale the reconstructed oxide wt% to.  When *None* (default)
            falls back to ``df.attrs["petro_total"]``; if that is also
            absent, the raw formula-unit masses are returned unscaled.

    Returns:
        Converted DataFrame.

    Raises:
        ValueError: If an invalid unit is given, both or neither of
            *n_oxygens*/*n_cations* are provided when needed, or APFU
            normalisation parameters cannot be resolved.
    """
    if to_unit not in _VALID_UNITS:
        msg = f"Invalid to_unit {to_unit!r} (expected one of {sorted(_VALID_UNITS)})"
        raise ValueError(msg)

    if from_unit is None:
        from_unit = "wt%"
    elif from_unit not in _VALID_UNITS:
        msg = (
            f"Invalid from_unit {from_unit!r} (expected one of {sorted(_VALID_UNITS)})"
        )
        raise ValueError(msg)

    if from_unit == to_unit:
        return df.copy()

    # ---- wt% ↔ moles --------------------------------------------------------
    if from_unit == "wt%" and to_unit == "moles":
        return to_moles(df)
    if from_unit == "moles" and to_unit == "wt%":
        return to_oxides(df)

    # ---- → apfu -------------------------------------------------------------
    if to_unit == "apfu":
        n_oxygens, n_cations = _resolve_apfu_params(df, n_oxygens, n_cations)
        return to_apfu(df, n_oxygens=n_oxygens, n_cations=n_cations, units=from_unit)

    # ---- apfu → … -----------------------------------------------------------
    if from_unit == "apfu":
        n_oxygens, n_cations = _resolve_apfu_params(df, n_oxygens, n_cations)
        if total is None:
            total = df.attrs.get("petro_total")
        oxide_wt = from_apfu(df, n_oxygens=n_oxygens, n_cations=n_cations, total=total)
        if to_unit == "wt%":
            return oxide_wt
        # to_unit == "moles"
        return to_moles(oxide_wt)

    # unreachable
    msg = f"Unsupported conversion: {from_unit!r} → {to_unit!r}"
    raise ValueError(msg)


def cation_moles(df: pd.DataFrame, units: str = "wt%") -> pd.DataFrame:
    """Compute moles of cation for each oxide.

    Args:
        df: DataFrame with oxide columns.
        units: Current units (``"wt%"`` or ``"moles"``).

    Returns:
        DataFrame of cation moles (moles × cations per formula unit).
    """
    cols = _oxide_cols(df)
    moles = _get_moles(df, units)
    cations_per = pd.Series({c: _cations_per(c) for c in cols}, dtype=float)
    return moles.mul(cations_per)


def oxygen_moles(df: pd.DataFrame, units: str = "wt%") -> pd.DataFrame:
    """Compute moles of oxygen contributed by each oxide.

    Args:
        df: DataFrame with oxide columns.
        units: Current units (``"wt%"`` or ``"moles"``).

    Returns:
        DataFrame of oxygen moles (moles × oxygens per formula unit).
    """
    cols = _oxide_cols(df)
    moles = _get_moles(df, units)
    oxygens_per = pd.Series({c: _oxygens_per(c) for c in cols}, dtype=float)
    return moles.mul(oxygens_per)


# ---------------------------------------------------------------------------
# APFU — output uses ion column names
# ---------------------------------------------------------------------------


def _oxide_to_ion_col(oxide: str) -> str:
    """Convert an oxide column name to ion notation.

    Args:
        oxide: Oxide formula string (e.g. ``"SiO2"``).

    Returns:
        Ion column name (e.g. ``"Si{4+}"``).
    """
    el = _element_of(oxide)
    if not el:
        return oxide
    n_c = _cations_per(oxide)
    n_o = _oxygens_per(oxide)
    charge = 2 * n_o // n_c
    return _ion_name(el, int(charge))


def to_apfu(
    df: pd.DataFrame,
    *,
    n_oxygens: float | None = None,
    n_cations: float | None = None,
    units: str = "wt%",
) -> pd.DataFrame:
    """Convert oxide data to atoms per formula unit (APFU).

    Exactly one of ``n_oxygens`` or ``n_cations`` must be provided.

    Args:
        df: DataFrame with oxide columns.
        n_oxygens: Target number of oxygens per formula unit.
        n_cations: Target number of cations per formula unit.
        units: Current units of *df* (``"wt%"`` or ``"moles"``).

    Returns:
        DataFrame with ion-named columns (e.g. ``"Si{4+}"``, ``"Fe{2+}"``).
        Non-oxide formula columns (e.g. ``"F"``, ``"Cl"``) are included
        with APFU equal to their molar proportions (no oxygen normalization).

    Raises:
        ValueError: If both or neither of *n_oxygens*/*n_cations* are given.
    """
    if (n_oxygens is None) == (n_cations is None):
        msg = "Specify exactly one of n_oxygens or n_cations"
        raise ValueError(msg)

    oxide_cols = _oxide_cols(df)
    all_formula = _formula_cols(df)
    elem_cols = [c for c in all_formula if c not in oxide_cols]

    moles = _get_moles(df, units)

    if oxide_cols:
        cations_per = pd.Series({c: _cations_per(c) for c in oxide_cols}, dtype=float)
        cat = moles[oxide_cols].mul(cations_per)

        if n_oxygens is not None:
            oxygens_per = pd.Series(
                {c: _oxygens_per(c) for c in oxide_cols}, dtype=float
            )
            oxy = moles[oxide_cols].mul(oxygens_per)
            factor = n_oxygens / oxy.sum(axis=1)
        else:
            factor = n_cations / cat.sum(axis=1)

        oxide_apfu = cat.mul(factor, axis=0)
        rename = {col: _oxide_to_ion_col(col) for col in oxide_cols}
        oxide_apfu = oxide_apfu.rename(columns=rename)
    else:
        oxide_apfu = pd.DataFrame(index=df.index)

    if elem_cols:
        elem_apfu = moles[elem_cols].copy()
        oxide_apfu = pd.concat([oxide_apfu, elem_apfu], axis=1)

    return oxide_apfu


def to_apfu_by_charge(
    df: pd.DataFrame, *, target_charges: float, units: str = "wt%"
) -> pd.DataFrame:
    """Convert oxide data to charge-normalised cation moles.

    Used for minerals normalised on total positive charge (e.g.
    chlorite's 28-charge convention) rather than a fixed oxygen count.
    Columns stay oxide-named (e.g. ``"FeO"``); callers rename to ion
    notation according to their own charge convention, since minerals
    using this convention may assign a cation's charge differently than
    the oxide it was reported as (e.g. always Fe²⁺ regardless of input).

    Args:
        df: DataFrame with oxide columns.
        target_charges: Target total positive charge per formula unit.
        units: Current units of *df* (``"wt%"`` or ``"moles"``).

    Returns:
        DataFrame of charge-normalised cation moles, oxide-named columns.
    """
    oxide_df = df if units == "wt%" else to_oxides(df)
    cols = _oxide_cols(oxide_df)
    mw = molecular_weights(cols)
    moles = oxide_df[cols].div(mw)

    charge_per = pd.Series(
        {c: _cations_per(c) * _element_charge(_element_of(c)) for c in cols}
    )
    total_charges = moles.mul(charge_per).sum(axis=1)
    factor = target_charges / total_charges

    cations_per = pd.Series({c: _cations_per(c) for c in cols}, dtype=float)
    return moles.mul(cations_per).mul(factor, axis=0)


def from_apfu(
    apfu_df: pd.DataFrame,
    *,
    n_oxygens: float | None = None,
    n_cations: float | None = None,
    total: float | None = None,
) -> pd.DataFrame:
    """Convert APFU back to oxide wt%.

    Reverses [`to_apfu`][petropandas._calc.to_apfu] by mapping each ion to its standard oxide,
    computing proportional moles, normalising to *n_oxygens* or
    *n_cations*, and converting to weight percent.

    Exactly one of ``n_oxygens`` or ``n_cations`` must be provided.

    Args:
        apfu_df: DataFrame with ion-named columns (e.g. ``"Si{4+}"``).
        n_oxygens: Number of oxygens in the formula unit.
        n_cations: Number of cations in the formula unit.
        total: If given, normalise each row so the oxide wt% sum to this
            value (e.g. the original analytical total).  When *None* the
            raw formula-unit masses are returned.

    Returns:
        DataFrame with oxide columns in wt%.

    Raises:
        ValueError: If both or neither of *n_oxygens*/*n_cations* are given.
    """
    if (n_oxygens is None) == (n_cations is None):
        msg = "Specify exactly one of n_oxygens or n_cations"
        raise ValueError(msg)

    oxide_data: dict[str, pd.Series] = {}
    for col in apfu_df.columns:
        parsed = _parse_ion(col)
        if parsed is None:
            continue
        el, charge = parsed
        oxide = _ion_to_oxide(el, charge)
        cat_per = 1 if charge % 2 == 0 else 2
        oxy_per = charge // 2 if charge % 2 == 0 else charge
        prop_moles = apfu_df[col] / cat_per
        oxide_data[oxide] = {
            "prop_moles": prop_moles,
            "cat_per": cat_per,
            "oxy_per": oxy_per,
            "mw": MW(oxide),
        }

    if not oxide_data:
        return pd.DataFrame(index=apfu_df.index)

    prop_df = pd.DataFrame(
        {k: v["prop_moles"] for k, v in oxide_data.items()}, index=apfu_df.index
    )
    cat_per_series = pd.Series(
        {k: v["cat_per"] for k, v in oxide_data.items()}, dtype=float
    )
    oxy_per_series = pd.Series(
        {k: v["oxy_per"] for k, v in oxide_data.items()}, dtype=float
    )
    mw_series = pd.Series({k: v["mw"] for k, v in oxide_data.items()}, dtype=float)

    if n_oxygens is not None:
        total_ref = prop_df.mul(oxy_per_series).sum(axis=1)
    else:
        total_ref = prop_df.mul(cat_per_series).sum(axis=1)

    safe_total = total_ref.replace(0, 1)
    ref = n_oxygens if n_oxygens is not None else n_cations
    factor = ref / safe_total

    oxide_moles = prop_df.mul(factor, axis=0)
    oxide_wt = oxide_moles.mul(mw_series)

    if total is not None:
        row_totals = oxide_wt.sum(axis=1)
        safe_totals = row_totals.replace(0, 1)
        oxide_wt = oxide_wt.div(safe_totals, axis=0).mul(total, axis=0)

    return oxide_wt


def normalize(df: pd.DataFrame, to: float | pd.Series = 100.0) -> pd.DataFrame:
    """Normalise formula columns so each row sums to *to*.

    Args:
        df: DataFrame with formula columns (wt% or molar proportions).
        to: Target row sum (default 100). Either a scalar applied to every
            row, or a `pd.Series` aligned to `df.index` giving a different
            target sum per row.

    Returns:
        Normalised DataFrame.
    """
    cols = _formula_cols(df)
    total = df[cols].sum(axis=1)
    return df[cols].div(total, axis=0).mul(to, axis=0)


# Shannon effective ionic radii (VI-coordinate, high-spin where applicable), in
# angstroms. Used only to break ties among cations of equal charge when
# ordering APFU columns — not for crystallographic calculation, so approximate
# values are fine as long as the relative ordering within each charge group is
# right.
_ION_RADIUS: dict[tuple[str, int], float] = {
    ("P", 5): 0.17,
    ("Nb", 5): 0.64,
    ("Si", 4): 0.26,
    ("Ti", 4): 0.605,
    ("Sn", 4): 0.69,
    ("Zr", 4): 0.72,
    ("Al", 3): 0.535,
    ("Cr", 3): 0.615,
    ("V", 3): 0.64,
    ("Fe", 3): 0.645,
    ("Mn", 3): 0.645,
    ("Ti", 3): 0.67,
    ("Mg", 2): 0.72,
    ("Zn", 2): 0.74,
    ("Fe", 2): 0.78,
    ("Mn", 2): 0.83,
    ("Ca", 2): 1.00,
    ("Sr", 2): 1.18,
    ("Ba", 2): 1.35,
    ("Na", 1): 1.02,
    ("K", 1): 1.38,
}


def _apfu_sort_key(col: str) -> tuple[int, float]:
    """Sort key for an ion-named APFU column: decreasing charge, then
    increasing ionic radius.

    Approximates the conventional order structural formulas are written in —
    small, high-charge cations (tetrahedral, T) first, through octahedral
    (M), to large, low-charge interlayer/interstitial (A/B/X) cations last.
    Unrecognised ions sort last within their charge group.
    """
    parsed = _parse_ion(col)
    if parsed is None:
        return (0, float("inf"))
    element, charge = parsed
    return (-charge, _ION_RADIUS.get((element, charge), float("inf")))


def sort_apfu_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Reorder ion-named columns by decreasing charge, then increasing
    ionic radius (see `_apfu_sort_key`).

    Args:
        df: DataFrame with ion-named columns (e.g. ``"Si{4+}"``).

    Returns:
        Same DataFrame, with columns reordered.
    """
    return df[sorted(df.columns, key=_apfu_sort_key)]


# ---------------------------------------------------------------------------
# Stoichiometry scoring — used by MineralAccessor.check_stoichiometry
# ---------------------------------------------------------------------------


def _score_trapezoidal(value, ideal_low, ideal_high, margin=1.5):
    """Score *value* on a 0-1 trapezoidal scale.

    Returns 1.0 when *value* is inside ``[ideal_low, ideal_high]``,
    linearly decays to 0.0 at ``ideal_low - margin`` or
    ``ideal_high + margin``, and 0.0 outside the acceptable range.

    Args:
        value: Measured value to score.
        ideal_low: Lower bound of the perfect range.
        ideal_high: Upper bound of the perfect range.
        margin: Width of the linear decay zone on each side.

    Returns:
        Score between 0.0 and 1.0.
    """
    if ideal_low <= value <= ideal_high:
        return 1.0
    if value < ideal_low:
        return max(0.0, (value - (ideal_low - margin)) / margin)
    return max(0.0, ((ideal_high + margin) - value) / margin)


def score_analytical_total(
    oxide_total: pd.Series, ideal_range: tuple[float, float]
) -> pd.Series:
    """Score oxide wt% total against a mineral's ideal analytical-total range.

    Args:
        oxide_total: Per-analysis sum of oxide wt% columns.
        ideal_range: ``(low, high)`` bounds of the perfect-fit range.

    Returns:
        Series of trapezoidal scores (0-1), indexed like *oxide_total*.
    """
    ideal_low, ideal_high = ideal_range
    return oxide_total.map(lambda v: _score_trapezoidal(v, ideal_low, ideal_high))


def score_cation_deviation(
    apfu_df: pd.DataFrame, ideal_cations: float | None
) -> pd.Series:
    """Score total APFU against a mineral's ideal cation count.

    Args:
        apfu_df: APFU DataFrame (one row per analysis).
        ideal_cations: Ideal cation total, or *None* if the mineral does
            not define one (all-NaN result).

    Returns:
        Series of scores (0-1), 1.0 at the ideal cation total.
    """
    if ideal_cations is None:
        return pd.Series(np.nan, index=apfu_df.index)
    apfu_sum = apfu_df.sum(axis=1)
    return (1.0 - (apfu_sum - ideal_cations).abs() / ideal_cations).clip(lower=0.0)


def total_charge(apfu_df: pd.DataFrame) -> pd.Series:
    """Sum ion charge x amount over ion-named columns.

    Args:
        apfu_df: APFU DataFrame with ion- or oxide-named columns (non-ion
            columns contribute 0).

    Returns:
        Series of total positive charge per row.
    """
    charges = {col: (_parse_ion(col) or (None, 0))[1] for col in apfu_df.columns}
    return apfu_df.mul(pd.Series(charges)).sum(axis=1)


def score_charge_balance(apfu_df: pd.DataFrame, n_oxygens: float) -> pd.Series:
    """Score total positive charge against the charge expected from *n_oxygens*.

    Args:
        apfu_df: APFU DataFrame with ion- or oxide-named columns.
        n_oxygens: Number of oxygens per formula unit.

    Returns:
        Series of scores (0-1), exponentially decaying with the charge
        residual.
    """
    residuals = (total_charge(apfu_df) - 2.0 * n_oxygens).abs()
    return np.exp(-residuals / 0.5)


def score_fe3_validity(apfu_df: pd.DataFrame, fe_split_ok: bool) -> pd.Series:
    """Binary check that Fe{3+}/Fe{2+} are non-negative after valence splitting.

    Args:
        apfu_df: APFU DataFrame.
        fe_split_ok: Whether a Fe valence split was actually performed
            for this mineral/analysis.

    Returns:
        Series of 1.0/0.0, or all-NaN if no Fe split applies.
    """
    fe3_col, fe2_col = "Fe{3+}", "Fe{2+}"
    if not fe_split_ok or fe3_col not in apfu_df.columns:
        return pd.Series(np.nan, index=apfu_df.index)
    valid = apfu_df[fe3_col] >= 0
    if fe2_col in apfu_df.columns:
        valid = valid & (apfu_df[fe2_col] >= 0)
    return valid.astype(float)


def score_site_vacancies(
    site_alloc: pd.DataFrame, site_definitions: list[dict]
) -> pd.Series:
    """Score mean site occupancy from a site-allocation DataFrame.

    Args:
        site_alloc: Site-allocation DataFrame with ``(site, cation)``
            hierarchical columns, including ``"_unallocated"`` rows per site.
        site_definitions: Mineral's site definitions (``{"name", "capacity", ...}``).

    Returns:
        Series of scores (0-1), or all-NaN if no site has vacancy data.
    """
    unalloc_cols = [c for c in site_alloc.columns if c[1] == "_unallocated"]
    if not unalloc_cols:
        return pd.Series(np.nan, index=site_alloc.index)
    capacities = [
        site_def["capacity"]
        for col in unalloc_cols
        for site_def in site_definitions
        if site_def["name"] == col[0] and site_def["capacity"] > 0
    ]
    if not capacities:
        return pd.Series(np.nan, index=site_alloc.index)
    mean_cap = sum(capacities) / len(capacities)
    mean_unalloc = site_alloc[unalloc_cols].mean(axis=1)
    return (1.0 - mean_unalloc / mean_cap).clip(lower=0.0)


def score_leftover_cations(
    apfu_df: pd.DataFrame, site_alloc: pd.DataFrame
) -> pd.Series:
    """Score the fraction of total APFU assigned to a structural site.

    Args:
        apfu_df: APFU DataFrame.
        site_alloc: Site-allocation DataFrame with ``(site, cation)``
            hierarchical columns.

    Returns:
        Series of scores (0-1), or all-NaN if the mineral defines no sites.
    """
    site_cols = [c for c in site_alloc.columns if c[1] != "_unallocated"]
    if not site_cols:
        return pd.Series(np.nan, index=apfu_df.index)
    total_ions = apfu_df.sum(axis=1)
    allocated = site_alloc[site_cols].sum(axis=1)
    safe_total = total_ions.replace(0, 1)
    leftover_frac = ((total_ions - allocated) / safe_total).clip(lower=0.0)
    return (1.0 - leftover_frac).clip(lower=0.0)


def score_tetrahedral_fill(
    site_alloc: pd.DataFrame, site_definitions: list[dict]
) -> pd.Series:
    """Score the T-site cation sum against its capacity.

    Args:
        site_alloc: Site-allocation DataFrame with ``(site, cation)``
            hierarchical columns.
        site_definitions: Mineral's site definitions; the first entry whose
            ``name`` starts with ``"T"`` is treated as the tetrahedral site.

    Returns:
        Series of scores (0-1), or all-NaN if no T-site is defined.
    """
    t_site_def = next((s for s in site_definitions if s["name"].startswith("T")), None)
    if t_site_def is None:
        return pd.Series(np.nan, index=site_alloc.index)
    t_cols = [
        c
        for c in site_alloc.columns
        if c[0] == t_site_def["name"] and c[1] != "_unallocated"
    ]
    if not t_cols:
        return pd.Series(np.nan, index=site_alloc.index)
    t_sum = site_alloc[t_cols].sum(axis=1)
    capacity = t_site_def["capacity"]
    return t_sum.map(lambda s: _score_trapezoidal(s, capacity, capacity, margin=0.15))


# ---------------------------------------------------------------------------
# Iron oxide interconversion (FeO ↔ Fe₂O₃)
# ---------------------------------------------------------------------------


def feo_to_fe2o3(df: pd.DataFrame) -> pd.DataFrame:
    """Convert FeO wt% to Fe₂O₃ wt%, merging if Fe₂O₃ already exists.

    The FeO column is always dropped.  If Fe₂O₃ is already present, the
    converted values are **added** to it.

    Args:
        df: DataFrame with oxide columns in wt%.

    Returns:
        Copy with FeO replaced by Fe₂O₃.
    """

    work = df.copy()
    if "FeO" not in work.columns:
        return work

    feo_mw = MW("FeO")
    fe2o3_mw = MW("Fe2O3")

    feo_moles = work["FeO"] / feo_mw
    fe2o3_from_feo = feo_moles * 0.5 * fe2o3_mw

    if "Fe2O3" in work.columns:
        work["Fe2O3"] = work["Fe2O3"] + fe2o3_from_feo
    else:
        work["Fe2O3"] = fe2o3_from_feo

    work = work.drop(columns=["FeO"])
    return work


def fe2o3_to_feo(df: pd.DataFrame) -> pd.DataFrame:
    """Convert Fe₂O₃ wt% to FeO wt%, merging if FeO already exists.

    The Fe₂O₃ column is always dropped.  If FeO is already present, the
    converted values are **added** to it.

    Args:
        df: DataFrame with oxide columns in wt%.

    Returns:
        Copy with Fe₂O₃ replaced by FeO.
    """

    work = df.copy()
    if "Fe2O3" not in work.columns:
        return work

    feo_mw = MW("FeO")
    fe2o3_mw = MW("Fe2O3")

    fe2o3_moles = work["Fe2O3"] / fe2o3_mw
    feo_from_fe2o3 = fe2o3_moles * 2 * feo_mw

    if "FeO" in work.columns:
        work["FeO"] = work["FeO"] + feo_from_fe2o3
    else:
        work["FeO"] = feo_from_fe2o3

    work = work.drop(columns=["Fe2O3"])
    return work


# ---------------------------------------------------------------------------
# Valence splitting (Fe2+/Fe3+, Mn2+/Mn3+, Ti4+/Ti3+)
# ---------------------------------------------------------------------------

_VALID_METHODS = {"droop", "schumacher"}

VALENCE_PAIRS: dict[str, dict[str, object]] = {
    "Fe": {"low_charge": 2, "high_charge": 3},
    "Mn": {"low_charge": 2, "high_charge": 3},
    "Ti": {"low_charge": 4, "high_charge": 3},
}


def _droop_apfu(
    apfu_sum: pd.Series,
    total_apfu: pd.Series,
    n_oxygens: float,
    ideal_cations: float,
) -> pd.Series:
    """Estimate the higher-charge species APFU using Droop (1987).

    Args:
        apfu_sum: Total APFU per analysis (sum of all ions).
        total_apfu: APFU of the element being split.
        n_oxygens: Number of oxygens per formula unit.
        ideal_cations: Ideal cation total for the formula.

    Returns:
        APFU of the higher-charge species.
    """
    S = apfu_sum
    F = 2.0 * n_oxygens * (1.0 - ideal_cations / S)
    high = F.clip(lower=0.0)
    low = (total_apfu - high).clip(lower=0.0)
    return total_apfu - low


def _schumacher_apfu(
    apfu: pd.DataFrame,
    element: str,
    n_oxygens: float,
    ideal_cations: float,
) -> pd.Series:
    """Estimate the higher-charge species APFU using Schumacher (1991).

    Args:
        apfu: APFU DataFrame with ion or oxide column names.
        element: Element symbol to split (e.g. ``"Fe"``).
        n_oxygens: Number of oxygens per formula unit.
        ideal_cations: Ideal cation total for the formula.

    Returns:
        APFU of the higher-charge species.
    """
    apfu_sum = apfu.sum(axis=1)
    norm = ideal_cations / apfu_sum
    cat_norm = apfu.mul(norm, axis=0)

    oxy_per_cation = {}
    for col in apfu.columns:
        ion_info = _parse_ion(col)
        if ion_info is not None:
            _el, chg = ion_info
            oxy_per_cation[col] = chg / 2.0
        elif _is_oxide(col):
            n_o = _oxygens_per(col)
            n_c = _cations_per(col)
            oxy_per_cation[col] = (2.0 * n_o) / n_c / 2.0

    present = [c for c in apfu.columns if c in oxy_per_cation]
    oxy_from_cations = (
        cat_norm[present].mul(pd.Series(oxy_per_cation)[present]).sum(axis=1)
    )

    high_apfu = 2.0 * (n_oxygens - oxy_from_cations)
    high_apfu = high_apfu.clip(lower=0.0)
    high_scaled = high_apfu / norm

    total_col = _detect_col(apfu, element)
    total_apfu = apfu[total_col]

    high = high_scaled.clip(lower=0.0)
    low = (total_apfu - high).clip(lower=0.0)
    return total_apfu - low


def split_valence(
    apfu: pd.DataFrame,
    element: str,
    method: str,
    n_oxygens: float,
    ideal_cations: float,
) -> pd.DataFrame:
    """Split a total-element column into low/high charge APFU.

    Args:
        apfu: APFU DataFrame with ion-named columns from [`to_apfu`][petropandas._calc.to_apfu].
        element: Element to split (``"Fe"``, ``"Mn"``, or ``"Ti"``).
        method: Algorithm — ``"droop"`` (Droop 1987) or ``"schumacher"``
            (Schumacher 1991).
        n_oxygens: Number of oxygens per formula unit.
        ideal_cations: Ideal cation total for the formula.

    Returns:
        DataFrame with the original element column replaced by low-charge
        and high-charge ion columns.

    Raises:
        ValueError: If *element* or *method* is not recognised.
    """
    method = method.lower()
    if element not in VALENCE_PAIRS:
        options = ", ".join(sorted(VALENCE_PAIRS))
        msg = f"Unknown element {element!r} (supported: {options})"
        raise ValueError(msg)
    if method not in _VALID_METHODS:
        options = ", ".join(sorted(_VALID_METHODS))
        msg = f"Unknown method {method!r} (supported: {options})"
        raise ValueError(msg)

    pair = VALENCE_PAIRS[element]
    low_ion = _ion_name(element, pair["low_charge"])
    high_ion = _ion_name(element, pair["high_charge"])
    if low_ion in apfu.columns and high_ion in apfu.columns:
        return apfu.copy()

    total_col = _detect_col(apfu, element)
    total_apfu = apfu[total_col]
    apfu_sum = apfu.sum(axis=1)

    if method == "droop":
        high = _droop_apfu(apfu_sum, total_apfu, n_oxygens, ideal_cations)
    else:
        high = _schumacher_apfu(apfu, element, n_oxygens, ideal_cations)

    low = (total_apfu - high).clip(lower=0.0)
    high = total_apfu - low

    result = apfu.copy()
    result = result.rename(columns={total_col: low_ion})
    result.insert(
        result.columns.get_loc(low_ion) + 1,
        high_ion,
        high,
    )
    return result


def oxidize_moles(df: pd.DataFrame, o_excess: float | pd.Series) -> pd.DataFrame:
    """Split FeO into FeO and Fe2O3 based on excess oxygen (mol%).

    Uses the THERMOCALC convention where all iron starts as Fe2+ and
    excess oxygen (O) oxidizes it via ``2 FeO + O -> Fe2O3``.

    ``o_excess`` is given in **mol%** (mole percent of the total oxide
    composition).  Internally it is converted to absolute moles via
    ``o_moles = o_excess / 100 * total_moles`` before applying:

    * ``Fe3+ = 2 * o_moles``
    * ``Fe2+ = total_FeO - 2 * o_moles`` (clipped to 0)

    If both ``FeO`` and ``Fe2O3`` columns already exist the input is
    returned unchanged (idempotent, same behaviour as
    [`split_valence`][petropandas._calc.split_valence]).

    Args:
        df: Molar-proportions DataFrame containing an ``FeO`` column.
        o_excess: Mole percent of excess oxygen relative to total oxide
            moles.  Scalar or per-row Series.

    Returns:
        DataFrame with ``FeO`` (reduced) and ``Fe2O3`` (new) columns.
    """
    if "FeO" in df.columns and "Fe2O3" in df.columns and (df["Fe2O3"] > 0).any():
        return df.copy()
    if "FeO" not in df.columns:
        return df.copy()

    total_feo = df["FeO"]
    if not isinstance(o_excess, pd.Series):
        o_excess = pd.Series(o_excess, index=df.index)
    total = df.sum(axis=1)
    o_moles = o_excess / 100.0 * total
    fe3 = (2.0 * o_moles).clip(lower=0.0, upper=total_feo)

    result = df.copy()
    result["FeO"] = total_feo - fe3
    result["Fe2O3"] = fe3 / 2.0
    return result


def reduce_moles(df: pd.DataFrame) -> pd.DataFrame:
    """Merge Fe₂O₃ moles into FeO (1 mol Fe₂O₃ → 2 mol FeO).

    The Fe₂O₃ column is always dropped.  If FeO is already present, the
    converted values are **added** to it.

    If no Fe₂O₃ column exists, returns a copy unchanged.

    Args:
        df: Molar-proportions DataFrame.

    Returns:
        Copy with Fe₂O₃ replaced by FeO.
    """
    work = df.copy()
    if "Fe2O3" not in work.columns:
        return work

    feo_from_fe2o3 = work["Fe2O3"] * 2

    if "FeO" in work.columns:
        work["FeO"] = work["FeO"] + feo_from_fe2o3
    else:
        work["FeO"] = feo_from_fe2o3

    work = work.drop(columns=["Fe2O3"])
    return work


# ---------------------------------------------------------------------------
# Bulk-rock calculations
# ---------------------------------------------------------------------------


def alumina_saturation(df: pd.DataFrame) -> pd.DataFrame:
    """Compute alumina saturation indices (A/NK, A/CNK).

    Molar ratios based on bulk oxide wt%.

    Args:
        df: DataFrame with major-oxide wt% columns.

    Returns:
        DataFrame with ``A/NK`` and ``A/CNK`` columns.
    """

    mw_al2o3 = MW("Al2O3")
    mw_nao2 = MW("Na2O")
    mw_k2o = MW("K2O")
    mw_cao = MW("CaO")

    al2o3 = df.get("Al2O3", 0.0) / mw_al2o3
    na2o = df.get("Na2O", 0.0) / mw_nao2
    k2o = df.get("K2O", 0.0) / mw_k2o
    cao = df.get("CaO", 0.0) / mw_cao

    nk = na2o + k2o
    nk_safe = nk.replace(0, 1)
    cnk = cao + nk
    cnk_safe = cnk.replace(0, 1)

    return pd.DataFrame(
        {"A/NK": al2o3 / nk_safe, "A/CNK": al2o3 / cnk_safe},
        index=df.index,
    )


def oxide_ratios(df: pd.DataFrame) -> pd.DataFrame:
    """Compute common bulk-rock oxide ratios.

    Returns a DataFrame with derived ratios including Mg#, FeOT,
    total alkalis, and K/Na.  Only ratios whose required oxides
    are all present are computed; missing ratios become NaN.

    Args:
        df: DataFrame with major-oxide wt% columns.

    Returns:
        DataFrame with ratio columns.
    """
    result = pd.DataFrame(index=df.index)

    feo = df.get("FeO")
    fe2o3 = df.get("Fe2O3")
    mgo = df.get("MgO")
    nao = df.get("Na2O")
    k2o = df.get("K2O")
    sio2 = df.get("SiO2")
    cao = df.get("CaO")
    tio2 = df.get("TiO2")

    # FeOT — total iron as FeO
    if feo is not None and fe2o3 is not None:
        result["FeOT"] = feo + 0.8998 * fe2o3
    elif feo is not None:
        result["FeOT"] = feo

    # Mg# — molar Mg/(Mg+Fe²⁺)
    if mgo is not None and feo is not None:
        mw_mgo = MW("MgO")
        mw_feo = MW("FeO")
        mg_mol = mgo / mw_mgo
        fe_mol = feo / mw_feo
        total = mg_mol + fe_mol
        result["Mg#"] = mg_mol / total.replace(0, 1)

    # Total alkalis
    if nao is not None and k2o is not None:
        result["Na2O+K2O"] = nao + k2o

    # K2O/Na2O
    if k2o is not None and nao is not None:
        result["K2O/Na2O"] = k2o / nao.replace(0, 1)

    # CaO/Na2O
    if cao is not None and nao is not None:
        result["CaO/Na2O"] = cao / nao.replace(0, 1)

    # Pass-through columns
    if sio2 is not None:
        result["SiO2"] = sio2
    if tio2 is not None:
        result["TiO2"] = tio2

    return result


def apatite_correction(df: pd.DataFrame) -> pd.DataFrame:
    """Remove CaO bound in apatite and zero P₂O₅.

    Uses true fluorapatite stoichiometry Ca₅(PO₄)₃F (Ca:P = 5:3).
    Each mole of P₂O₅ consumes 10/3 moles of CaO (≈ 3.333 mol
    CaO per mol P₂O₅).  After subtraction the corrected CaO is
    returned in wt% and P₂O₅ is set to 0.

    Useful before thermodynamic modelling where P-bearing phases
    are absent or inaccurate — leaving P in the system falsely
    binds Ca that should be available for plagioclase, garnet, or
    clinopyroxene.

    Args:
        df: DataFrame with oxide wt% columns.

    Returns:
        Corrected copy with reduced CaO and P₂O₅ = 0.
    """

    work = df.copy()
    if "P2O5" not in work.columns:
        return work

    p2o5 = work["P2O5"]
    p2o5_moles = p2o5 / MW("P2O5")

    cao_consumed = (10.0 / 3.0) * p2o5_moles  # moles of CaO

    if "CaO" in work.columns:
        cao_mw = MW("CaO")
        work["CaO"] = work["CaO"] - cao_consumed * cao_mw

    work["P2O5"] = 0.0
    return work


# ---------------------------------------------------------------------------
# Mineral fractionation — spherical-shell profile integration + mass balance
# ---------------------------------------------------------------------------


def _pchip_slopes(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Fritsch & Carlson (1980) monotone-cubic tangents for PCHIP.

    Args:
        x: Strictly increasing sample positions, shape ``(n,)``.
        y: Sample values, shape ``(n, k)`` — one column per variable.

    Returns:
        Tangent (derivative) estimates, shape ``(n, k)``, matching the
        algorithm behind `scipy.interpolate.PchipInterpolator`.
    """
    n = len(x)
    h = np.diff(x)[:, None]
    d = np.diff(y, axis=0) / h
    m = np.zeros_like(y, dtype=float)

    if n == 2:
        m[:] = d[0]
        return m

    d0, d1 = d[:-1], d[1:]
    h0, h1 = h[:-1], h[1:]
    same_sign = (d0 > 0) == (d1 > 0)
    nonzero = (d0 != 0) & (d1 != 0)
    w1 = 2.0 * h1 + h0
    w2 = h1 + 2.0 * h0
    with np.errstate(divide="ignore", invalid="ignore"):
        interior = (w1 + w2) / (w1 / d0 + w2 / d1)
    m[1:-1] = np.where(same_sign & nonzero, interior, 0.0)

    m[0] = _pchip_end_slope(h[0], h[1], d[0], d[1])
    m[-1] = _pchip_end_slope(h[-1], h[-2], d[-1], d[-2])
    return m


def _pchip_end_slope(
    h0: np.ndarray, h1: np.ndarray, d0: np.ndarray, d1: np.ndarray
) -> np.ndarray:
    """One-sided three-point endpoint tangent with monotonicity correction."""
    m = ((2.0 * h0 + h1) * d0 - h0 * d1) / (h0 + h1)
    wrong_sign = (m > 0) != (d0 > 0)
    m = np.where(wrong_sign, 0.0, m)
    overshoot = ((d0 > 0) != (d1 > 0)) & (np.abs(m) > np.abs(3.0 * d0))
    return np.where(overshoot, 3.0 * d0, m)


def _pchip_eval(
    x: np.ndarray, y: np.ndarray, m: np.ndarray, xi: np.ndarray
) -> np.ndarray:
    """Evaluate the PCHIP cubic Hermite interpolant at *xi*."""
    idx = np.clip(np.searchsorted(x, xi, side="right") - 1, 0, len(x) - 2)
    h = (x[idx + 1] - x[idx])[:, None]
    t = ((xi - x[idx]) / h[:, 0])[:, None]
    t2 = t * t
    t3 = t2 * t
    h00 = 2.0 * t3 - 3.0 * t2 + 1.0
    h10 = t3 - 2.0 * t2 + t
    h01 = -2.0 * t3 + 3.0 * t2
    h11 = t3 - t2
    return h00 * y[idx] + h10 * h * m[idx] + h01 * y[idx + 1] + h11 * h * m[idx + 1]


def _resample_profile(
    x: np.ndarray, y: pd.DataFrame, n_grid: int
) -> tuple[np.ndarray, pd.DataFrame]:
    """PCHIP-resample *y* onto `n_grid` evenly spaced points over [0, 1].

    Args:
        x: Position values for each row of *y*, already ordered core (first)
            to rim (last). Only relative ordering/spacing matters — absolute
            units cancel out once normalised to [0, 1].
        y: DataFrame of values to resample (one column per oxide).
        n_grid: Number of evenly spaced grid points.

    Returns:
        ``(xi, resampled)`` — the ``[0, 1]`` grid and a DataFrame of
        resampled values with the same columns as *y*.
    """
    x = np.asarray(x, dtype=float)
    x_norm = (x - x[0]) / (x[-1] - x[0])
    xi = np.linspace(0.0, 1.0, n_grid)
    y_arr = y.to_numpy(dtype=float)
    m = _pchip_slopes(x_norm, y_arr)
    resampled = _pchip_eval(x_norm, y_arr, m, xi)
    return xi, pd.DataFrame(resampled, columns=y.columns)


def _integrate_spherical_shells(xi: np.ndarray, resampled: pd.DataFrame) -> pd.Series:
    """Volume-weighted (spherical-shell) trapezoidal integration.

    Args:
        xi: Evenly spaced radial positions in ``[0, 1]``, core (0) to rim (1).
        resampled: Values at each `xi`, one column per oxide.

    Returns:
        Series of volume-integrated values, one per column of *resampled*.
    """
    r3 = xi**3
    r3_diff = np.diff(r3)
    r3_total = r3[-1] - r3[0]
    values = resampled.to_numpy()
    midpoints = (values[:-1] + values[1:]) / 2.0
    weighted = (midpoints * r3_diff[:, None]).sum(axis=0) / r3_total
    return pd.Series(weighted, index=resampled.columns)


def _positions_from_index(segment: pd.DataFrame) -> np.ndarray:
    """Monotonically increasing relative position from a segment's index.

    Built from the cumulative *absolute* spacing between consecutive rows
    in the segment's current row order, rather than the raw index values
    directly — this stays correct even when the segment's rows have been
    reordered (e.g. reversed to turn a rim-to-core traverse into
    core-to-rim), which leaves each row's original index label attached to
    it and would otherwise make the index descend within the reordered
    segment.
    """
    raw = segment.index.to_numpy(dtype=float)
    steps = np.abs(np.diff(raw))
    return np.concatenate(([0.0], np.cumsum(steps)))


_PROFILE_ORDERS = {"core-to-rim", "rim-to-core", "rim-core-rim"}


def integrate_radial_profile(
    profile: pd.DataFrame, *, order: str = "core-to-rim", n_grid: int = 200
) -> pd.Series:
    """Volume-weighted average composition across a spherical grain profile.

    Interpolates a (possibly unevenly stepped) radial EPMA profile onto an
    evenly spaced grid with a monotone cubic (PCHIP) spline, then integrates
    across concentric spherical shells (volume ∝ r³) to get the single
    composition equivalent to the whole grain.

    Args:
        profile: DataFrame of oxide wt% analyses along one radial traverse,
            indexed by relative position along the traverse (any monotonic
            numeric coordinate — actual distance, point number, whatever the
            index represents; only relative ordering/spacing matters).
        order: Orientation of *profile*'s rows — ``"core-to-rim"`` (first row
            is the core), ``"rim-to-core"`` (first row is the rim, reversed
            before integrating), or ``"rim-core-rim"`` (a full traverse
            through the grain; split at the midpoint row into two
            core-to-rim halves, each integrated independently, then
            averaged).
        n_grid: Number of evenly spaced grid points used for the spline
            resampling before integration.

    Returns:
        Series of volume-integrated oxide wt% values (one per oxide column
        in *profile*), representing the single volume-averaged composition
        of the whole grain.

    Raises:
        ValueError: If *order* is not one of the supported values.
    """
    if order not in _PROFILE_ORDERS:
        msg = f"order must be one of {sorted(_PROFILE_ORDERS)}, got {order!r}"
        raise ValueError(msg)

    cols = _oxide_cols(profile)

    def _core_to_rim(segment: pd.DataFrame) -> pd.Series:
        x = _positions_from_index(segment)
        xi, resampled = _resample_profile(x, segment[cols], n_grid)
        return _integrate_spherical_shells(xi, resampled)

    if order == "core-to-rim":
        return _core_to_rim(profile)
    if order == "rim-to-core":
        return _core_to_rim(profile.iloc[::-1])

    # rim-core-rim: split at the midpoint into two core-to-rim halves
    mid = len(profile) // 2
    first = profile.iloc[: mid + 1].iloc[::-1]
    second = profile.iloc[mid:]
    return (_core_to_rim(first) + _core_to_rim(second)) / 2.0


def fractionate(
    bulk: pd.DataFrame,
    mineral_wt: pd.Series,
    fraction: pd.Series,
    *,
    ideal_cations: float | None = None,
) -> pd.DataFrame:
    """Subtract a molar fraction of a mineral composition from a bulk composition.

    Both *bulk* and *mineral_wt* are converted to moles of cations per oxide
    (`cation_moles`), which puts every oxide component on a single-cation
    basis (e.g. Al₂O₃ counts as 2 mol of cation-equivalent) — this makes
    *ideal_cations* (a mineral's total cations per formula unit) an exact,
    dimensionally consistent scaling factor.

    Args:
        bulk: Bulk-rock oxide wt%, one or more rows.
        mineral_wt: A single integrated mineral composition, oxide wt%
            (e.g. from `integrate_radial_profile`).
        fraction: Molar fraction of mineral to remove from each row of
            *bulk*. Interpreted directly as an oxide-mole (cation-mole)
            fraction when *ideal_cations* is None; otherwise interpreted as
            a fraction of mineral formula units, scaled via *ideal_cations*
            to the same cation-mole basis (`ideal_cations * fraction / N_bulk`).
        ideal_cations: The mineral's cations per formula unit (e.g.
            `Grt.ideal_cations`). None (default) treats *fraction* as a
            plain system-oxide (cation-mole) fraction with no scaling.

    Returns:
        New bulk-rock oxide wt% DataFrame, same index/columns as *bulk*,
        each row renormalised to that row's original oxide total.
    """
    cols = _oxide_cols(bulk)
    bulk_total = bulk[cols].sum(axis=1)

    mineral_row = mineral_wt.reindex(cols, fill_value=0.0).to_frame().T

    n_bulk = cation_moles(bulk[cols])
    n_gnt = cation_moles(mineral_row).iloc[0]

    n_bulk_total = n_bulk.sum(axis=1)
    n_gnt_total = n_gnt.sum()

    x_bulk = n_bulk.div(n_bulk_total, axis=0)
    x_gnt = n_gnt / n_gnt_total

    f = fraction if ideal_cations is None else ideal_cations * fraction / n_bulk_total

    gnt_contribution = pd.DataFrame({c: f * x_gnt[c] for c in cols}, index=x_bulk.index)
    x_eff = (x_bulk - gnt_contribution).div(1.0 - f, axis=0).clip(lower=0.0)

    cations_per = pd.Series({c: _cations_per(c) for c in cols}, dtype=float)
    mass_eff = x_eff.div(cations_per).mul(molecular_weights(cols))

    return normalize(mass_eff, to=bulk_total)


# ---------------------------------------------------------------------------
# CIPW norm (GCDkit port)
#
# Port of GCDkit/inst/Norms/CIPW.r and CIPWhb.r.  Molecular weights use
# petropandas's periodictable-based MW() rather than GCDkit's own atomic
# weight table so the rest of the package stays consistent.
# ---------------------------------------------------------------------------

# Columns required by CIPW norm row functions.
# fmt: off
_CIPW_INPUTS: list[str] = [
    "SiO2", "TiO2", "Al2O3", "Fe2O3", "FeO", "MnO", "MgO", "CaO",
    "Na2O", "K2O", "H2O", "CO2", "P2O5", "F", "S",
]
# fmt: on


def _norm_oxide_moles(df: pd.DataFrame) -> pd.DataFrame:
    """Convert bulk wt% to molar proportions for the CIPW mole table."""
    moles = to_moles(df)
    for col in _CIPW_INPUTS:
        if col not in moles.columns:
            moles[col] = 0.0
    return moles


# -- CIPW result column names ------------------------------------------------
# The same names are used as internal computation keys and output columns.

# fmt: off
CIPW_RESULT_NAMES: list[str] = [
    "Q", "C", "Or", "Ab", "An", "Lc", "Ne", "Kp", "Nc", "Ac", "Ns", "Ks",
    "Di", "MgDi", "FeDi", "Wo", "Hy", "En", "Fs", "Ol", "Fo", "Fa", "Dcs",
    "Mt", "Il", "Hm", "Tn", "Pf", "Ru", "Ap", "Fr", "Py", "Cc", "Sp",
    "MgSp", "FeSp", "Total",
]
# fmt: on

# fmt: off
CIPWHB_RESULT_NAMES: list[str] = [
    "Q", "C", "Or", "Ab", "An", "Lc", "Ne", "Kp", "Nc", "Ac", "Ns", "Ks",
    "Di", "MgDi", "FeDi", "Wo", "Hy", "En", "Fs", "Ol", "Fo", "Fa", "Dcs",
    "Mt", "Il", "Hm", "Tn", "Pf", "Ru", "Ap", "Fr", "Py", "Cc", "Sp",
    "MgSp", "FeSp", "Bi", "MgBi", "FeBi", "Hbl", "Act", "MgAct", "FeAct",
    "Ed", "MgEd", "FeEd", "Ri", "Total",
]
# fmt: on

# -- Normative-mineral molecular weights (derived from petropandas MW()) -----
# Composed from oxide MWs so the entire norm stays consistent with
# petropandas's periodictable-based atomic weights.

_NORM_MW: dict[str, float] = {}

# CIPW minerals
_NORM_MW["Q"] = MW("SiO2")
_NORM_MW["C"] = MW("Al2O3")
_NORM_MW["Or"] = MW("K2O") + MW("Al2O3") + 6 * MW("SiO2")
_NORM_MW["Ab"] = MW("Na2O") + MW("Al2O3") + 6 * MW("SiO2")
_NORM_MW["An"] = MW("CaO") + MW("Al2O3") + 2 * MW("SiO2")
_NORM_MW["Lc"] = MW("K2O") + MW("Al2O3") + 4 * MW("SiO2")
_NORM_MW["Ne"] = MW("Na2O") + MW("Al2O3") + 4 * MW("SiO2")
_NORM_MW["Kp"] = MW("K2O") + MW("Al2O3") + 2 * MW("SiO2")
_NORM_MW["Nc"] = MW("Na2O") + MW("CO2")
_NORM_MW["Ac"] = MW("Na2O") + MW("Fe2O3") + 4 * MW("SiO2")
_NORM_MW["Ns"] = MW("Na2O") + MW("SiO2")
_NORM_MW["Ks"] = MW("K2O") + MW("SiO2")
# Di, Hy, Ol are composites — weight = 1 (placeholder), actual w from sub-parts
_NORM_MW["Di"] = 1
_NORM_MW["MgDi"] = MW("CaO") + MW("MgO") + 2 * MW("SiO2")
_NORM_MW["FeDi"] = MW("CaO") + MW("FeO") + 2 * MW("SiO2")
_NORM_MW["Wo"] = MW("CaO") + MW("SiO2")
_NORM_MW["Hy"] = 1
_NORM_MW["En"] = MW("MgO") + MW("SiO2")
_NORM_MW["Fs"] = MW("FeO") + MW("SiO2")
_NORM_MW["Ol"] = 1
_NORM_MW["Fo"] = 2 * MW("MgO") + MW("SiO2")
_NORM_MW["Fa"] = 2 * MW("FeO") + MW("SiO2")
_NORM_MW["Dcs"] = MW("CaO") + 2 * MW("SiO2")
_NORM_MW["Mt"] = MW("FeO") + MW("Fe2O3")
_NORM_MW["Il"] = MW("FeO") + MW("TiO2")
_NORM_MW["Hm"] = MW("Fe2O3")
_NORM_MW["Tn"] = MW("CaO") + MW("TiO2") + MW("SiO2")
_NORM_MW["Pf"] = MW("TiO2")
_NORM_MW["Ru"] = MW("TiO2")
_NORM_MW["Ap"] = 2 / 3 * MW("Ca5(PO4)3F")
_NORM_MW["Fr"] = MW("CaF2")
_NORM_MW["Py"] = MW("FeS2")
_NORM_MW["Cc"] = MW("CaO") + MW("CO2")
# Sp is composite
_NORM_MW["Sp"] = 1
_NORM_MW["MgSp"] = MW("MgO") + MW("Al2O3")
_NORM_MW["FeSp"] = MW("FeO") + MW("Al2O3")

# CIPWhb-only minerals
_NORM_MW["Bi"] = 1
_NORM_MW["MgBi"] = MW("K2O") + 6 * MW("MgO") + MW("Al2O3") + 6 * MW("SiO2")
_NORM_MW["FeBi"] = MW("K2O") + 6 * MW("FeO") + MW("Al2O3") + 6 * MW("SiO2")
_NORM_MW["Hbl"] = 1
_NORM_MW["Act"] = 1
_NORM_MW["MgAct"] = 2 * MW("CaO") + 5 * MW("MgO") + 8 * MW("SiO2")
_NORM_MW["FeAct"] = 2 * MW("CaO") + 5 * MW("FeO") + 8 * MW("SiO2")
_NORM_MW["Ed"] = 1
_NORM_MW["MgEd"] = (
    4 * MW("CaO") + 10 * MW("MgO") + MW("Na2O") + MW("Al2O3") + 14 * MW("SiO2")
)
_NORM_MW["FeEd"] = (
    4 * MW("CaO") + 10 * MW("FeO") + MW("Na2O") + MW("Al2O3") + 14 * MW("SiO2")
)
_NORM_MW["Ri"] = MW("Na2O") + MW("Fe2O3") + 3 * MW("FeO") + 8 * MW("SiO2")


# -- CIPW norm row -----------------------------------------------------------


def _cipw_final(y: dict[str, float], normsum: bool) -> dict[str, float]:
    """Finalize CIPW: compute sub-mineral splits, convert to wt%, normalize."""
    y["En"] = y["mgr"] * y["Hy"]
    y["Fs"] = y["fer"] * y["Hy"]
    y["Fo"] = y["mgr"] * y["Ol"]
    y["Fa"] = y["fer"] * y["Ol"]
    y["MgDi"] = y["mgr"] * y["Di"]
    y["FeDi"] = y["fer"] * y["Di"]

    cipw_keys = CIPW_RESULT_NAMES[:-1]
    w = {name: y[name] * _NORM_MW[name] for name in cipw_keys}
    w["Di"] = w["MgDi"] + w["FeDi"]
    w["Hy"] = w["En"] + w["Fs"]
    w["Ol"] = w["Fo"] + w["Fa"]
    w["Sp"] = w["MgSp"] + w["FeSp"]

    excluded = {"MgDi", "FeDi", "En", "Fs", "Fo", "Fa", "MgSp", "FeSp"}
    total = sum(v for k, v in w.items() if k not in excluded)

    if normsum:
        w = {k: v * 100 / total for k, v in w.items()}
        total = sum(v for k, v in w.items() if k not in excluded)

    result = dict(w)
    result["Total"] = total
    return result


def _cipw_common_allocations(
    ox: dict[str, float], result_names: list[str], cancrinite: bool
) -> tuple[dict[str, float], dict[str, float]]:
    """Run the CIPW allocation steps shared by the standard and hb norms.

    Both `CIPW.r` and `CIPWhb.r` assign apatite, fluorite, pyrite,
    (optional) cancrinite, calcite, ilmenite, orthoclase, and albite
    identically before diverging into their distinct mafic-mineral
    cascades — this covers that shared prefix.

    Args:
        ox: One row of molar oxide proportions (see `_cipw_norm_row`).
        result_names: `CIPW_RESULT_NAMES` or `CIPWHB_RESULT_NAMES`, used to
            pre-populate the result dict with the variant's own keys.
        cancrinite: If True, form cancrinite (Nc) from Na2O + CO2.

    Returns:
        Tuple of the partially-filled `y` result dict and a `remaining`
        dict of the oxide moles (`si`, `ti`, `al`, `fe3`, `fe2`, `mg`,
        `ca`, `na`) still needed by the caller's divergent continuation.
    """
    si = ox["SiO2"]
    ti = ox["TiO2"]
    al = ox["Al2O3"]
    fe3 = ox["Fe2O3"]
    fe2 = ox["FeO"]
    mn = ox["MnO"]
    mg = ox["MgO"]
    ca = ox["CaO"]
    na = ox["Na2O"]
    k = ox["K2O"]
    co2 = ox["CO2"]
    p = ox["P2O5"]
    fl = ox["F"]
    s = ox["S"]
    fe2 = fe2 + mn

    y = dict.fromkeys(result_names + ["mgr", "fer", "femg"], 0.0)

    if ca >= 10 / 3 * p:
        y["Ap"] = p
        ca = ca - y["Ap"] * 10 / 3
    else:
        y["Ap"] = 3 / 10 * ca
        p = p - y["Ap"]
        ca = 0

    if fl >= 2 / 3 * y["Ap"] and not math.isnan(fl):
        fl = fl - 2 / 3 * y["Ap"]
    else:
        fl = 0

    if ca >= 0.5 * fl:
        y["Fr"] = 0.5 * fl
        ca = ca - y["Fr"]
    else:
        y["Fr"] = ca
        fl = fl - 2 * y["Fr"]
        ca = 0

    if not math.isnan(s):
        if fe2 >= 0.5 * s:
            y["Py"] = 0.5 * s
            fe2 = fe2 - y["Py"]
        else:
            y["Py"] = fe2
            s = s - 2 * y["Py"]
            fe2 = 0

    if cancrinite:
        y["Nc"] = co2
        na = na - y["Nc"]

    if not math.isnan(co2):
        if ca >= co2:
            y["Cc"] = co2
            ca = ca - y["Cc"]
            co2 = 0
        else:
            y["Cc"] = ca
            co2 = co2 - y["Cc"]
            ca = 0

    if fe2 >= ti:
        y["Il"] = ti
        fe2 = fe2 - y["Il"]
        ti = 0
    else:
        y["Il"] = fe2
        ti = ti - y["Il"]
        fe2 = 0

    if al >= k:
        y["Or"] = k
        al = al - y["Or"]
        si = si - 6 * y["Or"]
        k = 0
    else:
        y["Or"] = al
        k = k - y["Or"]
        si = si - 6 * y["Or"]
        al = 0
        y["Ks"] = k
        si = si - y["Ks"]
        k = 0

    if al >= na:
        y["Ab"] = na
        al = al - y["Ab"]
        si = si - 6 * y["Ab"]
        na = 0
    else:
        y["Ab"] = al
        na = na - y["Ab"]
        si = si - 6 * y["Ab"]
        al = 0

    remaining = {
        "si": si, "ti": ti, "al": al, "fe3": fe3,
        "fe2": fe2, "mg": mg, "ca": ca, "na": na,
    }  # fmt: skip
    return y, remaining


def _cipw_norm_row(
    ox: dict[str, float],
    normsum: bool,
    cancrinite: bool,
    spinel: bool,
) -> dict[str, float]:
    """Compute one row of the standard CIPW norm from molar proportions."""
    y, r = _cipw_common_allocations(ox, CIPW_RESULT_NAMES, cancrinite)
    si, ti, al = r["si"], r["ti"], r["al"]
    fe3, fe2, mg, ca, na = r["fe3"], r["fe2"], r["mg"], r["ca"], r["na"]

    if na >= fe3:
        y["Ac"] = fe3
        na = na - y["Ac"]
        fe3 = 0
        y["Ns"] = na
        si = si - 4 * y["Ac"] - y["Ns"]
    else:
        y["Ac"] = na
        fe3 = fe3 - y["Ac"]
        na = 0
        si = si - 4 * y["Ac"]

    if al >= ca:
        y["An"] = ca
        al = al - y["An"]
        ca = 0
        si = si - 2 * y["An"]
        y["C"] = al
        al = 0
    else:
        y["An"] = al
        ca = ca - y["An"]
        si = si - 2 * y["An"]
        al = 0

    if ca >= ti:
        y["Tn"] = ti
        ca = ca - y["Tn"]
        si = si - y["Tn"]
        ti = 0
    else:
        y["Tn"] = ca
        ti = ti - y["Tn"]
        ca = 0
        y["Ru"] = ti
        si = si - y["Tn"]
        ti = 0

    if fe3 >= fe2:
        y["Mt"] = fe2
        fe3 = fe3 - y["Mt"]
        fe2 = 0
        y["Hm"] = fe3
        fe3 = 0
    else:
        y["Mt"] = fe3
        fe2 = fe2 - y["Mt"]
        fe3 = 0

    y["fer"] = fe2 / (fe2 + mg)
    y["mgr"] = mg / (fe2 + mg)
    y["femg"] = fe2 + mg

    if spinel and si < 45 and y["femg"] <= y["C"]:
        y["MgSp"] = y["mgr"] * y["femg"]
        y["FeSp"] = y["fer"] * y["femg"]
        y["C"] = y["C"] - y["MgSp"] - y["FeSp"]

        y["MgSp"] = y["mgr"] * y["C"]
        y["FeSp"] = y["fer"] * y["C"]
        y["C"] = 0
        y["femg"] = y["femg"] - y["MgSp"] - y["FeSp"]

    if ca >= y["femg"]:
        y["Di"] = y["femg"]
        ca = ca - y["femg"]
        y["Wo"] = ca
        si = si - 2 * y["Di"] - y["Wo"]
        ca = 0
    else:
        y["Di"] = ca
        y["femg"] = y["femg"] - ca
        y["Hy"] = y["femg"]
        si = si - 2 * y["Di"] - y["Hy"]

    if si >= 0:
        y["Q"] = si
        return _cipw_final(y, normsum)
    else:
        y["Q"] = 0
        d = abs(si)

    if d <= y["Hy"] / 2:
        y["Ol"] = d
        y["Hy"] = y["Hy"] - 2 * d
        return _cipw_final(y, normsum)
    else:
        y["Ol"] = y["Hy"] / 2
        d = d - y["Hy"] / 2
        y["Hy"] = 0

    if d <= y["Tn"]:
        y["Tn"] = y["Tn"] - d
        y["Pf"] = d
        return _cipw_final(y, normsum)
    else:
        y["Pf"] = y["Tn"]
        d = d - y["Tn"]
        y["Tn"] = 0

    if d <= 4 * y["Ab"]:
        y["Ne"] = d / 4
        y["Ab"] = y["Ab"] - d / 4
        return _cipw_final(y, normsum)
    else:
        y["Ne"] = y["Ab"]
        d = d - 4 * y["Ab"]
        y["Ab"] = 0

    if d <= 2 * y["Or"]:
        y["Lc"] = d / 2
        y["Or"] = y["Or"] - d / 2
        return _cipw_final(y, normsum)
    else:
        y["Lc"] = y["Or"]
        d = d - 2 * y["Or"]
        y["Or"] = 0

    if d < y["Wo"] / 2:
        y["Dcs"] = d
        y["Wo"] = y["Wo"] - 2 * d
        return _cipw_final(y, normsum)
    else:
        y["Dcs"] = y["Wo"] / 2
        d = d - y["Wo"] / 2
        y["Wo"] = 0

    if d <= y["Di"]:
        y["Dcs"] = y["Dcs"] + d / 2
        y["Ol"] = y["Ol"] + d / 2
        y["Di"] = y["Di"] - d
        d = 0
        y["Kp"] = 0
        return _cipw_final(y, normsum)
    else:
        y["Dcs"] = y["Dcs"] + y["Di"] / 2
        y["Ol"] = y["Ol"] + y["Di"] / 2
        d = d - y["Di"]
        y["Di"] = 0

    y["Kp"] = d / 2
    y["Lc"] = y["Lc"] - d / 2
    return _cipw_final(y, normsum)


# -- CIPWhb norm row ---------------------------------------------------------


def _cipwhb_final(y: dict[str, float], normsum: bool) -> dict[str, float]:
    """Finalize CIPWhb: compute sub-mineral splits, convert to wt%, normalize.

    The sub-mineral decomposition (En/Fs/Fo/Fa/MgDi/FeDi) is always zero
    here because CIPWhb tracks mafics through Act/Ed/Bi, but we compute
    them anyway for structural fidelity to GCDkit's CIPWhb.r.
    """
    y["En"] = y["mgr"] * y["Hy"]
    y["Fs"] = y["fer"] * y["Hy"]
    y["Fo"] = y["mgr"] * y["Ol"]
    y["Fa"] = y["fer"] * y["Ol"]
    y["MgDi"] = y["mgr"] * y["Di"]
    y["FeDi"] = y["fer"] * y["Di"]

    cipwhb_keys = CIPWHB_RESULT_NAMES[:-1]
    w = {name: y[name] * _NORM_MW[name] for name in cipwhb_keys}
    w["Di"] = w["MgDi"] + w["FeDi"]
    w["Hy"] = w["En"] + w["Fs"]
    w["Ol"] = w["Fo"] + w["Fa"]
    w["Sp"] = w["MgSp"] + w["FeSp"]
    w["Bi"] = w["MgBi"] + w["FeBi"]
    w["Act"] = w["MgAct"] + w["FeAct"]
    w["Ed"] = w["MgEd"] + w["FeEd"]
    w["Hbl"] = w["Act"] + w["Ed"] + w["Ri"]

    excluded = {"Di", "Hy", "Ol", "Sp", "Bi", "Hbl", "Act", "Ed"}
    total = sum(v for k, v in w.items() if k not in excluded)

    if normsum:
        w = {k: v * 100 / total for k, v in w.items()}
        total = sum(v for k, v in w.items() if k not in excluded)

    result = dict(w)
    result["Total"] = total
    return result


def _cipwhb_norm_row(
    ox: dict[str, float],
    normsum: bool,
    cancrinite: bool,
    spinel: bool,
) -> dict[str, float]:
    """Compute one row of the CIPWhb norm from molar proportions."""
    y, r = _cipw_common_allocations(ox, CIPWHB_RESULT_NAMES, cancrinite)
    si, al = r["si"], r["al"]
    fe3, fe2, mg, ca, na = r["fe3"], r["fe2"], r["mg"], r["ca"], r["na"]

    # Ribeckite: Na-Fe3+-Fe2+ NaFe{3+}Si2O6 vs Na(Fe2+3)Si8O22(OH)2
    if fe3 <= fe2 / 3:
        if na <= fe3:
            y["Ri"] = na
            fe3 = fe3 - y["Ri"]
            fe2 = fe2 - 3 * y["Ri"]
            si = si - 8 * y["Ri"]
            na = 0
        else:
            y["Ri"] = fe3
            na = na - y["Ri"]
            fe2 = fe2 - 3 * y["Ri"]
            si = si - 8 * y["Ri"]
            fe3 = 0
    else:
        if na <= fe2 / 3:
            y["Ri"] = na
            fe3 = fe3 - y["Ri"]
            fe2 = fe2 - 3 * y["Ri"]
            si = si - 8 * y["Ri"]
            na = 0
        else:
            y["Ri"] = fe2 / 3
            na = na - y["Ri"]
            fe3 = fe3 - y["Ri"]
            si = si - 8 * y["Ri"]
            fe2 = 0

    y["Ns"] = na
    si = si - y["Ns"]

    if fe3 >= fe2:
        y["Mt"] = fe2
        fe3 = fe3 - y["Mt"]
        fe2 = 0
        y["Hm"] = fe3
        fe3 = 0
    else:
        y["Mt"] = fe3
        fe2 = fe2 - y["Mt"]
        fe3 = 0

    y["fer"] = fe2 / (fe2 + mg)
    y["mgr"] = mg / (fe2 + mg)
    y["femg"] = fe2 + mg

    if spinel and si < 45 and y["femg"] <= y["C"]:
        y["MgSp"] = y["mgr"] * y["femg"]
        y["FeSp"] = y["fer"] * y["femg"]
        y["C"] = y["C"] - y["MgSp"] - y["FeSp"]

        y["MgSp"] = y["mgr"] * y["C"]
        y["FeSp"] = y["fer"] * y["C"]
        y["C"] = 0
        y["femg"] = y["femg"] - y["MgSp"] - y["FeSp"]

    if al >= ca:
        y["An"] = ca
        al = al - y["An"]
        ca = 0
        si = si - 2 * y["An"]
        y["C"] = al
        al = 0
    else:
        y["An"] = al
        ca = ca - y["An"]
        si = si - 2 * y["An"]
        al = 0

    # Biotite: K(Mg,Fe)3(AlSi3)O10(OH)2
    if y["femg"] <= 6 * y["Or"]:
        y["MgBi"] = 1 / 6 * y["mgr"] * y["femg"]
        y["FeBi"] = 1 / 6 * y["fer"] * y["femg"]
        y["Or"] = y["Or"] - y["MgBi"] - y["FeBi"]
        y["femg"] = 0
    else:
        y["MgBi"] = y["mgr"] * y["Or"]
        y["FeBi"] = y["fer"] * y["Or"]
        y["femg"] = y["femg"] - 6 * (y["FeBi"] + y["MgBi"])
        y["Or"] = 0

    # Actinolite: Ca2(Mg,Fe)5Si8O22(OH)2
    if y["femg"] <= 5 / 2 * ca:
        y["MgAct"] = 1 / 5 * y["mgr"] * y["femg"]
        y["FeAct"] = 1 / 5 * y["fer"] * y["femg"]
        ca = ca - 2 * (y["MgAct"] + y["FeAct"])
        y["femg"] = 0
        y["Wo"] = ca
        si = si - 8 * (y["FeAct"] + y["MgAct"]) - y["Wo"]
        ca = 0
    else:
        y["MgAct"] = 0.5 * y["mgr"] * ca
        y["FeAct"] = 0.5 * y["fer"] * ca
        y["femg"] = y["femg"] - 5 * (y["FeAct"] + y["MgAct"])
        ca = 0
        y["En"] = y["mgr"] * y["femg"]
        y["Fs"] = y["fer"] * y["femg"]
        si = si - 8 * (y["MgAct"] + y["FeAct"]) - y["En"] - y["Fs"]

    if si >= 0:
        y["Q"] = si
        return _cipwhb_final(y, normsum)
    else:
        y["Q"] = 0
        d = abs(si)

    # NOTE: upstream R source reads `if (ab >= d / 8)` — bare `ab` is a
    # typo; fixed to y["Ab"] here.
    if y["MgAct"] + y["FeAct"] >= 2 * y["Ab"]:
        if y["Ab"] >= d / 8:
            y["MgEd"] = y["mgr"] * d / 8
            y["FeEd"] = y["fer"] * d / 8
            y["MgAct"] = y["MgAct"] - 2 * y["MgEd"]
            y["FeAct"] = y["FeAct"] - 2 * y["FeEd"]
            y["Ab"] = y["Ab"] - (y["MgEd"] + y["FeEd"])
            return _cipwhb_final(y, normsum)
        else:
            y["MgEd"] = y["mgr"] * y["Ab"]
            y["FeEd"] = y["fer"] * y["Ab"]
            y["MgAct"] = y["MgAct"] - 2 * y["MgEd"]
            y["FeAct"] = y["FeAct"] - 2 * y["FeEd"]
            d = d - 8 * (y["MgEd"] + y["FeEd"])
            y["Ab"] = 0
    else:
        if y["MgAct"] + y["FeAct"] >= d / 4:
            y["MgEd"] = y["mgr"] * d / 8
            y["FeEd"] = y["fer"] * d / 8
            y["MgAct"] = y["MgAct"] - 2 * y["MgEd"]
            y["FeAct"] = y["FeAct"] - 2 * y["FeEd"]
            y["Ab"] = y["Ab"] - (y["MgEd"] + y["FeEd"])
            return _cipwhb_final(y, normsum)
        else:
            y["MgEd"] = 0.5 * y["MgAct"]
            y["FeEd"] = 0.5 * y["FeAct"]
            y["Ab"] = y["Ab"] - (y["MgEd"] + y["FeEd"])
            d = d - 8 * (y["MgEd"] + y["FeEd"])
            y["MgAct"] = 0
            y["FeAct"] = 0

    if d <= 0.5 * (y["En"] + y["Fs"]):
        y["Fo"] = y["mgr"] * d
        y["Fa"] = y["fer"] * d
        y["En"] = y["En"] - 2 * y["Fo"]
        y["Fs"] = y["Fs"] - 2 * y["Fa"]
        return _cipwhb_final(y, normsum)
    else:
        y["Fo"] = 0.5 * y["En"]
        y["Fa"] = 0.5 * y["Fs"]
        d = d - 0.5 * (y["En"] + y["Fs"])
        y["En"] = 0
        y["Fs"] = 0

    if y["Fo"] + y["Fa"] <= 0.5 * y["C"]:
        if (y["Fo"] + y["Fa"]) >= d:
            y["MgSp"] = y["MgSp"] + 2 * y["mgr"] * d
            y["FeSp"] = y["FeSp"] + 2 * y["fer"] * d
            y["C"] = y["C"] - 2 * d
            y["Fo"] = y["Fo"] - y["mgr"] * d
            y["Fa"] = y["Fa"] - y["fer"] * d
            return _cipwhb_final(y, normsum)
        else:
            y["MgSp"] = y["MgSp"] + 2 * y["Fo"]
            y["FeSp"] = y["FeSp"] + 2 * y["Fa"]
            y["C"] = y["C"] - 2 * (y["Fo"] + y["Fa"])
            d = d - (y["Fo"] + y["Fa"])
            y["Fo"] = 0
            y["Fa"] = 0
    else:
        if y["C"] >= 2 * d:
            y["MgSp"] = y["MgSp"] + 2 * y["mgr"] * d
            y["FeSp"] = y["FeSp"] + 2 * y["fer"] * d
            y["C"] = y["C"] - 2 * d
            y["Fo"] = y["Fo"] - y["mgr"] * d
            y["Fa"] = y["Fa"] - y["fer"] * d
            return _cipwhb_final(y, normsum)
        else:
            y["MgSp"] = y["MgSp"] + 2 * y["mgr"] * y["C"]
            y["FeSp"] = y["FeSp"] + 2 * y["fer"] * y["C"]
            d = d - 0.5 * y["C"]
            y["Fo"] = y["Fo"] - 0.5 * y["mgr"] * y["C"]
            y["Fa"] = y["Fa"] - 0.5 * y["fer"] * y["C"]
            y["C"] = 0

    if d <= 4 * y["Ab"]:
        y["Ne"] = d / 4
        y["Ab"] = y["Ab"] - d / 4
        return _cipwhb_final(y, normsum)
    else:
        y["Ne"] = y["Ab"]
        d = d - 4 * y["Ab"]
        y["Ab"] = 0

    return _cipwhb_final(y, normsum)


# -- Shared runner -----------------------------------------------------------

_CIPW_DROP_COLUMNS = ["En", "Fs", "Fo", "Fa", "MgDi", "FeDi"]
_CIPWHB_DROP_COLUMNS = _CIPW_DROP_COLUMNS + [
    "MgBi",
    "FeBi",
    "Act",
    "FeAct",
    "MgAct",
    "Ed",
    "FeEd",
    "MgEd",
]


def _run_cipw_norm(
    df: pd.DataFrame,
    row_fn,
    result_names: list[str],
    *,
    normsum: bool,
    cancrinite: bool,
    spinel: bool,
    complete_results: bool,
    drop_columns: list[str],
) -> pd.DataFrame:
    """Run a CIPW norm variant row-by-row, returning a DataFrame in wt%."""
    moles = _norm_oxide_moles(df)
    rows: dict = {}
    for name, mole_row in moles.iterrows():
        try:
            rows[name] = row_fn(mole_row.to_dict(), normsum, cancrinite, spinel)
        except Exception:  # noqa: BLE001 — skip unreadable rows, keep processing the rest
            rows[name] = {col: float("nan") for col in result_names}

    results = pd.DataFrame.from_dict(rows, orient="index")[result_names]

    if not complete_results:
        results = results.drop(columns=drop_columns, errors="ignore")
        nrow = len(results)
        zero_counts = (results == 0).sum(axis=0)
        results = results.loc[:, zero_counts != nrow]
        results = results[results["Total"].notna()]

    return results


def cipw_norm(
    df: pd.DataFrame,
    *,
    normsum: bool = False,
    cancrinite: bool = False,
    spinel: bool = False,
    complete_results: bool = False,
) -> pd.DataFrame:
    """Compute the standard CIPW norm (GCDkit-faithful).

    Port of CIPW() from GCDkit/inst/Norms/CIPW.r.  Molecular weights
    use petropandas's periodictable-based MW().

    At minimum requires SiO₂, Al₂O₃, Fe₂O₃, FeO, MgO, CaO, Na₂O,
    K₂O.  Optional: TiO₂, MnO, P₂O₅, H₂O (as F proxy), CO₂, S.
    Missing oxides default to 0.

    Args:
        df: DataFrame with oxide wt% columns.
        normsum: If True, normalize the norm so the mineral sum equals 100.
        cancrinite: If True, form cancrinite (Nc) from Na₂O + CO₂ before
            the calcite step.
        spinel: If True, form spinel (Sp) from corundum + (Mg,Fe)O when
            SiO₂ < 45 (molar).
        complete_results: If True, keep all normative-mineral columns
            including sub-mineral splits (En, Fs, Fo, Fa, MgDi, FeDi)
            and columns that are zero for every sample.

    Returns:
        DataFrame indexed like the input, with normative-mineral columns
        in wt% (Q, Or, Ab, An, Di, Hy, Mt, Il, Ap, …) plus a Total column.
    """
    return _run_cipw_norm(
        df,
        _cipw_norm_row,
        CIPW_RESULT_NAMES,
        normsum=normsum,
        cancrinite=cancrinite,
        spinel=spinel,
        complete_results=complete_results,
        drop_columns=_CIPW_DROP_COLUMNS,
    )


def cipw_norm_hb(
    df: pd.DataFrame,
    *,
    normsum: bool = False,
    cancrinite: bool = False,
    spinel: bool = False,
    complete_results: bool = False,
) -> pd.DataFrame:
    """Compute the CIPW norm with hornblende/biotite recasting (GCDkit).

    Port of CIPWhb() from GCDkit/inst/Norms/CIPWhb.r.  Mafic components
    are recast into biotite (Bi) and hornblende (Hbl) instead of
    diopside/hypersthene/olivine.

    Args:
        df: DataFrame with oxide wt% columns.
        normsum: If True, normalize the norm so the mineral sum equals 100.
        cancrinite: If True, form cancrinite (Nc) from Na₂O + CO₂.
        spinel: If True, form spinel when SiO₂ < 45 (molar).
        complete_results: If True, keep all normative-mineral columns
            including sub-mineral splits and zero-only columns.

    Returns:
        DataFrame indexed like the input, with normative-mineral columns
        in wt% plus a Total column.
    """
    return _run_cipw_norm(
        df,
        _cipwhb_norm_row,
        CIPWHB_RESULT_NAMES,
        normsum=normsum,
        cancrinite=cancrinite,
        spinel=spinel,
        complete_results=complete_results,
        drop_columns=_CIPWHB_DROP_COLUMNS,
    )


# -- Simple CIPW (original, kept for backward compatibility) -----------------


def cipw_norm_simple(df: pd.DataFrame) -> pd.DataFrame:
    """Compute CIPW normative mineralogy — simple version.

    This is the original simplified CIPW implementation kept for backward
    compatibility.  For the GCDkit-faithful norm, use [`cipw_norm`][petropandas._calc.cipw_norm].

    At minimum requires SiO₂, Al₂O₃, Fe₂O₃, FeO, MgO, CaO, Na₂O,
    K₂O.  Optional: TiO₂, MnO, P₂O₅, Cr₂O₃, SO₃.  Missing oxides
    default to 0.

    Args:
        df: DataFrame with oxide wt% columns.

    Returns:
        DataFrame with normative mineral columns in wt%.
    """

    # ---- 1. read wt% and convert to molar proportions -----------------------
    idx = df.index
    zeros = pd.Series(0.0, index=idx)

    ox = {
        "SiO2": df.get("SiO2", zeros),
        "TiO2": df.get("TiO2", zeros),
        "Al2O3": df.get("Al2O3", zeros),
        "Fe2O3": df.get("Fe2O3", zeros),
        "FeO": df.get("FeO", zeros),
        "MgO": df.get("MgO", zeros),
        "CaO": df.get("CaO", zeros),
        "Na2O": df.get("Na2O", zeros),
        "K2O": df.get("K2O", zeros),
        "P2O5": df.get("P2O5", zeros),
        "Cr2O3": df.get("Cr2O3", zeros),
    }

    mol: dict[str, pd.Series] = {}
    for name, vals in ox.items():
        mol[name] = vals / MW(name)

    sio2 = mol["SiO2"]
    al2o3 = mol["Al2O3"]
    fe2o3 = mol["Fe2O3"]
    feo = mol["FeO"]
    mgo = mol["MgO"]
    cao = mol["CaO"]
    nao = mol["Na2O"]
    k2o = mol["K2O"]
    p2o5 = mol["P2O5"]
    cr2o3 = mol["Cr2O3"]

    def z() -> pd.Series:
        return pd.Series(0.0, index=idx)

    # ---- 2. normative minerals (assigned in stoichiometric order) -----------

    # Apatite  — 3CaO·P₂O₅ (simplified)
    ap = p2o5.copy()
    cao = cao - 3 * ap

    # Ilmenite  FeO·TiO₂
    il = mol["TiO2"].copy()
    feo = feo - il

    # Magnetite  FeO·Fe₂O₃
    mt = fe2o3.copy()
    feo = feo - mt
    fe2o3 = z()

    # Chromite  FeO·Cr₂O₃
    cr = cr2o3.copy()
    feo = feo - cr

    # Orthoclase  K₂O·Al₂O₃·6SiO₂
    or_ = k2o.copy()
    al2o3 = al2o3 - or_
    sio2 = sio2 - 6 * or_
    k2o = z()

    # Albite  Na₂O·Al₂O₃·6SiO₂
    ab = nao.copy()
    al2o3 = al2o3 - ab
    sio2 = sio2 - 6 * ab
    nao = z()

    # Anorthite  CaO·Al₂O₃·2SiO₂
    an = al2o3.clip(lower=0)
    an = an.clip(upper=cao)
    al2o3 = al2o3 - an
    sio2 = sio2 - 2 * an
    cao = cao - an

    # Corundum  Al₂O₃ (excess aluminium)
    c = al2o3.clip(lower=0)

    # Diopside  CaO·MgO·2SiO₂ = CaMgSi₂O₆
    di = cao.clip(lower=0).clip(upper=mgo.clip(lower=0))
    cao = cao - di
    mgo = mgo - di
    sio2 = sio2 - 2 * di

    # Hypersthene  (Mg,Fe)O·SiO₂
    hy_mg = mgo.clip(lower=0)
    hy_fe = feo.clip(lower=0)
    hy_total = hy_mg + hy_fe
    hy_total = hy_total.clip(upper=sio2.clip(lower=0))
    scale = hy_total / hy_total.replace(0, 1)
    hy_mg = hy_mg * scale
    hy_fe = hy_fe * scale
    sio2 = sio2 - hy_mg - hy_fe
    mgo = mgo - hy_mg
    feo = feo - hy_fe

    # Quartz  SiO₂ (excess silica)
    qz = sio2.clip(lower=0)

    # ---- 3. convert normative moles → wt% -----------------------------------

    def _to_wt(moles: pd.Series, formula: str) -> pd.Series:
        return moles * MW(formula)

    norm_wt: dict[str, pd.Series] = {}
    norm_wt["Ap"] = _to_wt(ap, "Ca3(PO4)2")
    norm_wt["Il"] = _to_wt(il, "FeTiO3")
    norm_wt["Mt"] = _to_wt(mt, "Fe3O4")
    norm_wt["Crn"] = _to_wt(cr, "FeCr2O4")
    norm_wt["Or"] = _to_wt(or_, "K2Al2Si6O16")
    norm_wt["Ab"] = _to_wt(ab, "Na2Al2Si6O16")
    norm_wt["An"] = _to_wt(an, "CaAl2Si2O8")
    norm_wt["C"] = _to_wt(c, "Al2O3")
    norm_wt["Di"] = _to_wt(di, "CaMgSi2O6")
    norm_wt["Hy"] = hy_mg * MW("MgSiO3") + hy_fe * MW("FeSiO3")
    norm_wt["Q"] = _to_wt(qz, "SiO2")

    result = pd.DataFrame(norm_wt, index=idx)

    # drop zero-only columns
    result = result.loc[:, (result != 0).any(axis=0)]

    return result
