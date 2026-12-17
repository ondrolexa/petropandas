"""Pure calculation functions for EMPA oxide wt% data."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping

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
# Shared helpers for formulas and end-members
# ---------------------------------------------------------------------------


def ion(df: pd.DataFrame, name: str) -> pd.Series:
    """Column *name* of an APFU frame, or zeros when the ion is absent."""
    return df[name] if name in df.columns else pd.Series(0.0, index=df.index)


def iron(df: pd.DataFrame, mode: str = "total") -> pd.Series:
    """Iron of an APFU frame: ``"total"`` is Fe2+ plus Fe3+, ``"fe2"`` only Fe2+."""
    if mode not in ("total", "fe2"):
        msg = f"iron mode must be 'total' or 'fe2', not {mode!r}"
        raise ValueError(msg)
    fe2 = ion(df, "Fe{2+}")
    return fe2 + ion(df, "Fe{3+}") if mode == "total" else fe2


def normalize_end_members(
    parts: dict[str, pd.Series], total: pd.Series, index: pd.Index
) -> pd.DataFrame:
    """End-member percentages ``part / total * 100`` (0 where the total is 0)."""
    safe = total.replace(0, 1)
    out = pd.DataFrame(index=index)
    for name, part in parts.items():
        out[name] = (part / safe * 100).where(total > 0, 0.0)
    return out


def fe3_merged(apfu: pd.DataFrame) -> pd.DataFrame:
    """Copy of *apfu* with Fe3+ added to Fe2+ (all iron as one column ``Fe{2+}``)."""
    out = apfu.copy()
    if "Fe{3+}" in out.columns:
        out["Fe{2+}"] = iron(out, "total")
        out = out.drop(columns="Fe{3+}")
    return out


def fe3_charge_balance(apfu: pd.DataFrame, n_tetrahedral: float = 2.0) -> pd.Series:
    """Fe3+ of a pyroxene by charge balance (Papike et al. 1974, as Putirka 2008 p. 96).

    ``Fe3+ = Al(IV) + Na - Al(VI) - Cr - 2 Ti``, limited to 0 and the total iron;
    ``Al(IV) = n_tetrahedral - Si`` (limited to Al).
    """
    si, al = ion(apfu, "Si{4+}"), ion(apfu, "Al{3+}")
    al_iv = (n_tetrahedral - si).clip(lower=0.0).clip(upper=al)
    al_vi = al - al_iv
    est = (
        al_iv
        + ion(apfu, "Na{+}")
        - al_vi
        - ion(apfu, "Cr{3+}")
        - 2.0 * ion(apfu, "Ti{4+}")
    )
    return est.clip(lower=0.0).clip(upper=iron(apfu, "total"))


_R_CAL = 1.987  # cal/(K mol), Wood and Banno 1973 do not print R (assumption)


def mg_on_m1_exchange(pool1, pool2, mg_total, t_k):
    """Mg on M1 from the ideal two-site Fe-Mg exchange of Wood and Banno (1973, p. 114), ``dG = 7000 - 2.4 T`` cal.

    With ``x`` Mg on M1, ``K = exp(-dG / R T)`` and the sites holding ``pool1`` and ``pool2`` of Mg + Fe2+ in total,
    ``(1 - K) x^2 - (pool1 + Mg + K (pool2 - Mg)) x + pool1 Mg = 0``; the root between 0 and ``min(pool1, Mg)``
    is returned.

    Args:
        pool1: Sites of M1 that Mg and Fe2+ share (formula units).
        pool2: The same for M2.
        mg_total: Mg on both sites (formula units).
        t_k: Temperature in K.

    Returns:
        Mg on M1 in formula units.
    """
    k = np.exp(-(7000.0 - 2.4 * t_k) / (_R_CAL * t_k))
    lin = pool1 + mg_total + k * (pool2 - mg_total)
    disc = np.sqrt(lin**2 - 4.0 * (1.0 - k) * pool1 * mg_total)
    return np.where(
        np.abs(1.0 - k) < 1e-12,
        pool1 * mg_total / lin,
        (lin - disc) / (2.0 * (1.0 - k)),
    )


def holland_blundy_fe3(c: pd.DataFrame, f9: str = "printed") -> pd.DataFrame:
    """Fe3+ of an amphibole by the bracketing scheme of Holland and Blundy (1994), Appendix B, p. 445.

    *c* is the amphibole on 23 oxygens with all iron as FeO (cation sum ``S``). Ten constraints give
    a factor ``f`` by which all cations are renormalised, ``Fe3+ = 46 (1 - f)``:

    - upper bounds (group A, too little Fe3+ otherwise): ``f1 = 16/S``, ``f2 = 8/Si``,
      ``f3 = 15/(S-Na-K)``, ``f4 = 2/Ca``, ``f5 = 1`` (all Fe2+); a value above 1 is set to 1;
    - lower bounds (group B, too much Fe3+ otherwise): ``f6 = 8/(Si+Al)``, ``f7 = 15/(S-K)``,
      ``f8 = 12.9/(S-Na-K-Ca)``, ``f9 = 36/(46 + Al + Si + Ti)``, ``f10 = 1 - Fe_total/46`` (all Fe3+).

    ``f_A`` is the smallest of group A, ``f_B`` the largest of group B and ``f_av = (f_A + f_B)/2``
    (the paper says only "an average value bracketed by f_A and f_B"; the arithmetic mean is assumed).
    If ``f_B > f_A`` the analysis fails the stoichiometry criteria and ``f_av`` is NaN.

    The printed ``f9`` has ``46 + Al + Si + Ti``; the algebra of its constraint (``Fe3+ <= 2 - Al(VI) - Ti``
    after renormalisation) gives ``46 - Al - Si - Ti``. Both are offered, the printed one is the default.

    Args:
        c: Amphibole cations on 23 oxygens (ion-named columns).
        f9: ``"printed"`` or ``"derived"`` form of ``f9``.

    Returns:
        DataFrame with ``f1 .. f10`` (before clipping), ``f_A``, ``f_B``, ``f_av``, ``Fe3``, ``Fe2``
        (apfu on 23 O after renormalisation) and ``consistent``.

    Raises:
        ValueError: If ``f9`` is not recognised.
    """
    if f9 not in ("printed", "derived"):
        msg = "f9 must be 'printed' or 'derived'"
        raise ValueError(msg)

    def col(name: str) -> np.ndarray:
        return ion(c, name).to_numpy(dtype=float)

    si, al, ti = col("Si{4+}"), col("Al{3+}"), col("Ti{4+}")
    na, k, ca = col("Na{+}"), col("K{+}"), col("Ca{2+}")
    fe = col("Fe{2+}") + col("Fe{3+}")
    s = c.sum(axis=1).to_numpy(dtype=float)
    sign = 1.0 if f9 == "printed" else -1.0
    with np.errstate(divide="ignore", invalid="ignore"):
        f = {
            1: 16.0 / s,
            2: 8.0 / si,
            3: 15.0 / (s - na - k),
            4: 2.0 / ca,
            5: np.ones(len(c)),
            6: 8.0 / (si + al),
            7: 15.0 / (s - k),
            8: 12.9 / (s - na - k - ca),
            9: 36.0 / (46.0 + sign * (al + si + ti)),
            10: 1.0 - fe / 46.0,
        }
    upper = np.minimum.reduce([np.minimum(f[i], 1.0) for i in (1, 2, 3, 4, 5)])
    lower = np.maximum.reduce([f[i] for i in (6, 7, 8, 9, 10)])
    ok = lower <= upper
    f_av = np.where(ok, 0.5 * (upper + lower), np.nan)
    fe3 = 46.0 * (1.0 - f_av)
    out = pd.DataFrame({f"f{i}": f[i] for i in range(1, 11)}, index=c.index)
    out["f_A"], out["f_B"], out["f_av"] = upper, lower, f_av
    out["Fe3"] = fe3
    out["Fe2"] = f_av * fe - fe3
    out["consistent"] = ok
    return out


# ---------------------------------------------------------------------------
# Elements — element mass from oxides and element columns
# ---------------------------------------------------------------------------


def oxide_to_element_factor(oxide: str) -> float:
    """Mass of the cation element per unit mass of *oxide* (K2O -> 0.8301)."""
    return _cations_per(oxide) * MW(_element_of(oxide)) / MW(oxide)


def to_elements(
    df: pd.DataFrame, *, is_element: Callable[[str], bool]
) -> tuple[pd.DataFrame, dict[str, dict[str, str]]]:
    """Element wt% of every oxide and element column of a wt% frame.

    Oxides of one element are summed (FeO + Fe2O3 -> Fe). When an element is
    also given as its own column, the oxide-derived value is kept and the
    clash is reported.

    Args:
        df: DataFrame with formula columns in wt%.
        is_element: Predicate for neutral single-element column names.

    Returns:
        ``(elements, dropped)``: the element wt% (columns in order of first
        appearance) and ``{element: {"kept": oxide columns, "dropped": column}}``
        for every clash.
    """
    parts: dict[str, pd.Series] = {}
    sources: dict[str, list[str]] = {}
    for col in _oxide_cols(df):
        el = _element_of(col)
        if not el:
            continue
        val = df[col] * oxide_to_element_factor(col)
        parts[el] = parts[el] + val if el in parts else val
        sources.setdefault(el, []).append(col)
    dropped: dict[str, dict[str, str]] = {}
    for col in _formula_cols(df):
        if col in _oxide_cols(df) or not is_element(col):
            continue
        if col in parts:
            dropped[col] = {"kept": ", ".join(sources[col]), "dropped": col}
        else:
            parts[col] = df[col].copy()
    out = pd.DataFrame(parts, index=df.index)
    return out, dropped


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


def score_signature(
    ions: pd.DataFrame, signature: Mapping[str, tuple[float, float]]
) -> pd.Series:
    """Score how well cation amounts fit a mineral's composition signature.

    Each term is scored 1 inside its range, decaying linearly to 0 over a margin
    of ``max(0.05, 0.1 * high)`` APFU on either side. The score of an analysis is
    that of its worst term.

    Args:
        ions: APFU DataFrame with ion-named columns.
        signature: ``{"Ca{2+}+Na{+}": (low, high)}``; a key is a sum of ion
            columns, missing columns counting as 0.

    Returns:
        Series of scores (0-1), all-NaN if the signature is empty.
    """
    if not signature:
        return pd.Series(np.nan, index=ions.index)
    scores = []
    for term, (low, high) in signature.items():
        cols = [c for c in re.split(r"(?<=\})\+", term) if c in ions.columns]
        value = ions[cols].sum(axis=1)
        margin = max(0.05, 0.1 * high)
        outside = np.maximum(low - value, value - high).clip(lower=0.0)
        scores.append((1.0 - outside / margin).clip(lower=0.0))
    return pd.concat(scores, axis=1).min(axis=1)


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


def _droop_ratio(
    cation_sum: pd.Series,
    total_apfu: pd.Series,
    n_oxygens: float,
    ideal_cations: float,
) -> pd.Series:
    """High-charge fraction of the element after Droop (1987).

    ``F = 2 X (1 - T / S)`` is the high-charge APFU of the formula rescaled to
    ``T`` cations, in which the element amounts to ``total_apfu * T / S``.

    Args:
        cation_sum: ``S``, total cations per analysis on ``X`` oxygens.
        total_apfu: APFU of the element being split, on the same basis.
        n_oxygens: ``X``, number of oxygens per formula unit.
        ideal_cations: ``T``, ideal cation total for the formula.

    Returns:
        Fraction in [0, 1]; 0 where the element is absent.
    """
    scale = ideal_cations / cation_sum
    high = (2.0 * n_oxygens * (1.0 - scale)).clip(lower=0.0)
    return (high / (total_apfu * scale)).where(total_apfu > 0, 0.0).clip(0.0, 1.0)


def split_valence(
    apfu: pd.DataFrame,
    element: str,
    method: str,
    n_oxygens: float,
    ideal_cations: float,
) -> pd.DataFrame:
    """Split a total-element column into low/high charge APFU.

    All cations are rescaled by ``ideal_cations / sum`` (less where all of the
    element ends up high-charge), so the result keeps the oxygen basis with its
    charges balanced. ``"droop"`` and ``"schumacher"`` are the same equation when,
    as here, every cation enters the sum, and give identical results.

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

    cations = [c for c in apfu.columns if (_parse_ion(c) or ("", 0))[1] > 0]
    ratio = _droop_ratio(
        apfu[cations].sum(axis=1), total_apfu, n_oxygens, ideal_cations
    )
    # starting from the low charge, raising it changes the oxygen needed
    if total_col in (element, low_ion):
        return split_valence_by_ratio(apfu, ratio, element)
    high = total_apfu * ratio

    low = (total_apfu - high).clip(lower=0.0)
    high = total_apfu - low

    result = apfu.copy()
    result = result.rename(columns={total_col: low_ion})
    result[low_ion] = low
    result.insert(
        result.columns.get_loc(low_ion) + 1,
        high_ion,
        high,
    )
    return result


def _positive_charge(apfu: pd.DataFrame) -> pd.Series:
    """Total positive charge per formula unit carried by the ion columns of *apfu*."""
    charge = pd.Series(0.0, index=apfu.index)
    for col in apfu.columns:
        info = _parse_ion(col)
        if info is not None and info[1] > 0:
            charge = charge + apfu[col] * info[1]
    return charge


def fe3_ratio_from_sum(
    apfu: pd.DataFrame,
    elements: tuple[str, ...],
    target: float,
    element: str = "Fe",
) -> pd.Series:
    """Fe3+/Fe(total) that makes a chosen cation sum equal *target*.

    *apfu* holds the formula normalised on a fixed number of oxygens with all
    iron as the low-charge ion. Raising the high-charge fraction *t* raises
    the positive charge per formula unit by ``dq F t`` (F = APFU of the element, dq = charge difference), so every
    cation is rescaled by ``k = Q / (Q + F t)`` to keep the oxygen basis. The
    sum of *elements* equals *target* when ``k = target / sum``, hence
    ``t = Q (sum / target - 1) / (dq F)`` (closed form, no root finding).

    Args:
        apfu: APFU DataFrame with ion-named columns, iron not yet split.
        elements: Element symbols whose APFU enter the sum.
        target: Value the sum must reach (e.g. 15 for the cations Si to Ca of an amphibole).
        element: Element that is split (``"Fe"``).

    Returns:
        Series of the unclipped ratio. Values at or below 0 mean the sum is
        already at or below *target* with all iron low-charge (the
        constraint cannot be met); values above 1 mean even all iron
        high-charge leaves the sum above *target*. NaN where the element is
        absent.
    """
    if element not in VALENCE_PAIRS:
        options = ", ".join(sorted(VALENCE_PAIRS))
        msg = f"Unknown element {element!r} (supported: {options})"
        raise ValueError(msg)
    pair = VALENCE_PAIRS[element]
    dq = pair["high_charge"] - pair["low_charge"]
    total_col = _detect_col(apfu, element)
    f_total = apfu[total_col]
    cols = [
        c
        for c in apfu.columns
        if (info := _parse_ion(c)) is not None and info[0] in elements
    ]
    s = apfu[cols].sum(axis=1)
    q = _positive_charge(apfu)
    return (q * (s / target - 1.0) / (dq * f_total.where(f_total > 0))).astype(float)


def split_valence_by_ratio(
    apfu: pd.DataFrame, ratio: pd.Series | float, element: str = "Fe"
) -> pd.DataFrame:
    """Split *element* into low- and high-charge ions at a given high-charge fraction.

    The fraction is clipped to [0, 1]. All cation columns are rescaled by
    ``k = Q / (Q + F t)`` so that the oxygen basis of *apfu* is kept.
    Non-ion columns (F, Cl, ...) are left unchanged.

    Args:
        apfu: APFU DataFrame with ion-named columns, element not yet split.
        ratio: High-charge fraction of the element, scalar or per row.
        element: Element to split.

    Returns:
        DataFrame with the element column replaced by the low- and
        high-charge ion columns.

    Raises:
        ValueError: If *element* is not supported.
    """
    if element not in VALENCE_PAIRS:
        options = ", ".join(sorted(VALENCE_PAIRS))
        msg = f"Unknown element {element!r} (supported: {options})"
        raise ValueError(msg)
    pair = VALENCE_PAIRS[element]
    low_ion = _ion_name(element, pair["low_charge"])
    high_ion = _ion_name(element, pair["high_charge"])
    total_col = _detect_col(apfu, element)
    t = pd.Series(ratio, index=apfu.index, dtype=float).clip(0.0, 1.0)
    f_total = apfu[total_col]
    q = _positive_charge(apfu)
    dq = pair["high_charge"] - pair["low_charge"]
    k = q / (q + dq * f_total * t)
    out = apfu.copy()
    for col in out.columns:
        if _parse_ion(col) is not None:
            out[col] = out[col] * k
    low = out[total_col] * (1.0 - t)
    high = out[total_col] * t
    out = out.rename(columns={total_col: low_ion})
    out[low_ion] = low
    out.insert(out.columns.get_loc(low_ion) + 1, high_ion, high)
    return out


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


def oxygen_equivalent(df: pd.DataFrame) -> pd.Series:
    """Oxygen equivalent of F and Cl (O ≡ F,Cl) in wt%.

    Two monovalent halogens replace one divalent oxygen, so a total that
    counts oxides and halogens at face value is too high by
    ``F·M(O)/(2·M(F)) + Cl·M(O)/(2·M(Cl))`` (about 0.421 F + 0.226 Cl).

    Args:
        df: DataFrame in wt%; missing ``F``/``Cl`` columns count as zero.

    Returns:
        Series of the oxygen equivalent per row.
    """
    o = MW("O")
    result = pd.Series(0.0, index=df.index)
    for hal in ("F", "Cl"):
        if hal in df.columns:
            col = pd.to_numeric(df[hal], errors="coerce").fillna(0.0)
            result = result + col * o / (2 * MW(hal))
    return result


_VOLATILES = ("LOI", "H2O", "H2O+", "H2O-", "CO2", "S", "F", "Cl")


def anhydrous(df: pd.DataFrame, to: float = 100.0) -> pd.DataFrame:
    """Drop LOI, H₂O, CO₂, S, F and Cl and renormalise the oxides to *to*.

    Args:
        df: DataFrame of oxide wt%.
        to: Target row sum (default 100).

    Returns:
        Copy with the volatile columns removed and the rest summing to *to*.
    """
    work = df.drop(columns=[c for c in _VOLATILES if c in df.columns])
    return normalize(work, to=to)


def loi_corrected(df: pd.DataFrame) -> pd.Series:
    """LOI corrected for the oxygen gained by FeO oxidising during ignition.

    FeO → ½ Fe₂O₃ adds ``M(O)/(2·M(FeO))`` (≈ 0.111) of the FeO mass, so the
    true volatile content is ``LOI + 0.111·FeO``. Use it only with a FeO
    measured by titration, not with FeO recalculated from total iron.

    Args:
        df: DataFrame with ``LOI`` and ``FeO`` in wt%.

    Returns:
        Series of the corrected LOI.

    Raises:
        KeyError: If ``LOI`` or ``FeO`` is missing.
    """
    for col in ("LOI", "FeO"):
        if col not in df.columns:
            msg = f"loi_corrected needs a {col!r} column"
            raise KeyError(msg)
    return df["LOI"] + df["FeO"] * MW("O") / (2 * MW("FeO"))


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


#: the eight cations of the melt calculator and the oxides they come from (cations per oxide)
MELT_CATIONS = {
    "Si{4+}": (("SiO2", 1),),
    "Ti{4+}": (("TiO2", 1),),
    "Al{3+}": (("Al2O3", 2),),
    "Fe{2+}": (("FeO", 1), ("Fe2O3", 2)),
    "Mg{2+}": (("MgO", 1),),
    "Ca{2+}": (("CaO", 1),),
    "Na{+}": (("Na2O", 2),),
    "K{+}": (("K2O", 2),),
}


def melt_components(oxides: pd.DataFrame) -> pd.DataFrame:
    """Cation fractions and the cation ratio ``M`` of melts from oxide analyses (wt%).

    The molar fractions of Si, Ti, Al, Fe (FeO and Fe₂O₃ together), Mg, Ca, Na and K are
    renormalised to a sum of one, the basis of Watson and Harrison (1983) and Boehnke et
    al. (2013). Other oxides (P₂O₅, MnO, H₂O) are not part of the sum. A missing oxide counts as zero.

    Args:
        oxides: Melt, glass or whole-rock analyses, oxide columns in wt%.

    Returns:
        DataFrame with the eight cation fractions (``Si{4+}``, ..., ``K{+}``), ``M`` =
        (Na + K + 2 Ca)/(Al Si) and ``Mg#`` = Mg/(Mg + Fe) as a fraction.
        Rows of the eight oxides summing to less than 70 or more than 102 wt% are
        reported by a ``UserWarning`` (percent given as fractions, or an analysis of a mineral).
    """
    import warnings

    moles = {}
    wt_sum = pd.Series(0.0, index=oxides.index)
    for ion, parts in MELT_CATIONS.items():
        total = pd.Series(0.0, index=oxides.index)
        for ox, n in parts:
            if ox in oxides.columns:
                col = pd.to_numeric(oxides[ox], errors="coerce").fillna(0.0)
                wt_sum = wt_sum + col
                total = total + n * col / MW(ox)
        moles[ion] = total
    cations = pd.DataFrame(moles, index=oxides.index)
    frac = cations.div(cations.sum(axis=1).where(cations.sum(axis=1) > 0), axis=0)
    out = frac.copy()
    out["M"] = (frac["Na{+}"] + frac["K{+}"] + 2.0 * frac["Ca{2+}"]) / (
        frac["Al{3+}"] * frac["Si{4+}"]
    )
    out["Mg#"] = frac["Mg{2+}"] / (frac["Mg{2+}"] + frac["Fe{2+}"])
    odd = (wt_sum < 70.0) | (wt_sum > 102.0)
    if odd.any():
        warnings.warn(
            f"{int(odd.sum())} melt analysis(es) have a sum of the eight major oxides outside "
            "70-102 wt%; are the oxides in wt%?",
            UserWarning,
            stacklevel=3,
        )
    return out
