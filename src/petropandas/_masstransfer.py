"""Mass-transfer (isocon, Gresens) and compositional-data (CoDa) calculations.

Notation follows Grant (1986) throughout: ``O`` is the original rock
(protolith), ``A`` the altered rock. Gresens (1967), Leitch & Day (1990) and
Potdevin (1993) write ``A`` for the *unaltered* rock; their equations are
converted to Grant's alphabet inside the functions below, never in the API.

Rules that keep the numbers honest:

- A mass-transfer number is meaningless without its **reference frame**, so
  every isocon call names one explicitly (no default) and the frame travels
  with the result.
- An isocon slope is a *mass* ratio. A volume change additionally needs both
  densities; without them it is ``None``, never guessed.
- A reference *suite* is averaged with the compositional centre (Aitchison
  mean, Ague & van Haren 1996, eq. 5), never the arithmetic mean.
- Log-ratio methods need strictly positive parts: zeros and missing values
  raise ``ValueError`` instead of being dropped.
- Parts in different units (wt% oxides, ppm or ppb elements) are scaled to
  wt% before closures, centres and log-ratios so that all parts share one
  unit (see `petropandas._units`).

References:
    Grant, J. A. (1986) Econ. Geol. 81, 1976-1982.
    Gresens, R. L. (1967) Chem. Geol. 2, 47-65.
    Leitch, C. H. B. & Day, S. J. (1990) Comput. Geosci. 16, 925-932.
    Potdevin, J.-L. (1993) Comput. Geosci. 19, 1229-1238.
    Ague, J. J. & van Haren, J. L. M. (1996) Econ. Geol. 91, 1169-1182.
    Egozcue, J. J. & Pawlowsky-Glahn, V. (2019) TEST 28, 599-638.
    Greenacre, M. et al. (2023) Statistical Science 38, 386-410
    (arXiv:2201.05197).
"""

from __future__ import annotations

from collections.abc import Hashable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd

from petropandas import _units
from petropandas._core import _formula_cols

if TYPE_CHECKING:
    from petropandas._plotting import GainLossPlot, GresensPlot, IsoconPlot

Frame = Literal["mass", "volume", "immobile", "slope"]
_FRAMES = ("mass", "volume", "immobile", "slope")


# ---------------------------------------------------------------------------
# Isocon (Grant 1986)
# ---------------------------------------------------------------------------


def slope_immobile(
    CO: pd.Series | np.ndarray,
    CA: pd.DataFrame | np.ndarray,
    *,
    fit: Literal["lsq", "sum"] = "lsq",
) -> np.ndarray:
    """Isocon slope M^O/M^A from one or more immobile components.

    With one component the slope is the ratio C^A/C^O (Grant 1986, p. 1977).
    With several:

    - ``fit="lsq"``: unweighted least squares through the origin,
      ``sum(C^O C^A) / sum(C^O^2)``. This is an *assumption* (Grant fits by
      eye); it is dominated by the largest concentrations and so is
      sensitive to units and scaling (Baumgartner & Olsen 1995, Fig. 1).
    - ``fit="sum"``: ratio of the summed concentrations,
      ``sum(C^A) / sum(C^O)`` (Ague & van Haren 1996, option B, p. 1179).

    Args:
        CO: Immobile-component concentrations of the original rock, shape
            ``(k,)``.
        CA: Same components in the altered rock(s), shape ``(k,)`` or
            ``(n, k)``.
        fit: Rule combining several immobile components.

    Returns:
        Slope per altered sample, shape ``(n,)``.
    """
    x = np.asarray(CO, dtype=float)
    y = np.atleast_2d(np.asarray(CA, dtype=float))
    if fit == "lsq":
        return (y * x).sum(axis=1) / (x * x).sum()
    if fit == "sum":
        return y.sum(axis=1) / x.sum()
    msg = f"fit must be 'lsq' or 'sum', not {fit!r}"
    raise ValueError(msg)


def slope_constant_volume(rho_O: float, rho_A: Any) -> Any:
    """Isocon slope for constant volume, rho^O / rho^A (Grant 1986, p. 1977)."""
    return rho_O / rho_A


def delta_C(CO: Any, CA: Any, slope: Any) -> Any:
    """Gain (+) or loss (-) per reference mass: C^A / slope - C^O (Grant eq. 3).

    With wt% inputs the result is g per 100 g of protolith; ppm columns stay
    in ppm (g/t of protolith).
    """
    return CA / slope - CO


def relative_change(CO: Any, CA: Any, slope: Any) -> Any:
    """Relative change dC/C^O = C^A / (slope C^O) - 1 (Grant 1986, eq. 6).

    Identical to Ague & van Haren's tau and to Gresens' X'_n - 1.
    """
    return CA / (slope * CO) - 1.0


def mass_change(slope: Any) -> Any:
    """Fractional total mass change M^A/M^O - 1 = 1/slope - 1."""
    return 1.0 / slope - 1.0


def volume_change(slope: Any, rho_O: Any, rho_A: Any) -> Any:
    """Fractional volume change V^A/V^O - 1 = (1/slope)(rho^O/rho^A) - 1 (eq. 1)."""
    return (1.0 / slope) * (rho_O / rho_A) - 1.0


# ---------------------------------------------------------------------------
# Gresens (1967), Leitch & Day (1990), Potdevin (1993) — in Grant's alphabet
# ---------------------------------------------------------------------------


def gresens_x(fv: Any, CO: Any, CA: Any, rho_O: Any, rho_A: Any) -> Any:
    """Gresens eq. (14): x_n = f_v (rho^A/rho^O) C^A - C^O.

    Gresens writes x_n = 100[f_v (g_B/g_A) c_n^B - c_n^A] with weight
    fractions and A = unaltered; with Grant's alphabet and concentrations in
    wt% the factor 100 cancels. Result: grams of each component gained (+)
    or lost (-) per 100 g of protolith (ppm columns: g/t).
    """
    return fv * (rho_A / rho_O) * CA - CO


def gresens_fv_at_zero(CO: Any, CA: Any, rho_O: Any, rho_A: Any) -> Any:
    """Volume factor f_v at which x_n = 0: (rho^O/rho^A)(C^O/C^A)."""
    return (rho_O / rho_A) * CO / CA


def gresens_ratio(fv: Any, CO: Any, CA: Any, rho_O: Any, rho_A: Any) -> Any:
    """Leitch & Day eq. (2): X'_n = f_v (rho^A/rho^O)(C^A/C^O).

    Dimensionless, so ppm and wt% columns may be mixed. X'_n - 1 is
    Potdevin's (1993) relative mobility and Ague's tau.
    """
    return fv * (rho_A / rho_O) * CA / CO


def log_volume_factor(CO: Any, CA: Any, rho_O: Any, rho_A: Any) -> Any:
    """Leitch & Day eq. (3): log10 f_v at which X'_n = 1.

    Computed for candidate immobile components; their mean is the sample's
    volume factor (Leitch & Day 1990, Table 3).
    """
    return -np.log10((CA / CO) * (rho_A / rho_O))


# ---------------------------------------------------------------------------
# Compositional data (Egozcue & Pawlowsky-Glahn 2019; Greenacre et al. 2023)
# ---------------------------------------------------------------------------
# Array functions: rows are compositions, columns are parts. DataFrames are
# accepted and returned with their labels where that makes sense.


def _arr(x: Any) -> np.ndarray:
    return np.asarray(x, dtype=float)


def _like(template: Any, values: np.ndarray, columns: Any = None) -> Any:
    """Wrap *values* in the pandas type of *template*, else return ndarray."""
    if isinstance(template, pd.DataFrame):
        cols = template.columns if columns is None else columns
        return pd.DataFrame(values, index=template.index, columns=cols)
    if isinstance(template, pd.Series):
        idx = template.index if columns is None else columns
        return pd.Series(values, index=idx, name=template.name)
    return values


def _check_positive(x: Any, what: str = "Log-ratio methods") -> None:
    """Raise ValueError on zero, negative or missing parts, naming them."""
    if isinstance(x, pd.Series):
        x = x.to_frame().T
    if isinstance(x, pd.DataFrame):
        bad = ~(x > 0) | x.isna()
        if bad.to_numpy().any():
            cols = list(x.columns[bad.any(axis=0)])
            rows = list(x.index[bad.any(axis=1)])[:5]
            msg = (
                f"{what} need strictly positive parts; zero, negative or "
                f"missing values in columns {cols} (rows {rows}). Replace "
                "zeros/non-detects or drop those parts explicitly."
            )
            raise ValueError(msg)
        return
    a = _arr(x)
    if not np.all(a > 0):
        msg = f"{what} need strictly positive parts (zero, negative or NaN found)"
        raise ValueError(msg)


def closure(x: Any, kappa: float = 100.0) -> Any:
    """Closure C(x) = kappa x / sum(x), row-wise (E&PG 2019, Def. 2)."""
    a = _arr(x)
    return _like(x, kappa * a / a.sum(axis=-1, keepdims=True))


def perturb(x: Any, y: Any, kappa: float = 100.0) -> Any:
    """Perturbation x (+) y = C(x1 y1, ..., xD yD) (E&PG 2019, Def. 4)."""
    return _like(x, closure(_arr(x) * _arr(y), kappa))


def power(alpha: float, x: Any, kappa: float = 100.0) -> Any:
    """Powering alpha (.) x = C(x1^alpha, ..., xD^alpha) (E&PG 2019, Def. 5)."""
    return _like(x, closure(_arr(x) ** alpha, kappa))


def perturb_diff(x: Any, y: Any, kappa: float = 100.0) -> Any:
    """Perturbation difference x (-) y = C(x1/y1, ..., xD/yD) (pp. 604-606)."""
    return _like(x, closure(_arr(x) / _arr(y), kappa))


def clr(x: Any) -> Any:
    """Centred log-ratio clr(x)_i = log(x_i / g_m(x)); rows sum to 0 (Def. 7)."""
    _check_positive(x)
    lx = np.log(_arr(x))
    return _like(x, lx - lx.mean(axis=-1, keepdims=True))


def clr_inv(v: Any, kappa: float = 100.0) -> Any:
    """Inverse clr: C exp(v) (E&PG 2019, p. 607)."""
    return _like(v, closure(np.exp(_arr(v)), kappa))


def alr(x: Any, ref: int | str = -1) -> Any:
    """Additive log-ratio log(x_j / x_ref), j != ref (Greenacre et al., eq. 3).

    Args:
        x: Compositions.
        ref: Reference part, as a position or (for DataFrames) a column name.
    """
    _check_positive(x)
    if isinstance(x, pd.DataFrame):
        ref_pos = x.columns.get_loc(ref) if isinstance(ref, str) else ref
        ref_name = x.columns[ref_pos]
        lx = np.log(x)
        return lx.drop(columns=ref_name).sub(lx[ref_name], axis=0)
    lx = np.log(_arr(x))
    out = lx - np.take(lx, [ref], axis=-1)
    return np.delete(out, ref % lx.shape[-1], axis=-1)


def alr_inv(z: Any, ref: int | str = -1, kappa: float = 100.0) -> Any:
    """Inverse alr: insert log-ratio 0 for the reference part, exp, close.

    Derived from the alr definition. For a DataFrame, *ref* must be the
    reference part's name; it is appended as the last column.
    """
    if isinstance(z, pd.DataFrame):
        if not isinstance(ref, str):
            msg = "alr_inv on a DataFrame needs ref as the reference part's name"
            raise TypeError(msg)
        full = z.copy()
        full[ref] = 0.0
        return closure(np.exp(full), kappa)
    a = np.atleast_2d(_arr(z))
    D = a.shape[-1] + 1
    full = np.insert(a, ref % D, 0.0, axis=-1)
    return closure(np.exp(full), kappa)


def sbp_contrast(sbp: Any) -> np.ndarray:
    """Contrast matrix V (D x D-1) from a sequential binary partition.

    *sbp* is a ``(D-1, D)`` array of +1/-1/0 (a DataFrame with part columns
    is accepted). Column j holds the clr of balancing element e_j:
    +w/n_plus on '+' parts, -w/n_minus on '-' parts, with
    w = sqrt(n_plus n_minus / (n_plus + n_minus)) (E&PG 2019, Def. 9, p. 608).

    Raises:
        ValueError: If the partition does not give an orthonormal basis.
    """
    s = _arr(sbp)
    V = np.zeros(s.shape[::-1])
    for j, row in enumerate(s):
        npl, nmi = np.sum(row > 0), np.sum(row < 0)
        if npl == 0 or nmi == 0:
            msg = f"SBP row {j} needs at least one '+' and one '-' part"
            raise ValueError(msg)
        w = np.sqrt(npl * nmi / (npl + nmi))
        V[row > 0, j] = w / npl
        V[row < 0, j] = -w / nmi
    D = V.shape[0]
    if not np.allclose(V.T @ V, np.eye(D - 1)):
        msg = "SBP does not give an orthonormal basis (E&PG 2019, eq. 2)"
        raise ValueError(msg)
    return V


def pivot_sbp(D: int) -> np.ndarray:
    """SBP of pivot balances: part j against all later parts (Greenacre, p. 7).

    Coordinate j is ``sqrt((D-j)/(D-j+1)) ln(x_j / g(x_{j+1}, ..., x_D))``
    (1-based).
    """
    sbp = np.zeros((D - 1, D))
    for j in range(D - 1):
        sbp[j, j], sbp[j, j + 1 :] = 1, -1
    return sbp


def helmert_sbp(D: int) -> np.ndarray:
    """SBP of Helmert balances: part j+1 against all earlier parts.

    Coordinate j is ``sqrt(j/(j+1)) ln(x_{j+1} / g(x_1, ..., x_j))``
    (1-based), the normalised Helmert contrasts (the default ilr basis of the
    R package ``compositions``).
    These are the pivot coordinates of the reversed parts in reversed order.
    """
    sbp = np.zeros((D - 1, D))
    for j in range(1, D):
        sbp[j - 1, j], sbp[j - 1, :j] = 1, -1
    return sbp


_BASES = {"pivot": pivot_sbp, "helmert": helmert_sbp}


def basis_sbp(basis: str, D: int) -> np.ndarray:
    """SBP of a named default basis: ``"pivot"`` or ``"helmert"`` (R default)."""
    if basis not in _BASES:
        msg = f"basis must be one of {sorted(_BASES)}, not {basis!r}"
        raise ValueError(msg)
    return _BASES[basis](D)


def ilr(x: Any, V: np.ndarray | None = None, *, basis: str = "pivot") -> Any:
    """Isometric log-ratio z = clr(x) V (E&PG 2019, eq. 3).

    Args:
        x: Compositions.
        V: Contrast matrix (see `sbp_contrast`); overrides *basis*.
        basis: Default basis when *V* is not given: ``"pivot"`` balances
            (default) or ``"helmert"`` (see `helmert_sbp`).

    DataFrame output has columns ``ilr1``, ``ilr2``, ...
    """
    a = _arr(x)
    if V is None:
        V = sbp_contrast(basis_sbp(basis, a.shape[-1]))
    z = _arr(clr(x)) @ V
    cols = [f"ilr{i + 1}" for i in range(z.shape[-1])]
    return _like(x, z, columns=cols)


def ilr_inv(
    z: Any,
    V: np.ndarray | None = None,
    kappa: float = 100.0,
    *,
    parts: Sequence[str] | None = None,
) -> Any:
    """Inverse ilr: x = C exp(V z) (E&PG 2019, eq. 3).

    A DataFrame returned by an accessor's ``ilr()`` carries its part names
    and partition in ``attrs`` (``petro_parts``, ``petro_sbp``); they are
    used when *V* / *parts* are not given.

    Args:
        z: ilr coordinates, ``(n, D-1)``.
        V: Contrast matrix used for the forward transform; default the
            partition stored in ``z.attrs``, else pivot balances.
        kappa: Closure constant.
        parts: Part names for a DataFrame result.
    """
    a = _arr(z)
    attrs = z.attrs if isinstance(z, pd.DataFrame) else {}
    if V is None:
        sbp = attrs.get("petro_sbp")
        V = sbp_contrast(sbp if sbp is not None else pivot_sbp(a.shape[-1] + 1))
    x = closure(np.exp(a @ V.T), kappa)
    if isinstance(z, pd.DataFrame):
        return pd.DataFrame(x, index=z.index, columns=parts or attrs.get("petro_parts"))
    return x


def balance(x: Any, plus: Sequence[Any], minus: Sequence[Any]) -> Any:
    """Balance w log(g_m(x+)/g_m(x-)), w = sqrt(n+ n- / (n+ + n-)) (Def. 9).

    *plus* / *minus* are positions, or column names for a DataFrame.
    """
    _check_positive(x)
    if isinstance(x, pd.DataFrame):
        lx = np.log(x)
        lp, lm = lx[list(plus)].mean(axis=1), lx[list(minus)].mean(axis=1)
    else:
        la = np.log(_arr(x))
        lp, lm = la[..., list(plus)].mean(-1), la[..., list(minus)].mean(-1)
    w = np.sqrt(len(plus) * len(minus) / (len(plus) + len(minus)))
    return w * (lp - lm)


def aitchison_distance(x: Any, y: Any) -> Any:
    """Aitchison distance d_a(x, y) = ||clr x - clr y|| (E&PG 2019, eq. 1)."""
    d = np.sqrt(np.sum((_arr(clr(x)) - _arr(clr(y))) ** 2, axis=-1))
    if isinstance(x, pd.DataFrame):
        return pd.Series(d, index=x.index, name="aitchison_distance")
    return d


def centre(X: Any, kappa: float = 100.0) -> Any:
    """Sample centre: closure of part-wise geometric means (E&PG 2019, p. 618).

    Identical to Ague & van Haren's (1996) Aitchison measure of location
    (AML, eq. 5) with ``kappa=100``. A DataFrame input gives a Series.
    """
    _check_positive(X)
    g = np.exp(np.log(_arr(X)).mean(axis=0))
    out = closure(g, kappa)
    if isinstance(X, pd.DataFrame):
        return pd.Series(out, index=X.columns, name="centre")
    return out


def variation_matrix(X: Any) -> Any:
    """Variation matrix T, t_ij = var[log(X_i/X_j)] (E&PG 2019, p. 618).

    Sample variance with ddof=1 (an assumption; the source writes var-hat).
    """
    _check_positive(X)
    lx = np.log(_arr(X))
    d = lx[:, :, None] - lx[:, None, :]
    T = d.var(axis=0, ddof=1)
    if isinstance(X, pd.DataFrame):
        return pd.DataFrame(T, index=X.columns, columns=X.columns)
    return T


def total_variance(X: Any, *, convention: Literal["sum", "mean"]) -> float:
    """Total variance of a compositional sample.

    The two common definitions differ by the factor D, so the convention
    must be named:

    - ``"sum"``: sum of clr variances (E&PG 2019, eq. 8, p. 614).
    - ``"mean"``: that sum divided by D (Greenacre et al., eqs. 7-8, p. 8).
    """
    if convention not in ("sum", "mean"):
        msg = f"convention must be 'sum' or 'mean', not {convention!r}"
        raise ValueError(msg)
    a = _arr(clr(X))
    t = float(np.sum(a.var(axis=0, ddof=1)))
    return t / a.shape[-1] if convention == "mean" else t


# ---------------------------------------------------------------------------
# DataFrame plumbing shared by the accessor methods
# ---------------------------------------------------------------------------


def part_columns(df: pd.DataFrame, columns: Sequence[str] | None = None) -> list[str]:
    """Formula columns of *df* plus any extra non-formula *columns* (e.g. LOI).

    Raises:
        ValueError: If an extra column is missing from *df*.
    """
    parts = _formula_cols(df)
    for col in columns or []:
        if col not in df.columns:
            msg = f"Column {col!r} not found in DataFrame"
            raise ValueError(msg)
        if col not in parts:
            parts.append(col)
    if not parts:
        msg = "No composition columns found"
        raise ValueError(msg)
    return parts


def _density_from(source: Any, value: Any, what: str) -> Any:
    """Resolve a density given as a float, a column name, or None."""
    if value is None or isinstance(value, (int, float, np.floating)):
        return None if value is None else float(value)
    if isinstance(source, pd.DataFrame):
        if value not in source.columns:
            msg = f"{what} column {value!r} not found"
            raise ValueError(msg)
        return source[value].astype(float)
    if isinstance(source, pd.Series):
        if value not in source.index:
            msg = f"{what} {value!r} not found in the reference Series"
            raise ValueError(msg)
        return float(source[value])
    msg = f"{what} must be a float or a column name, not {value!r}"
    raise TypeError(msg)


def resolve_reference(
    df: pd.DataFrame,
    ref: Hashable | pd.Series | pd.DataFrame,
    parts: list[str],
    *,
    density: str | float | None,
    ref_density: str | float | None,
    unit_map: dict[str, str] | None = None,
) -> tuple[pd.Series, pd.DataFrame, float | None, pd.Series | None]:
    """Split *df* / *ref* into (C^O, C^A, rho^O, rho^A).

    *ref* is a row label of *df* (that row becomes the protolith and is
    removed from the altered samples), a Series, or a DataFrame (one row
    used as-is; several rows averaged with the compositional centre, closed
    to 100 over *parts* with every part scaled to wt% by *unit_map* and
    back). *ref_density* defaults to *density* when that is a column name.
    """
    if ref_density is None and isinstance(density, str):
        ref_density = density

    if isinstance(ref, pd.DataFrame):
        ref_df = ref if not _needs_alias_cleanup(ref) else _clean_ref(ref)
        missing = [c for c in parts if c not in ref_df.columns]
        if missing:
            msg = f"Reference frame is missing columns {missing}"
            raise ValueError(msg)
        if len(ref_df) == 1:
            CO = ref_df[parts].iloc[0].astype(float)
        else:
            fac = _units.factors(unit_map or _units.resolve_units(parts))
            common = _units.scale(ref_df[parts].astype(float), fac)
            CO = _units.scale(centre(common, kappa=100.0), fac, inverse=True)
        rho = _density_from(ref_df, ref_density, "ref_density")
        rho_O = float(rho.mean()) if isinstance(rho, pd.Series) else rho
        altered = df
    elif isinstance(ref, pd.Series):
        ref_s = ref.rename(_alias)
        missing = [c for c in parts if c not in ref_s.index]
        if missing:
            msg = f"Reference Series is missing components {missing}"
            raise ValueError(msg)
        CO = ref_s[parts].astype(float)
        rho_O = _density_from(ref_s, ref_density, "ref_density")
        altered = df
    else:
        if ref not in df.index:
            msg = (
                f"Reference {ref!r} is not a row label of the DataFrame; pass "
                "a label, a Series or a DataFrame"
            )
            raise ValueError(msg)
        if (df.index == ref).sum() > 1:
            msg = f"Reference label {ref!r} is not unique"
            raise ValueError(msg)
        row = df.loc[ref]
        CO = row[parts].astype(float)
        rho_O = _density_from(row, ref_density, "ref_density")
        altered = df.drop(index=ref)

    if len(altered) == 0:
        msg = "No altered samples left after removing the reference row"
        raise ValueError(msg)
    rho_A = _density_from(altered, density, "density")
    if isinstance(rho_A, float):
        rho_A = pd.Series(rho_A, index=altered.index)
    CO.name = "reference"
    return CO, altered[parts].astype(float), rho_O, rho_A


def _alias(name: Any) -> Any:
    from petropandas._core import ALIASES

    return ALIASES.get(str(name).strip(), name) if isinstance(name, str) else name


def _needs_alias_cleanup(df: pd.DataFrame) -> bool:
    return any(_alias(c) != c for c in df.columns)


def _clean_ref(df: pd.DataFrame) -> pd.DataFrame:
    return df.rename(columns=_alias)


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class IsoconResult:
    """Outcome of `df.bulk.isocon()` (Grant 1986), in Grant's notation.

    Attributes:
        ref: Original-rock (protolith) composition C^O.
        altered: Altered compositions C^A, one row per sample.
        frame: Reference frame: ``"mass"``, ``"volume"``, ``"immobile"`` or
            ``"slope"`` (a user-given slope).
        immobile: Components assumed immobile (empty unless
            ``frame="immobile"``).
        fit: Rule combining several immobile components (``"lsq"`` or
            ``"sum"``), or ``None``.
        slope: Isocon slope M^O/M^A per sample.
        dC: Gain (+) / loss (-) per 100 g of protolith, in each column's
            units (Grant eq. 3).
        rel: Relative change dC/C^O (Grant eq. 6); NaN where C^O = 0.
        mass_change: Fractional total mass change M^A/M^O - 1.
        volume_change: Fractional volume change, or ``None`` without both
            densities.
        ref_density: rho^O, or ``None``.
        density: rho^A per sample, or ``None``.
    """

    ref: pd.Series
    altered: pd.DataFrame
    frame: str
    immobile: tuple[str, ...]
    fit: str | None
    slope: pd.Series
    dC: pd.DataFrame
    rel: pd.DataFrame
    mass_change: pd.Series
    volume_change: pd.Series | None
    ref_density: float | None = None
    density: pd.Series | None = field(default=None)

    def summary(self) -> pd.DataFrame:
        """Per-sample slope, mass and volume change, and the frame used."""
        out = pd.DataFrame(
            {"slope": self.slope, "mass_change": self.mass_change},
        )
        out["volume_change"] = (
            self.volume_change if self.volume_change is not None else np.nan
        )
        out["frame"] = self.frame
        out["immobile"] = ", ".join(self.immobile) if self.immobile else ""
        return out

    def plot(self, sample: Hashable | None = None, **kwargs: Any) -> IsoconPlot:
        """Isocon diagram of this result (see `IsoconPlot`).

        Args:
            sample: Altered sample to plot; ``None`` plots every sample.
            **kwargs: Forwarded to `IsoconPlot`.
        """
        from petropandas._plotting import IsoconPlot

        plot = IsoconPlot(**kwargs)
        plot.add(self, sample=sample)
        return plot

    def barplot(
        self,
        sample: Hashable | None = None,
        *,
        relative: bool = True,
        **kwargs: Any,
    ) -> GainLossPlot:
        """Gain/loss bar chart of this result (see `GainLossPlot`).

        Args:
            sample: Altered sample to plot; ``None`` plots every sample.
            relative: Plot dC/C^O in % (default) or absolute dC.
            **kwargs: Forwarded to `GainLossPlot`.
        """
        from petropandas._plotting import GainLossPlot

        plot = GainLossPlot(relative=relative, **kwargs)
        plot.add(self, sample=sample)
        return plot


@dataclass(frozen=True)
class GresensResult:
    """Outcome of `df.bulk.gresens()`: the composition-volume relation.

    Gresens (1967) parametrises the reference frame by the volume factor
    f_v = V^A/V^O; every component's gain or loss is linear in f_v.

    Attributes:
        ref: Original-rock composition C^O.
        altered: Altered compositions C^A, one row per sample.
        ref_density: rho^O.
        density: rho^A per sample.
        fv_at_zero: f_v at which each component's gain is zero, per sample
            and component. Immobile candidates cluster around the true f_v.
    """

    ref: pd.Series
    altered: pd.DataFrame
    ref_density: float
    density: pd.Series
    fv_at_zero: pd.DataFrame

    def x(self, fv: float | pd.Series, *, relative: bool = False) -> pd.DataFrame:
        """Gain (+) / loss (-) x_n at volume factor *fv* (Gresens eq. 14).

        Args:
            fv: A volume factor for every sample, or a Series of one per
                sample (e.g. a column of `fv_at_zero`).
            relative: Return x_n / C^O instead of x_n (g/100 g protolith).
        """
        f = fv.reindex(self.altered.index) if isinstance(fv, pd.Series) else fv
        rho = self.density / self.ref_density
        out = self.altered.mul(rho * f, axis=0) - self.ref
        if relative:
            out = out / self.ref.where(self.ref != 0)
        return out

    def log_fv(self, immobile: Sequence[str]) -> pd.DataFrame:
        """Leitch & Day (1990) log10 volume factor per immobile candidate.

        Returns one column per candidate plus their ``mean``, the sample's
        estimated log f_v (Leitch & Day, Table 3).
        """
        cols = list(immobile)
        rho = (self.density / self.ref_density).to_numpy()[:, None]
        out = -np.log10(self.altered[cols] / self.ref[cols] * rho)
        out["mean"] = out[cols].mean(axis=1)
        return out

    def plot(self, sample: Hashable | None = None, **kwargs: Any) -> GresensPlot:
        """Composition-volume diagram (see `GresensPlot`).

        Args:
            sample: Altered sample to plot (default: the first one).
            **kwargs: Forwarded to `GresensPlot`.
        """
        from petropandas._plotting import GresensPlot

        plot = GresensPlot(**kwargs)
        plot.add(self, sample=sample)
        return plot


# ---------------------------------------------------------------------------
# Orchestration called by BulkAccessor
# ---------------------------------------------------------------------------


def isocon(
    df: pd.DataFrame,
    ref: Hashable | pd.Series | pd.DataFrame,
    *,
    frame: Frame,
    immobile: Sequence[str] | None = None,
    slope: float | None = None,
    fit: Literal["lsq", "sum"] = "lsq",
    density: str | float | None = None,
    ref_density: str | float | None = None,
    columns: Sequence[str] | None = None,
    units: str | dict[str, str] | None = None,
) -> IsoconResult:
    """Isocon analysis of every row of *df* against *ref* (Grant 1986).

    See `petropandas.BulkAccessor.isocon` for the argument description.
    """
    if frame not in _FRAMES:
        msg = f"frame must be one of {_FRAMES}, not {frame!r}"
        raise ValueError(msg)
    parts = part_columns(df, columns)
    unit_map = _units.resolve_units(parts, units, df.attrs.get("petro_part_units"))
    CO, CA, rho_O, rho_A = resolve_reference(
        df, ref, parts, density=density, ref_density=ref_density, unit_map=unit_map
    )

    imm: tuple[str, ...] = ()
    used_fit: str | None = None
    if frame == "mass":
        s = pd.Series(1.0, index=CA.index)
    elif frame == "volume":
        if rho_O is None or rho_A is None:
            msg = "frame='volume' needs both density and ref_density"
            raise ValueError(msg)
        s = rho_O / rho_A
    elif frame == "immobile":
        if not immobile:
            msg = "frame='immobile' needs immobile=[...] component names"
            raise ValueError(msg)
        imm = tuple(immobile)
        missing = [c for c in imm if c not in parts]
        if missing:
            msg = f"Immobile components {missing} are not among the parts"
            raise ValueError(msg)
        if (CO[list(imm)] <= 0).any():
            msg = f"Immobile components must be > 0 in the reference: {list(imm)}"
            raise ValueError(msg)
        used_fit = fit if len(imm) > 1 else None
        s = pd.Series(
            slope_immobile(CO[list(imm)], CA[list(imm)], fit=fit), index=CA.index
        )
    else:  # "slope"
        if slope is None:
            msg = "frame='slope' needs slope=<float>"
            raise ValueError(msg)
        s = pd.Series(float(slope), index=CA.index)
    s = s.astype(float).rename("slope")

    dC = CA.div(s, axis=0) - CO  # delta_C, Grant eq. (3)
    rel = CA.div(CO.where(CO != 0), axis=1).div(s, axis=0) - 1.0  # eq. (6)
    vol = None
    if rho_O is not None and rho_A is not None:
        vol = volume_change(s, rho_O, rho_A).rename("volume_change")
    return IsoconResult(
        ref=CO,
        altered=CA,
        frame=frame,
        immobile=imm,
        fit=used_fit,
        slope=s,
        dC=dC,
        rel=rel,
        mass_change=mass_change(s).rename("mass_change"),
        volume_change=vol,
        ref_density=rho_O,
        density=rho_A,
    )


def gresens(
    df: pd.DataFrame,
    ref: Hashable | pd.Series | pd.DataFrame,
    *,
    density: str | float,
    ref_density: str | float | None = None,
    columns: Sequence[str] | None = None,
    units: str | dict[str, str] | None = None,
) -> GresensResult:
    """Gresens composition-volume analysis of every row of *df* against *ref*.

    See `petropandas.BulkAccessor.gresens` for the argument description.
    """
    parts = part_columns(df, columns)
    unit_map = _units.resolve_units(parts, units, df.attrs.get("petro_part_units"))
    CO, CA, rho_O, rho_A = resolve_reference(
        df, ref, parts, density=density, ref_density=ref_density, unit_map=unit_map
    )
    if rho_O is None or rho_A is None:
        msg = (
            "gresens() needs both density and ref_density (use 1.0 for both "
            "to ignore density, as Potdevin 1993 does)"
        )
        raise ValueError(msg)
    # gresens_fv_at_zero: (rho^O/rho^A)(C^O/C^A); NaN where C^A = 0
    fv0 = (1.0 / CA.where(CA != 0)).mul(CO, axis=1).mul(rho_O / rho_A, axis=0)
    return GresensResult(
        ref=CO,
        altered=CA,
        ref_density=float(rho_O),
        density=rho_A.astype(float),
        fv_at_zero=fv0,
    )
