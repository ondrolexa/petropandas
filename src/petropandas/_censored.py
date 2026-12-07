"""Zeros, values below detection limit, negatives and missing values.

Log-ratio methods need strictly positive parts, so each non-positive or
missing cell has to be classified before anything is replaced. The class of
each cell is kept in an explicit status mask:

- ``"obs"``: observed, strictly positive value;
- ``"bdl"``: below detection limit (a rounded or censored zero, ``"<0.01"``,
  ``"bdl"``, ``"n.d."``, a value below its detection limit, or with
  ``negative="bdl"`` a negative ``-dl``). Its detection limit is kept per cell;
- ``"sz"``: structural zero — the part is truly absent and must not be
  imputed (amalgamate it or drop it from the subcomposition instead);
- ``"mar"``: missing value (``NaN``, ``""``, ``"n.a."``, ``"-"``).

Replacement methods (``method=`` of `replace_censored`):

- ``"mult"``: multiplicative simple replacement (Martín-Fernández et al. 2003;
  Palarea-Albaladejo & Martín-Fernández 2015, eqs. 3 and 5). A BDL cell gets the estimate ``r = frac * dl``
  (default ``frac=0.65``) divided by ``1 - sum(r) / c``, where ``c`` is the
  row total of the observed parts. Observed values are kept as measured, so
  every ratio among observed parts is preserved, and each replaced part takes
  the share ``r / c`` of the new total. Data closed to a constant (every row
  sum equal) are closed back to it.
- ``"lognormal"``: multiplicative lognormal replacement (Palarea-Albaladejo &
  Martín-Fernández 2015, eq. 7). A left-censored normal is fitted to the log values of each
  part by maximum likelihood (EM); the estimate for a BDL cell is the
  conditional geometric mean below its own detection limit, followed by the
  same multiplicative adjustment.
- ``"additive"``: ``frac * dl`` (default ``frac=2/3``) without any adjustment;
  provided for comparison only, since it changes the ratios among observed
  parts.
- ``"lrem"``: log-ratio EM algorithm (Palarea-Albaladejo & Martín-Fernández
  2008, 2015), see `lrem_values`. The rows are mapped to alr
  coordinates (divisor: the first part observed in every row) and modelled as
  multivariate normal. Each unobserved cell is estimated from the observed
  parts of its own row by regression on the current mean and covariance; a
  BDL cell gets the expectation of that conditional normal truncated at its
  detection limit (Palarea-Albaladejo & Martín-Fernández 2015, eq. 4), and
  with ``impute_missing=True`` a missing cell gets the plain conditional mean,
  both in one joint EM. Observed values are
  kept, imputed values are expressed relative to the alr divisor (2015,
  eq. 3), and closed data are closed back.
- ``"lrda"``: log-ratio data augmentation (2015, §3.2.2), see `lrda_values`:
  the same model, with the EM replaced by a Markov chain that draws the
  unobserved cells; `multiple_imputation` keeps the draws.

Replacement works in one additive unit: callers scale values *and* detection
limits by the same per-part factors (ppm -> wt%, wt% -> moles) before calling
it, so a detection limit always travels with its part.

References:
    Martín-Fernández, J. A., Barceló-Vidal, C. & Pawlowsky-Glahn, V. (2003)
    Math. Geol. 35, 253-278.
    Palarea-Albaladejo, J. & Martín-Fernández, J. A. (2008) Comput. Geosci.
    34, 902-917 (modified EM alr-algorithm).
    Palarea-Albaladejo, J. & Martín-Fernández, J. A. (2015) Chemom. Intell.
    Lab. Syst. 143, 85-96.
    Schafer, J. L. (1997) Analysis of Incomplete Multivariate Data. Chapman &
    Hall/CRC (normal-model data augmentation, Rubin's rules).
    Tanner, M. A. & Wong, W. H. (1987) J. Am. Stat. Assoc. 82, 528-540
    (data augmentation).
"""

from __future__ import annotations

import math
import re
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd

OBS, BDL, SZ, MAR = "obs", "bdl", "sz", "mar"
STATUSES = (OBS, BDL, SZ, MAR)

Negative = Literal["raise", "bdl"]
Zero = Literal["bdl", "structural", "raise"]
Method = Literal["mult", "lognormal", "additive", "lrem", "lrda"]
LremInit = Literal["complete", "mult"]
LremVariance = Literal["residual", "truncated"]
LrdaInit = Literal["lrem", "complete", "mult"]

BDL_TOKENS = frozenset(
    {"bdl", "b.d.l.", "b.d.l", "bd", "b.d.", "bld", "<dl", "<lod", "<ld", "n.d.",
     "nd", "n.d", "not detected", "<"}
)  # fmt: skip
MISSING_TOKENS = frozenset(
    {"", "-", "--", "na", "n.a.", "n.a", "n/a", "nan", "none", "null", "n.m.",
     "nm", "not analysed", "not analyzed"}
)  # fmt: skip
_LESS_THAN = re.compile(r"^<\s*=?\s*(?P<dl>[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)$")

#: Default fraction of the detection limit used by each method.
DEFAULT_FRAC: dict[str, float] = {
    "mult": 0.65,
    "additive": 2 / 3,
    "lrem": 0.65,
    "lrda": 0.65,
}

# Warn when more than this fraction of a part is censored.
_CENSORED_WARN = 0.3


def parse_cell(value: Any) -> tuple[float, str, float]:
    """Classify one raw cell: ``(value, status, detection_limit)``.

    Numbers are returned as they are with status ``"obs"`` (the sign and
    zero policies are applied later by `classify`). Strings are parsed:
    ``"<0.01"`` is BDL with limit 0.01, BDL tokens (``"bdl"``, ``"n.d."``)
    are BDL with unknown limit, missing tokens (``""``, ``"n.a."``) and
    ``NaN`` are missing.

    Raises:
        ValueError: On a string that is neither a number nor a known token.
    """
    if value is None:
        return math.nan, MAR, math.nan
    if isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(
        value, bool
    ):
        v = float(value)
        return (v, MAR, math.nan) if math.isnan(v) else (v, OBS, math.nan)
    if value is pd.NA or value is pd.NaT:
        return math.nan, MAR, math.nan
    text = str(value).strip().lower()
    if text in MISSING_TOKENS:
        return math.nan, MAR, math.nan
    if text in BDL_TOKENS:
        return math.nan, BDL, math.nan
    m = _LESS_THAN.match(text)
    if m:
        return math.nan, BDL, abs(float(m.group("dl")))
    try:
        v = float(text.replace(",", "."))
    except ValueError:
        msg = f"Cannot read {value!r} as a number, a detection limit '<x' or a token"
        raise ValueError(msg) from None
    return (v, MAR, math.nan) if math.isnan(v) else (v, OBS, math.nan)


def to_numeric(s: pd.Series) -> pd.Series:
    """Numeric copy of a raw column: censored strings -> 0, missing -> NaN.

    Used by the accessors' input cleaning so that lab exports with ``"<0.01"``
    or ``"bdl"`` cells work in the mineral/oxide pipeline, where an absent
    component is 0.
    """
    if pd.api.types.is_numeric_dtype(s):
        return s
    out = []
    for v in s:
        val, status, _ = parse_cell(v)
        out.append(0.0 if status == BDL else val)
    return pd.Series(out, index=s.index, name=s.name, dtype=float)


@dataclass(frozen=True)
class CensoredData:
    """Composition with every cell classified (see module docstring).

    Attributes:
        values: Float values; NaN wherever the status is not ``"obs"``.
        status: One of ``"obs"``, ``"bdl"``, ``"sz"``, ``"mar"`` per cell.
        dl: Detection limit per cell (in the cell's own unit); NaN where
            unknown or not relevant.
    """

    values: pd.DataFrame
    status: pd.DataFrame
    dl: pd.DataFrame

    def summary(self) -> pd.DataFrame:
        """Counts of each status per part."""
        out = pd.DataFrame(
            {s: (self.status == s).sum(axis=0) for s in STATUSES},
        ).astype(int)
        out.index.name = "part"
        return out

    @property
    def complete(self) -> bool:
        """True when every cell is observed."""
        return bool((self.status == OBS).to_numpy().all())

    def scaled(self, fac: pd.Series) -> CensoredData:
        """Values and detection limits multiplied by per-part factors."""
        f = fac.reindex(self.values.columns).fillna(1.0)
        return CensoredData(
            self.values.mul(f, axis=1), self.status, self.dl.mul(f, axis=1)
        )

    def _keep(self, keep: pd.Series) -> CensoredData:
        return CensoredData(self.values[keep], self.status[keep], self.dl[keep])

    def drop_rows(self) -> CensoredData:
        """Keep only rows with every part observed."""
        return self._keep((self.status == OBS).all(axis=1))

    def drop_missing(self) -> CensoredData:
        """Leave out rows with a missing (``"mar"``) part."""
        return self._keep(~(self.status == MAR).any(axis=1))


def _dl_frame(dl: Any, like: pd.DataFrame, observed: pd.DataFrame) -> pd.DataFrame:
    """Detection limits given as scalar / mapping / DataFrame / ``"min"``."""
    if dl is None:
        return pd.DataFrame(np.nan, index=like.index, columns=like.columns)
    if isinstance(dl, str):
        if dl != "min":
            msg = f"dl must be a number, a mapping, a DataFrame or 'min', not {dl!r}"
            raise ValueError(msg)
        mins = observed.min(axis=0)
        warnings.warn(
            "dl='min' uses each part's smallest observed value as its detection "
            "limit; give the analytical detection limits when they are known",
            UserWarning,
            stacklevel=4,
        )
        return pd.DataFrame(
            np.broadcast_to(mins.to_numpy(), like.shape),
            index=like.index,
            columns=like.columns,
        )
    if isinstance(dl, pd.DataFrame):
        missing = [c for c in dl.columns if c not in like.columns]
        if missing:
            msg = f"Detection limits given for unknown parts {missing}"
            raise ValueError(msg)
        return dl.reindex(index=like.index, columns=like.columns).astype(float)
    if isinstance(dl, (Mapping, pd.Series)):
        dl = dict(dl)
        missing = [c for c in dl if c not in like.columns]
        if missing:
            msg = f"Detection limits given for unknown parts {missing}"
            raise ValueError(msg)
        row = pd.Series(dl, dtype=float).reindex(like.columns)
        return pd.DataFrame(
            np.broadcast_to(row.to_numpy(), like.shape),
            index=like.index,
            columns=like.columns,
        )
    return pd.DataFrame(float(dl), index=like.index, columns=like.columns)


def classify(
    raw: pd.DataFrame,
    *,
    dl: Any = None,
    negative: Negative = "raise",
    zero: Zero = "bdl",
) -> CensoredData:
    """Classify every cell of *raw* as observed, BDL, structural zero or missing.

    Args:
        raw: Raw part values: numbers, ``NaN`` and strings such as
            ``"<0.01"``, ``"bdl"``, ``"n.d."`` or ``"n.a."``.
        dl: Detection limits in the parts' own units: a number (all parts),
            a mapping or Series per part, a DataFrame per cell, or ``"min"``
            (each part's smallest observed value, with a warning). Limits
            read from ``"<x"`` cells and negative codes take precedence.
            A positive value below its detection limit is classified BDL.
        negative: ``"raise"`` (default) rejects negative values; ``"bdl"``
            reads ``-x`` as "below detection limit x" (the coding of the R
            package ``compositions``).
        zero: How an exact 0 is read: ``"bdl"`` (default, a censored value
            with unknown or given limit),
            ``"structural"`` (truly absent part) or ``"raise"``.

    Raises:
        ValueError: On a negative value with ``negative="raise"``, a zero
            with ``zero="raise"``, or an unreadable string.
    """
    if negative not in ("raise", "bdl"):
        msg = f"negative must be 'raise' or 'bdl', not {negative!r}"
        raise ValueError(msg)
    if zero not in ("bdl", "structural", "raise"):
        msg = f"zero must be 'bdl', 'structural' or 'raise', not {zero!r}"
        raise ValueError(msg)
    vals = np.full(raw.shape, np.nan)
    status = np.full(raw.shape, OBS, dtype=object)
    cell_dl = np.full(raw.shape, np.nan)
    arr = raw.to_numpy(dtype=object)
    for (i, j), v in np.ndenumerate(arr):
        val, st, d = parse_cell(v)
        if st == OBS:
            if val < 0:
                if negative == "raise":
                    msg = (
                        f"Negative value {val} in part {raw.columns[j]!r} (row "
                        f"{raw.index[i]!r}); pass negative='bdl' if negative "
                        "numbers encode detection limits"
                    )
                    raise ValueError(msg)
                st, d, val = BDL, -val, math.nan
            elif val == 0:
                if zero == "raise":
                    msg = f"Zero in part {raw.columns[j]!r} (row {raw.index[i]!r})"
                    raise ValueError(msg)
                st, val = (SZ, math.nan) if zero == "structural" else (BDL, math.nan)
        vals[i, j], status[i, j], cell_dl[i, j] = val, st, d
    values = pd.DataFrame(vals, index=raw.index, columns=raw.columns)
    status_df = pd.DataFrame(status, index=raw.index, columns=raw.columns)
    dl_df = pd.DataFrame(cell_dl, index=raw.index, columns=raw.columns)
    given = _dl_frame(dl, raw, values)
    dl_df = dl_df.fillna(given)
    # a positive value below its detection limit is censored
    below = (status_df == OBS) & values.lt(given)
    if below.to_numpy().any():
        status_df = status_df.mask(below, BDL)
        values = values.mask(below)
    dl_df = dl_df.where(status_df == BDL)
    return CensoredData(values, status_df, dl_df)


# ---------------------------------------------------------------------------
# Replacement
# ---------------------------------------------------------------------------


def _norm_cdf(z: np.ndarray) -> np.ndarray:
    return 0.5 * np.vectorize(math.erfc)(-np.asarray(z, dtype=float) / math.sqrt(2))


def _norm_pdf(z: np.ndarray) -> np.ndarray:
    return np.exp(-0.5 * np.asarray(z, dtype=float) ** 2) / math.sqrt(2 * math.pi)


def _mills(z: np.ndarray) -> np.ndarray:
    """phi(z) / Phi(z), stable in the lower tail."""
    z = np.asarray(z, dtype=float)
    cdf = _norm_cdf(z)
    out = np.empty_like(z)
    ok = cdf > 1e-300
    out[ok] = _norm_pdf(z[ok]) / cdf[ok]
    out[~ok] = -z[~ok]  # asymptotic phi/Phi ~ -z for z -> -inf
    return out


def censored_normal_fit(
    y: np.ndarray, c: np.ndarray, *, tol: float = 1e-8, max_iter: int = 500
) -> tuple[float, float]:
    """ML estimate of (mu, sigma) of a normal from observed *y* and left-censored
    observations known only to lie below *c* (EM algorithm).
    """
    y, c = np.asarray(y, dtype=float), np.asarray(c, dtype=float)
    n = y.size + c.size
    mu = float(np.mean(y))
    sigma = float(np.std(y)) if y.size > 1 else 1.0
    sigma = sigma if sigma > 0 else 1.0
    for _ in range(max_iter):
        z = (c - mu) / sigma
        lam = _mills(z)
        e1 = mu - sigma * lam
        var = sigma**2 * (1.0 - z * lam - lam**2)
        e2 = var + e1**2
        mu_new = (y.sum() + e1.sum()) / n
        s2 = (np.sum(y**2) + e2.sum()) / n - mu_new**2
        sigma_new = math.sqrt(max(s2, 1e-300))
        done = abs(mu_new - mu) < tol and abs(sigma_new - sigma) < tol
        mu, sigma = mu_new, sigma_new
        if done:
            break
    return mu, sigma


def _lognormal_values(data: CensoredData) -> pd.DataFrame:
    """Conditional geometric mean below dl for every BDL cell."""
    out = pd.DataFrame(np.nan, index=data.values.index, columns=data.values.columns)
    for col in data.values.columns:
        bdl = data.status[col] == BDL
        if not bdl.any():
            continue
        obs = data.values[col][data.status[col] == OBS]
        if obs.size < 2:
            msg = (
                f"method='lognormal' needs at least 2 observed values in part "
                f"{col!r}; use method='mult'"
            )
            raise ValueError(msg)
        ldl = np.log(data.dl[col][bdl].to_numpy())
        mu, sigma = censored_normal_fit(np.log(obs.to_numpy()), ldl)
        z = (ldl - mu) / sigma
        out.loc[bdl, col] = np.exp(mu - sigma * _mills(z))
    return out


def _regression(
    M: np.ndarray, C: np.ndarray, obs: np.ndarray, mis: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Regression of the *mis* coordinates on the *obs* ones under N(M, C).

    Returns intercepts, slopes (``len(obs) x len(mis)``) and the residual
    covariance.
    """
    c_oo = C[np.ix_(obs, obs)]
    c_om = C[np.ix_(obs, mis)]
    beta = np.linalg.solve(c_oo, c_om)
    b0 = M[mis] - M[obs] @ beta
    resid = C[np.ix_(mis, mis)] - c_om.T @ beta
    return b0, beta, resid


def _mult_start(data: CensoredData, frac: float) -> np.ndarray:
    """Complete positive matrix to start the EM from: missing cells set to the
    part's geometric mean of observed values, then BDL cells by ``"mult"``."""
    status = data.status.mask(data.status == MAR, OBS)
    gm = np.exp(np.log(data.values.where(data.status == OBS)).mean(axis=0))
    values = data.values.where(data.status != MAR, gm, axis=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        start = replace_censored(
            CensoredData(values, status, data.dl), "mult", frac=frac
        )
    return start.to_numpy(dtype=float)


def lrem_values(
    data: CensoredData,
    *,
    impute_missing: bool = False,
    init: LremInit = "complete",
    variance: LremVariance = "residual",
    frac: float = 0.65,
    tol: float = 1e-8,
    max_iter: int = 1000,
) -> pd.DataFrame:
    """Log-ratio EM imputation of BDL (and missing) cells.

    The algorithm of Palarea-Albaladejo & Martín-Fernández (2008, 2015):

    1. alr coordinates ``y = ln(x_j / x_pos)``, ``pos`` the first part observed
       in every row; a BDL cell's detection limit maps to
       ``psi = ln(dl / x_pos)``.
    2. E-step, per pattern of unobserved coordinates: regress them on the
       observed ones under the current ``N(M, C)``; estimate
       ``y_hat = y_obs @ beta - sigma * phi(z) / Phi(z)`` with
       ``z = (psi - y_obs @ beta) / sigma`` for a BDL cell (truncated-normal
       mean, 2015 eq. 4), ``y_obs @ beta`` for a missing cell.
    3. M-step: ``M`` = mean of the completed coordinates, ``C`` = their
       cross-products plus the summed residual covariances of the regressions,
       over ``n - 1``.
    4. Stop when no element of ``M`` or ``C`` changes by ``tol`` or more.

    Step 3 uses, by default (``variance="residual"``), the *untruncated*
    residual variance for a censored cell, as published. In a simulation
    (three parts, 25% of one censored, n = 600) this biases the censored
    log-ratio mean by about -0.02. ``variance="truncated"`` puts the variance
    of the truncated normal, ``sigma**2 * (1 - z * lam - lam**2)`` with
    ``lam = phi(z) / Phi(z)``, on the diagonal for each censored cell instead
    (the proper EM second moment of a singly censored coordinate), which
    removes that bias. Covariances between two censored cells of one row keep
    the residual value, matching the cell-by-cell truncation of the E-step.

    Args:
        data: Classified data in one additive unit, no structural zeros.
        impute_missing: Also impute missing (``"mar"``) cells.
        init: Starting ``M``, ``C``: ``"complete"`` (default) from the fully
            observed rows, or
            ``"mult"`` from a multiplicative simple replacement with *frac*
            (needed when there are no more complete rows than parts - 1).
        variance: Second moments of censored cells in the M-step:
            ``"residual"`` (default; published lrEM) or
            ``"truncated"`` (unbiased variant, see above). Missing cells
            always use the residual variance.
        frac: Fraction of the detection limit for ``init="mult"``.
        tol, max_iter: Convergence tolerance and iteration cap (warns when
            the cap is reached).

    Returns:
        Imputed values for the unobserved cells, NaN elsewhere.

    Raises:
        ValueError: With ``n <= D``, no part observed in every row, a row with a
            single observed part, a singular starting covariance or a
            degenerate conditional variance.
    """
    if init not in ("complete", "mult"):
        msg = f"init must be 'complete' or 'mult', not {init!r}"
        raise ValueError(msg)
    if variance not in ("residual", "truncated"):
        msg = f"variance must be 'residual' or 'truncated', not {variance!r}"
        raise ValueError(msg)
    prob = _AlrProblem.build(data, impute_missing, "lrem")
    M, C, _ = prob.start(data, init, frac)
    Y = _lrem_fit(prob, M, C, variance, tol, max_iter)[0]
    return prob.values(Y)


@dataclass
class _AlrProblem:
    """Censored data in alr coordinates, shared by lrEM and lrDA."""

    index: pd.Index
    columns: pd.Index
    observed: np.ndarray  # (n, D) bool
    pos: int  # alr divisor: first part observed in every row
    keep: list[int]
    base: np.ndarray  # (n, 1) log of the divisor
    xa: np.ndarray  # (n, d) alr coordinates, NaN where unobserved
    unobs: np.ndarray  # (n, d)
    cens: np.ndarray  # (n, d) BDL
    psi: np.ndarray  # (n, d) alr detection limits
    groups: list[tuple[list[int], np.ndarray, np.ndarray]]

    @property
    def n(self) -> int:
        return self.xa.shape[0]

    @property
    def d(self) -> int:
        return self.xa.shape[1]

    @classmethod
    def build(cls, data: CensoredData, impute_missing: bool, name: str) -> _AlrProblem:
        status = data.status.to_numpy()
        observed = status == OBS
        unobserved_kinds = (BDL, MAR) if impute_missing else (BDL,)
        n, D = status.shape
        if n <= D:
            msg = (
                f"method={name!r} needs more rows than parts ({n} rows, {D} "
                "parts); use method='mult' or 'lognormal'"
            )
            raise ValueError(msg)
        full_cols = np.flatnonzero(observed.all(axis=0))
        if not full_cols.size:
            msg = f"method={name!r} needs at least one part observed in every row"
            raise ValueError(msg)
        pos = int(full_cols[0])
        keep = [j for j in range(D) if j != pos]
        logx = np.log(data.values.to_numpy(dtype=float))  # NaN where unobserved
        base = logx[:, [pos]]
        xa = (logx - base)[:, keep]
        unobs = ~observed[:, keep]
        if not np.isin(status[:, keep][unobs], unobserved_kinds).all():
            msg = f"method={name!r} got cells it may not impute (missing or structural)"
            raise ValueError(msg)
        cens = (status == BDL)[:, keep]
        with np.errstate(divide="ignore", invalid="ignore"):
            psi = (np.log(data.dl.to_numpy(dtype=float)) - base)[:, keep]
        psi = psi - np.finfo(float).eps  # strictly below the limit
        patterns: dict[bytes, list[int]] = {}
        for i in range(n):
            if unobs[i].any():
                patterns.setdefault(unobs[i].tobytes(), []).append(i)
        groups = []
        for rows in patterns.values():
            mis = unobs[rows[0]]
            if mis.all():
                msg = (
                    f"Rows {[data.values.index[i] for i in rows][:5]} have a "
                    f"single observed part; method={name!r} cannot estimate the "
                    "others"
                )
                raise ValueError(msg)
            groups.append((rows, np.flatnonzero(~mis), np.flatnonzero(mis)))
        return cls(
            data.values.index, data.values.columns, observed, pos, keep, base, xa,
            unobs, cens, psi, groups,
        )  # fmt: skip

    def start(
        self, data: CensoredData, init: str, frac: float, *, fill: bool = False
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Starting mean, covariance and alr matrix, its unobserved cells
        filled from a multiplicative replacement if *fill* (else NaN)."""
        ya = self.xa
        if init == "mult" or fill:
            ls = np.log(_mult_start(data, frac))
            ya = (ls - ls[:, [self.pos]])[:, self.keep]
        if init == "mult":
            M, C = ya.mean(axis=0), np.cov(ya, rowvar=False)
        else:
            d = self.d
            full = ~self.unobs.any(axis=1)
            M = np.nanmean(self.xa, axis=0)
            C = (
                np.cov(self.xa[full], rowvar=False)
                if full.sum() > 1
                else np.zeros((d, d))
            )
            if full.sum() <= d or np.linalg.matrix_rank(np.atleast_2d(C)) < d:
                msg = (
                    f"Singular starting covariance: {int(full.sum())} complete "
                    f"rows for {d} log-ratio coordinates; use init='mult'"
                )
                raise ValueError(msg)
        return M, np.atleast_2d(C), np.where(self.unobs, ya, self.xa)

    def values(self, Y: np.ndarray) -> pd.DataFrame:
        """Back from alr: imputed values for unobserved cells, NaN elsewhere."""
        D = self.observed.shape[1]
        full_log = np.repeat(self.base, D, axis=1)
        full_log[:, self.keep] = Y + self.base
        out = np.where(self.observed, np.nan, np.exp(full_log))
        return pd.DataFrame(out, index=self.index, columns=self.columns)


def _lrem_fit(
    prob: _AlrProblem,
    M: np.ndarray,
    C: np.ndarray,
    variance: str,
    tol: float,
    max_iter: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The lrEM iteration: completed alr matrix, mean and covariance."""
    n, d = prob.n, prob.d
    xa, cens, psi = prob.xa, prob.cens, prob.psi
    Y = xa.copy()
    for _ in range(max_iter):
        M_old, C_old = M, C
        V = np.zeros((d, d))
        for rows, o, m in prob.groups:
            b0, beta, resid = _regression(M, C, o, m)
            var = np.diag(resid)
            if (var <= 0).any():
                msg = (
                    "Degenerate conditional variance in the EM; the data may "
                    "have too few rows or collinear parts"
                )
                raise ValueError(msg)
            sig = np.sqrt(var)
            yhat = b0 + xa[np.ix_(rows, o)] @ beta
            c = cens[np.ix_(rows, m)]
            V[np.ix_(m, m)] += resid * len(rows)
            if c.any():
                z = (psi[np.ix_(rows, m)] - yhat) / sig
                ratio = _norm_pdf(z) / np.maximum(_norm_cdf(z), np.finfo(float).eps)
                yhat = np.where(c, yhat - sig * ratio, yhat)
                if variance == "truncated":
                    tvar = var * (1.0 - z * ratio - ratio**2)
                    V[m, m] += np.where(c, tvar - var, 0.0).sum(axis=0)
            Y[np.ix_(rows, m)] = yhat
        M = Y.mean(axis=0)
        dif = Y - M
        C = (dif.T @ dif + V) / (n - 1)
        if max(np.abs(M - M_old).max(), np.abs(C - C_old).max()) < tol:
            break
    else:
        warnings.warn(
            f"lrEM did not converge to tol={tol} in {max_iter} iterations",
            UserWarning,
            stacklevel=4,
        )
    return Y, M, C


# --- lrDA: MCMC data augmentation --------------------------------------------

# Acklam's rational approximation to the inverse normal CDF (relative error
# 1.15e-9), refined by one Halley step to full double precision.
_A = (-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
      1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00)  # fmt: skip
_B = (-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
      6.680131188771972e01, -1.328068155288572e01)  # fmt: skip
_C = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
      -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00)  # fmt: skip
_D = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00,
      3.754408661907416e00)  # fmt: skip


def _poly(coef: tuple[float, ...], x: np.ndarray) -> np.ndarray:
    out = np.zeros_like(x)
    for c in coef:
        out = out * x + c
    return out


def _ndtri(p: np.ndarray) -> np.ndarray:
    """Inverse of the standard normal CDF for 0 < p < 1."""
    p = np.asarray(p, dtype=float)
    x = np.empty_like(p)
    low, high = p < 0.02425, p > 1 - 0.02425
    mid = ~(low | high)
    q = p[mid] - 0.5
    r = q * q
    x[mid] = _poly(_A, r) * q / (_poly(_B, r) * r + 1.0)
    for sel, sign, pp in ((low, 1.0, p[low]), (high, -1.0, 1.0 - p[high])):
        q = np.sqrt(-2.0 * np.log(pp))
        x[sel] = sign * _poly(_C, q) / (_poly(_D, q) * q + 1.0)
    e = _norm_cdf(x) - p
    u = e * math.sqrt(2 * math.pi) * np.exp(0.5 * x * x)
    return x - u / (1.0 + 0.5 * x * u)


def _truncnorm_below(a: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Standard normal draws conditioned on ``X < a`` (elementwise).

    Inverse-CDF sampling where ``Phi(a)`` is not tiny; deep in the lower tail,
    Robert's (1995) exponential rejection sampler for ``-X > -a``.
    """
    a = np.asarray(a, dtype=float)
    out = np.empty_like(a)
    tail = a < -5.0
    if (~tail).any():
        u = rng.uniform(size=int((~tail).sum())) * _norm_cdf(a[~tail])
        out[~tail] = _ndtri(np.maximum(u, np.finfo(float).tiny))
    if tail.any():
        lo = -a[tail]
        alpha = 0.5 * (lo + np.sqrt(lo * lo + 4.0))
        res = np.empty_like(lo)
        todo = np.ones(lo.size, dtype=bool)
        while todo.any():
            k = int(todo.sum())
            t = lo[todo] + rng.exponential(size=k) / alpha[todo]
            ok = rng.uniform(size=k) <= np.exp(-0.5 * (t - alpha[todo]) ** 2)
            idx = np.flatnonzero(todo)[ok]
            res[idx] = t[ok]
            todo[idx] = False
        out[tail] = -res
    return out


def _inv_wishart(nu: float, S: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """One draw from the inverse Wishart ``IW(nu, S)`` (mean ``S / (nu - d - 1)``),
    by the Bartlett decomposition of ``W ~ Wishart(nu, S^-1)``, ``Sigma = W^-1``
    (Schafer 1997, eqs. 5.43-5.44; his ``W^-1(nu, S^-1)``)."""
    d = S.shape[0]
    L = np.linalg.cholesky(np.linalg.inv(S))
    A = np.tril(rng.standard_normal((d, d)), -1)
    A[np.diag_indices(d)] = np.sqrt(rng.chisquare(nu - np.arange(d)))
    LA = L @ A
    Sigma = np.linalg.inv(LA @ LA.T)
    return 0.5 * (Sigma + Sigma.T)


def lrda_values(
    data: CensoredData,
    *,
    m: int = 1,
    impute_missing: bool = False,
    init: LrdaInit = "lrem",
    burn_in: int = 500,
    thin: int = 100,
    frac: float = 0.65,
    rng: int | np.random.Generator | None = None,
) -> list[pd.DataFrame]:
    """Log-ratio data augmentation (lrDA): *m* imputations of the BDL (and
    missing) cells, drawn from a Markov chain.

    Data augmentation (Tanner & Wong 1987) replaces the E and M steps of lrEM
    by simulation (Palarea-Albaladejo & Martín-Fernández 2015, §3.2.2). With
    ``theta = (M, C)`` the mean and covariance of the alr coordinates (same
    coordinates and detection limits as `lrem_values`), each iteration has

    - I-step: draw the unobserved coordinates of every row given its observed
      ones under ``N(M, C)``. A BDL coordinate is drawn from the conditional
      normal truncated at its detection limit, a missing one from the
      untruncated conditional normal. When a row has several unobserved
      coordinates, they are drawn one after the other, each given all the
      others (a Gibbs sweep), so their joint distribution is respected.
    - P-step: draw ``theta`` from its posterior given the completed data under
      the non-informative prior ``p(M, C) ~ |C|^(-(d+1)/2)``:
      ``C ~ IW(n - 1, S)`` with ``S`` the sum of squares about the mean,
      then ``M ~ N(mean, C / n)`` (Schafer 1997, eqs. 5.18-5.20 and §5.4.2).

    The chain starts from the lrEM estimate (``init="lrem"``) or, as in lrEM, from the complete rows or a multiplicative
    replacement. After *burn_in* iterations one imputation is kept every *thin*
    iterations, to let the dependence between successive draws die out.

    Args:
        data: Classified data in one additive unit, no structural zeros.
        m: Number of imputations (P&M 2015 suggest about 5-10).
        impute_missing: Also impute missing (``"mar"``) cells.
        init: ``"lrem"`` (default), ``"complete"`` or ``"mult"``.
        burn_in, thin: Iterations before the first draw and between draws.
        frac: Fraction of the detection limit for the multiplicative start.
        rng: Seed or ``numpy.random.Generator``, for reproducible draws.

    Returns:
        *m* DataFrames of imputed values for the unobserved cells, NaN
        elsewhere.

    Raises:
        ValueError: As `lrem_values`, or for non-positive *m*, *thin* or a
            negative *burn_in*.
    """
    if init not in ("lrem", "complete", "mult"):
        msg = f"init must be 'lrem', 'complete' or 'mult', not {init!r}"
        raise ValueError(msg)
    for name, val, lo in (("m", m, 1), ("thin", thin, 1), ("burn_in", burn_in, 0)):
        if int(val) != val or val < lo:
            msg = f"{name} must be an integer >= {lo}, not {val!r}"
            raise ValueError(msg)
    gen = np.random.default_rng(rng)
    prob = _AlrProblem.build(data, impute_missing, "lrda")
    M, C, Y = prob.start(data, "mult" if init == "lrem" else init, frac, fill=True)
    if init == "lrem":
        Y, M, C = _lrem_fit(prob, M, C, "residual", 1e-8, 1000)
    n, d = prob.n, prob.d
    unobs, cens, psi = prob.unobs, prob.cens, prob.psi
    cols = [j for j in range(d) if unobs[:, j].any()]
    draws: list[pd.DataFrame] = []
    total = burn_in + m * thin
    for it in range(1, total + 1):
        # I-step: one Gibbs sweep over the unobserved coordinates
        P = np.linalg.inv(C)
        for j in cols:
            rows = unobs[:, j]
            pjj = P[j, j]
            if pjj <= 0:
                msg = "Degenerate covariance in lrDA; too few rows or collinear parts"
                raise ValueError(msg)
            sd = 1.0 / math.sqrt(pjj)
            dev = Y[rows] - M
            dev[:, j] = 0.0
            mu = M[j] - dev @ P[j] / pjj
            c = cens[rows, j]
            z = np.empty(mu.size)
            if c.any():
                z[c] = _truncnorm_below((psi[rows, j][c] - mu[c]) / sd, gen)
            if (~c).any():
                z[~c] = gen.standard_normal(int((~c).sum()))
            Y[rows, j] = mu + sd * z
        if it > burn_in and (it - burn_in) % thin == 0:
            draws.append(prob.values(Y.copy()))
        # P-step
        ybar = Y.mean(axis=0)
        dif = Y - ybar
        C = _inv_wishart(n - 1, dif.T @ dif, gen)
        M = ybar + np.linalg.cholesky(C / n) @ gen.standard_normal(d)
    return draws


_MODEL_METHODS = ("lrem", "lrda")


def _check_imputable(data: CensoredData, impute_missing: bool) -> None:
    status = data.status
    checks = [(SZ, "structural zeros", "amalgamate() or subcomposition() those parts")]
    if not impute_missing:
        checks.insert(
            0,
            (
                MAR,
                "missing values",
                (
                    "drop those rows (missing='drop_rows') or impute them with "
                    "method='lrem' or 'lrda' (missing='impute')"
                ),
            ),
        )
    for code, what, hint in checks:
        cols = list(status.columns[(status == code).any(axis=0)])
        if cols:
            msg = f"Cannot impute {what} in parts {cols}; {hint}"
            raise ValueError(msg)
    bdl = status == BDL
    no_dl = bdl & data.dl.isna()
    if no_dl.to_numpy().any():
        cols = list(status.columns[no_dl.any(axis=0)])
        msg = (
            f"BDL cells without a detection limit in parts {cols}; give dl= "
            "(number, mapping, DataFrame or 'min')"
        )
        raise ValueError(msg)
    share = bdl.mean(axis=0)
    heavy = list(share.index[share > _CENSORED_WARN])
    if heavy:
        warnings.warn(
            f"Parts {heavy} are censored in more than {_CENSORED_WARN:.0%} of "
            "rows; imputed values there are unreliable",
            UserWarning,
            stacklevel=4,
        )


def _complete(data: CensoredData, repl: pd.DataFrame) -> pd.DataFrame:
    """Observed values with the unobserved cells from *repl*; data closed to a
    constant are closed back to it."""
    observed = data.values.where(data.status == OBS)
    out = observed.fillna(repl)
    total = observed.sum(axis=1)
    if len(total) > 1 and np.allclose(total, total.mean(), rtol=0, atol=1e-10):
        out = out.div(out.sum(axis=1), axis=0) * total.mean()
    return out


def multiple_imputation(
    data: CensoredData,
    m: int = 5,
    *,
    impute_missing: bool = False,
    frac: float | None = None,
    **options: Any,
) -> list[pd.DataFrame]:
    """*m* completed data sets by lrDA (see `lrda_values`).

    Analyse each completed data set as usual and combine the *m* results with
    `rubin_pool`: the spread among them measures the uncertainty due to the
    censored (and missing) cells (P&M 2015, §3.2.2).

    Args:
        data: Classified data in one additive unit.
        m: Number of imputations.
        impute_missing: Impute missing cells too.
        frac: Fraction of the detection limit for the multiplicative start.
        **options: ``init``, ``burn_in``, ``thin``, ``rng`` of `lrda_values`.

    Returns:
        *m* DataFrames, observed values kept, closed data closed back.
    """
    _check_imputable(data, impute_missing)
    f = DEFAULT_FRAC["lrda"] if frac is None else float(frac)
    draws = lrda_values(data, m=m, impute_missing=impute_missing, frac=f, **options)
    return [_complete(data, repl) for repl in draws]


@dataclass(frozen=True)
class PooledEstimate:
    """Rubin's rules for *m* estimates of one (scalar or array) quantity
    (Rubin 1987, ch. 3; Schafer 1997, §4.3.2, eqs. 4.21-4.26, 4.29).

    Attributes:
        estimate: Mean of the *m* estimates, ``Q_bar`` (4.21).
        within: Mean of their variances, ``U_bar`` (4.22); NaN when none
            were given.
        between: Variance among the *m* estimates (``ddof=1``), ``B``
            (4.23), the part of the uncertainty due to the imputation.
        total: ``T = within + (1 + 1/m) * between`` (4.24); the ``between``
            term only when no variances were given.
        df: Degrees of freedom of the reference t distribution,
            ``(m - 1) * (1 + 1/r)**2`` (4.26); NaN without variances,
            infinite where ``B = 0``.
        r: Relative increase in variance due to the censored or missing
            values, ``(1 + 1/m) * B / U_bar`` (4.29); NaN without variances.
        m: Number of imputations.
    """

    estimate: Any
    within: Any
    between: Any
    total: Any
    df: Any
    r: Any
    m: int


def rubin_pool(
    estimates: Sequence[Any], variances: Sequence[Any] | None = None
) -> PooledEstimate:
    """Combine estimates from *m* imputed data sets by Rubin's rules.

    Works elementwise on numbers, arrays, Series or DataFrames of equal
    shape, e.g. one centre or one variation matrix per imputation. With the
    complete-data *variances*, ``estimate +- t(df) * sqrt(total)`` is the
    interval estimate (Schafer 1997, eq. 4.27).

    Args:
        estimates: The *m* estimates (at least 2).
        variances: Their sampling variances (squared standard errors), if
            known.
    """
    m = len(estimates)
    if m < 2:
        msg = "rubin_pool needs estimates from at least 2 imputations"
        raise ValueError(msg)
    if variances is not None and len(variances) != m:
        msg = f"{m} estimates but {len(variances)} variances"
        raise ValueError(msg)
    qbar = sum(estimates[1:], estimates[0]) / m
    b = sum(((q - qbar) ** 2 for q in estimates[1:]), (estimates[0] - qbar) ** 2) / (
        m - 1
    )
    if variances is None:
        return PooledEstimate(qbar, np.nan, b, (1 + 1 / m) * b, np.nan, np.nan, m)
    u = sum(variances[1:], variances[0]) / m
    r = (1 + 1 / m) * b / u
    with np.errstate(divide="ignore"):
        df = (m - 1) * (1 + 1 / r) ** 2
    return PooledEstimate(qbar, u, b, u + (1 + 1 / m) * b, df, r, m)


def replace_censored(
    data: CensoredData,
    method: Method = "mult",
    *,
    frac: float | None = None,
    impute_missing: bool = False,
    **options: Any,
) -> pd.DataFrame:
    """Replace BDL cells by positive values (see module docstring).

    *data* must be in one additive unit (scale it with `CensoredData.scaled`
    first). Observed cells keep their values, unless every row has the same
    total (closed data), which the multiplicative methods then restore.

    Args:
        data: Classified data.
        method: ``"mult"``, ``"lognormal"``, ``"additive"``, ``"lrem"`` or
            ``"lrda"`` (the geometric mean of the *m* imputations of
            `lrda_values`; *m* = 1 gives a single draw).
        frac: Fraction of the detection limit (``"lrem"``, ``"lrda"``: of
            the multiplicative start).
        impute_missing: Impute missing cells too (``"lrem"``, ``"lrda"``).
        **options: ``init``, ``variance``, ``tol``, ``max_iter`` of
            `lrem_values`; ``m``, ``init``, ``burn_in``, ``thin``, ``rng`` of
            `lrda_values`.

    Raises:
        ValueError: On missing values (unless imputed by ``"lrem"``) or
            structural zeros, BDL cells without a detection limit, or an
            unknown method.
    """
    if method not in ("mult", "lognormal", "additive", "lrem", "lrda"):
        msg = (
            "method must be 'mult', 'lognormal', 'additive', 'lrem' or 'lrda', "
            f"not {method!r}"
        )
        raise ValueError(msg)
    if impute_missing and method not in _MODEL_METHODS:
        msg = "Only method='lrem' or 'lrda' imputes missing values"
        raise ValueError(msg)
    if options and method not in _MODEL_METHODS:
        msg = f"Options {sorted(options)} apply to method='lrem' or 'lrda' only"
        raise ValueError(msg)
    _check_imputable(data, impute_missing)
    status = data.status
    bdl = status == BDL
    if method in _MODEL_METHODS:
        f = DEFAULT_FRAC[method] if frac is None else float(frac)
        if method == "lrem":
            repl = lrem_values(data, impute_missing=impute_missing, frac=f, **options)
        else:
            draws = lrda_values(data, impute_missing=impute_missing, frac=f, **options)
            # average in log-ratio coordinates: the
            # divisor is observed, so this is the geometric mean of the draws
            repl = np.exp(sum(np.log(x) for x in draws) / len(draws))
        return _complete(data, repl)
    if method == "lognormal":
        repl = _lognormal_values(data)
    else:
        f = DEFAULT_FRAC[method] if frac is None else float(frac)
        if not 0 < f < 1:
            msg = f"frac must be between 0 and 1, not {f}"
            raise ValueError(msg)
        repl = data.dl * f
    repl = repl.where(bdl)
    observed = data.values.where(~bdl)
    if method == "additive":
        return observed.fillna(repl)
    total = observed.sum(axis=1)
    added = repl.sum(axis=1)
    if (added >= total).any():
        rows = list(total.index[added >= total])[:5]
        msg = f"Replacements exceed the observed total in rows {rows}"
        raise ValueError(msg)
    out = observed.fillna(repl.div(1.0 - added / total, axis=0))
    if len(total) > 1 and np.allclose(total, total.mean(), rtol=0, atol=1e-10):
        out = out.div(out.sum(axis=1), axis=0) * total.mean()
    return out
