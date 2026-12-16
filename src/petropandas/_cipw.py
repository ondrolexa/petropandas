"""CIPW norm: the Standard Igneous Norm of Verma et al. (2003), vectorised over rows.

Every step takes moles of oxide from a pool and gives mineral moles back, so the mass of
each mineral is the sum of the (corrected) masses of the oxides it consumed and the norm
closes on the adjusted analysis by construction, not by rounding. The sequence of Verma
et al. (2003) is followed; Pruseth (2009) supplies the Fe partition equations and the last
resort for a silica deficiency (anorthite to larnite and corundum); the Middlemost (1989)
polygons are those of the R package shinyNORRRM (González-Guzmán et al., 2023).
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import Literal

import numpy as np
import pandas as pd

from petropandas._core import MW

FeAdjust = Literal["auto", "middlemost", "lemaitre", "ratio", "none"]

MAJORS = (
    "SiO2", "TiO2", "Al2O3", "Fe2O3", "FeO", "MnO", "MgO", "CaO", "Na2O", "K2O", "P2O5",
)  # fmt: skip
#: Minor components: oxides in wt%, and F, Cl, S as elements in wt%.
MINOR_OXIDES = ("CO2", "SO3")
MINOR_ELEMENTS = ("F", "Cl", "S")
#: Trace elements (ppm in a bulk-rock table) and the oxide they are recast to (Verma et al., 2003,
#: Table 2): element -> (oxide, cations per oxide).
TRACES = {
    "Zr": ("ZrO2", 1), "Ba": ("BaO", 1), "Sr": ("SrO", 1), "Rb": ("Rb2O", 2), "Cs": ("Cs2O", 2),
    "Li": ("Li2O", 2), "Ni": ("NiO", 1), "Co": ("CoO", 1), "Cr": ("Cr2O3", 2), "V": ("V2O3", 2),
}  # fmt: skip
TRACE_OXIDES = tuple(ox for ox, _ in TRACES.values())

#: Norm minerals of the output, in the order of the result columns. ``Ns`` and ``Ks``
#: (sodium and potassium metasilicate) are norm components without an IMA symbol; the symbols
#: of natrosilite and kushiroite that they resemble are different minerals.
MINERALS = (
    "Qz", "Zrn", "Or", "Ab", "An", "Lct", "Nph", "Kls", "Crn", "Aeg", "Ns", "Ks", "Di", "Hd",
    "Wo", "En", "Fs", "Fo", "Fa", "Lrn", "Chr", "Mag", "Hem", "Ilm", "Ttn", "Prv", "Rt", "Ap",
    "Flr", "Hl", "Thn", "Py", "Cal", "Nat",
)  # fmt: skip
NON_IMA = ("Ns", "Ks")
FREE = ("CO2", "SO3", "P2O5", "F", "Cl", "S", "Cr2O3")

_O = MW("O")
_MW_FE_RATIO = MW("Fe2O3") / (2 * MW("FeO"))  # 1.111348, total Fe as Fe2O3 per FeO
_MW_FEO_FRAC = 1 / _MW_FE_RATIO  # 0.899809

# Middlemost (1989) Fe2O3/FeO by TAS field, ported from shinyNORRRM's adjRock.R. Polygons are
# (SiO2, Na2O + K2O); where fields overlap on a shared edge the later one wins, as in the R code.
_TAS_FIELDS: tuple[tuple[str, float, tuple[tuple[float, float], ...]], ...] = (
    ("Rhyolite", 0.5, ((77, 0), (100, 0), (100, 25), (69, 25), (69, 8))),
    ("Phonolite", 0.5, ((57.6, 11.7), (69, 17.73), (30, 24.15))),
    ("Trachyte/Trachydacite", 0.5, ((63, 7), (69, 8), (69, 17.73), (57.6, 11.7))),
    ("Dacite", 0.4, ((63, 0), (77, 0), (69, 8), (63, 7))),
    ("Tephriphonolite", 0.4, ((53, 9.3), (57.6, 11.7), (52.5, 14), (48.4, 11.5))),
    ("Trachyandesite", 0.4, ((57, 5.9), (63, 7), (57.6, 11.7), (53, 9.3))),
    ("Andesite", 0.35, ((57, 0), (63, 0), (63, 7), (57, 5.9))),
    ("Phonotephrite", 0.35, ((49.4, 7.3), (53, 9.3), (48.4, 11.5), (45, 9.4))),
    ("Basaltic trachyandesite", 0.35, ((52, 5), (57, 5.9), (53, 9.3), (49.4, 7.3))),
    ("Basaltic andesite", 0.3, ((52, 0), (57, 0), (57, 5.9), (52, 5))),
    ("Tephrite/Basanite", 0.3, ((41, 6), (41, 7), (45, 9.4), (49.4, 7.3), (47, 6))),
    ("Trachybasalt", 0.3, ((45, 5), (52, 5), (49.4, 7.3))),
    ("Basalt", 0.2, ((45, 0), (45, 5), (52, 5), (52, 0))),
    ("Tephrite/Basanite", 0.2, ((41, 3), (41, 6), (47, 6), (45, 5), (45, 3))),
    ("Picrobasalt", 0.15, ((41, 0), (45, 0), (45, 3), (41, 3))),
    ("Foidite", 0.4, ((46, 10), (52.5, 14), (30, 24.15), (0, 24.15), (0, 10))),
    ("Foidite", 0.3, ((0, 10), (46, 10), (41, 7), (0, 7))),
    ("Foidite", 0.2, ((0, 7), (41, 7), (41, 3), (0, 3))),
    ("Foidite", 0.15, ((0, 0), (41, 0), (41, 3), (0, 3))),
)  # fmt: skip


def _in_polygon(
    x: np.ndarray, y: np.ndarray, poly: Sequence[tuple[float, float]]
) -> np.ndarray:
    """Boolean mask of the points inside *poly* or on its boundary (ray casting)."""
    inside = np.zeros(x.shape, dtype=bool)
    on_edge = np.zeros(x.shape, dtype=bool)
    k = len(poly)
    for i in range(k):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % k]
        cross = (x - x1) * (y2 - y1) - (y - y1) * (x2 - x1)
        within = (
            (np.minimum(x1, x2) - 1e-9 <= x)
            & (x <= np.maximum(x1, x2) + 1e-9)
            & (np.minimum(y1, y2) - 1e-9 <= y)
            & (y <= np.maximum(y1, y2) + 1e-9)
        )
        on_edge |= (np.abs(cross) <= 1e-9) & within
        if y1 != y2:
            crosses = ((y1 > y) != (y2 > y)) & (
                x < (x2 - x1) * (y - y1) / (y2 - y1) + x1
            )
            inside ^= crosses
    return inside | on_edge


def middlemost_fe_ratio(sio2: np.ndarray, alkalis: np.ndarray) -> np.ndarray:
    """Fe₂O₃/FeO of Middlemost (1989) from the TAS field (NaN outside every field).

    Args:
        sio2: SiO₂ in wt% on a volatile-free basis.
        alkalis: Na₂O + K₂O in the same basis.
    """
    sio2 = np.asarray(sio2, float)
    alkalis = np.asarray(alkalis, float)
    ratio = np.full(sio2.shape, np.nan)
    for _, r, poly in _TAS_FIELDS:
        ratio[_in_polygon(sio2, alkalis, poly)] = r
    return ratio


def lemaitre_fe_ratio(
    sio2: np.ndarray, alkalis: np.ndarray, volcanic: np.ndarray | bool = True
) -> np.ndarray:
    """Fe₂O₃/FeO of Le Maitre (1976) from SiO₂ and Na₂O + K₂O (wt%, volatile-free).

    The published regression gives FeO/(FeO + Fe₂O₃) of the partitioned pair (in mass).
    """
    s = np.asarray(sio2, float)
    a = np.asarray(alkalis, float)
    feo_share = np.where(
        volcanic, 0.93 - 0.0042 * s - 0.022 * a, 0.88 - 0.0016 * s - 0.027 * a
    )
    feo_share = np.clip(feo_share, 1e-6, 1.0)
    return (1 - feo_share) / feo_share


def partition_iron(
    fe2o3: np.ndarray, feo: np.ndarray, ratio: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Split the total iron into Fe₂O₃ and FeO with a given mass ratio Fe₂O₃/FeO (Pruseth, 2009).

    Rows with a NaN *ratio* are returned unchanged.
    """
    total = fe2o3 + feo * _MW_FE_RATIO  # all iron as Fe2O3
    new_feo = total / (1 + ratio * _MW_FEO_FRAC) * _MW_FEO_FRAC
    new_fe2o3 = total - total / (1 + ratio * _MW_FEO_FRAC)
    ok = np.isfinite(ratio)
    return np.where(ok, new_fe2o3, fe2o3), np.where(ok, new_feo, feo)


def collect_inputs(
    plain: pd.DataFrame, trace: pd.DataFrame, minor: bool = True
) -> pd.DataFrame:
    """Gather the wt% columns of the norm into one frame.

    Args:
        plain: Analysis in wt%; columns without a recorded unit are wt%. Source of the oxides and
            of F, Cl and S.
        trace: The same analysis with bare element columns read as ppm (the ``df.bulk``
            convention). Source of the trace elements.
        minor: Also take CO₂, SO₃, F, Cl, S and the trace elements (Option B of Verma et al.).

    Returns:
        Frame with the major oxides, then (with *minor*) CO₂, SO₃, F, Cl, S and the trace elements
        recast to oxides; absent columns are zero.
    """
    idx = plain.index

    def get(frame: pd.DataFrame, name: str) -> np.ndarray:
        if name not in frame.columns:
            return np.zeros(len(idx))
        return pd.to_numeric(frame[name], errors="coerce").fillna(0.0).to_numpy(float)

    out = {c: get(plain, c) for c in MAJORS}
    if minor:
        for c in (*MINOR_OXIDES, *MINOR_ELEMENTS):
            out[c] = get(plain, c)
        for el, (ox, n) in TRACES.items():
            direct = get(plain, ox)
            from_el = get(trace, el) * MW(ox) / (n * MW(el))
            out[ox] = np.where(direct > 0, direct, from_el)
    return pd.DataFrame(out, index=idx)


def _flag(value, n: int, allowed: Sequence[str], name: str) -> np.ndarray:
    """A scalar or per-row option as an array of length *n*, checked against *allowed*."""
    arr = np.asarray(value, dtype=object)
    if arr.ndim == 0:
        arr = np.full(n, arr.item(), dtype=object)
    if arr.shape != (n,):
        msg = (
            f"{name} must be a single value or one per row ({n}), got shape {arr.shape}"
        )
        raise ValueError(msg)
    arr = np.char.lower(arr.astype(str))
    bad = sorted(set(arr) - set(allowed))
    if bad:
        msg = f"{name} must be one of {list(allowed)}, got {bad}"
        raise ValueError(msg)
    return arr


def _share(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    return np.divide(num, den, out=np.zeros_like(num, dtype=float), where=den > 0)


def cipw_norm(
    inp: pd.DataFrame,
    *,
    fe_adjust: FeAdjust = "auto",
    rock="volcanic",
    fe_ratio=None,
    normalize: bool = True,
    carbonate="calcite",
    group: bool = False,
    details: bool = False,
) -> pd.DataFrame:
    """CIPW norm of the analyses in *inp* (see `collect_inputs`), in wt%.

    Args:
        inp: Oxides and minor components in wt% (output of `collect_inputs`).
        fe_adjust: ``"auto"`` keeps measured FeO and Fe₂O₃ where both are present and partitions
            the iron of the other rows with Middlemost (1989); ``"middlemost"``, ``"lemaitre"``
            and ``"ratio"`` (fixed *fe_ratio*) partition every row; ``"none"`` uses the analysis.
        rock: ``"volcanic"`` or ``"plutonic"`` (one value or one per row), for ``"lemaitre"``.
        fe_ratio: Fe₂O₃/FeO by mass for ``fe_adjust="ratio"`` (a number or one per row).
        normalize: Recalculate the components to 100 wt% (anhydrous) before the norm.
        carbonate: ``"calcite"`` (CO₂ as CaCO₃), ``"natrite"`` (Na₂CO₃ first, then calcite) or
            ``"free"`` (CO₂ left over); one value or one per row.
        group: Report ``Cpx`` (Di + Hd), ``Opx`` (En + Fs) and ``Ol`` (Fo + Fa).
        details: Add the free components, ``Free_O``, the adjusted sum and the mass-balance
            ``Closure``.

    Returns:
        DataFrame indexed like *inp*: minerals in wt% and ``Total`` (their sum). Rows without
        SiO₂ or with no major oxides are NaN.
    """
    n = len(inp)
    zero = np.zeros(n)

    def col(name: str) -> np.ndarray:
        return inp[name].to_numpy(float) if name in inp.columns else zero.copy()

    volcanic = _flag(rock, n, ("volcanic", "plutonic"), "rock") == "volcanic"
    carb = _flag(carbonate, n, ("calcite", "natrite", "free"), "carbonate")
    if fe_adjust not in ("auto", "middlemost", "lemaitre", "ratio", "none"):
        msg = f"fe_adjust must be auto, middlemost, lemaitre, ratio or none, not {fe_adjust!r}"
        raise ValueError(msg)

    c = {k: col(k) for k in (*MAJORS, *MINOR_OXIDES, *MINOR_ELEMENTS, *TRACE_OXIDES)}
    majors_sum = sum(c[k] for k in MAJORS)
    valid = (c["SiO2"] > 0) & (majors_sum > 0)
    if not valid.all():
        warnings.warn(
            f"{int((~valid).sum())} analyses have no SiO2 or no major oxides; their norm is NaN",
            UserWarning,
            stacklevel=3,
        )

    # --- iron: Fe3+/Fe2+ of the anhydrous analysis --------------------------------------
    with np.errstate(divide="ignore", invalid="ignore"):
        basis = sum(c.values())
        scale100 = np.where(basis > 0, 100.0 / basis, 0.0)
        sio2_100 = c["SiO2"] * scale100
        alk_100 = (c["Na2O"] + c["K2O"]) * scale100

        if fe_adjust == "none":
            ratio = np.full(n, np.nan)
        elif fe_adjust == "ratio":
            if fe_ratio is None:
                msg = 'fe_adjust="ratio" needs fe_ratio (Fe2O3/FeO by mass)'
                raise ValueError(msg)
            ratio = np.broadcast_to(np.asarray(fe_ratio, float), (n,)).copy()
        elif fe_adjust == "lemaitre":
            ratio = lemaitre_fe_ratio(sio2_100, alk_100, volcanic)
        else:
            ratio = middlemost_fe_ratio(sio2_100, alk_100)
            need = valid & ((c["FeO"] > 0) | (c["Fe2O3"] > 0))
            if fe_adjust == "auto":
                need &= ~((c["FeO"] > 0) & (c["Fe2O3"] > 0))
            lost = need & ~np.isfinite(ratio)
            if lost.any():
                warnings.warn(
                    f"{int(lost.sum())} analyses plot outside the TAS fields of Middlemost (1989); "
                    "the iron of those rows is partitioned with Le Maitre (1976)",
                    UserWarning,
                    stacklevel=3,
                )
                ratio = np.where(
                    lost, lemaitre_fe_ratio(sio2_100, alk_100, volcanic), ratio
                )
            if fe_adjust == "auto":
                ratio = np.where(need, ratio, np.nan)
        c["Fe2O3"], c["FeO"] = partition_iron(c["Fe2O3"], c["FeO"], ratio)

        # --- anhydrous recalculation ----------------------------------------------------
        total = sum(c[k] for k in c)
        if normalize:
            f = np.where(total > 0, 100.0 / total, 0.0)
            c = {k: v * f for k, v in c.items()}
        total = sum(c[k] for k in c)
        fe_ratio_out = np.where(c["FeO"] > 0, c["Fe2O3"] / c["FeO"], np.nan)

    # --- moles, with the minor oxides merged into their major partner ---------------------
    def mol(oxide: str, wt: np.ndarray) -> np.ndarray:
        return wt / MW(oxide)

    groups = {
        "FeO": (("FeO", "FeO"), ("MnO", "MnO"), ("NiO", "NiO"), ("CoO", "CoO")),
        "CaO": (("CaO", "CaO"), ("BaO", "BaO"), ("SrO", "SrO")),
        "K2O": (("K2O", "K2O"), ("Rb2O", "Rb2O"), ("Cs2O", "Cs2O")),
        "Na2O": (("Na2O", "Na2O"), ("Li2O", "Li2O")),
        "Cr2O3": (("Cr2O3", "Cr2O3"), ("V2O3", "V2O3")),
    }
    N: dict[str, np.ndarray] = {}  # moles of each pool
    W: dict[str, np.ndarray] = {}  # corrected molecular weight of each pool's oxide
    for head, members in groups.items():
        moles = sum(mol(ox, c[col_]) for ox, col_ in members)
        mass = sum(c[col_] for _, col_ in members)
        N[head] = moles
        W[head] = np.where(moles > 0, _share(mass, moles), MW(head))
    for ox in ("SiO2", "TiO2", "Al2O3", "Fe2O3", "MgO", "P2O5", "ZrO2", "CO2", "SO3"):
        N[ox] = mol(ox, c[ox])
        W[ox] = np.full(n, MW(ox))
    for el in MINOR_ELEMENTS:  # atoms
        N[el] = c[el] / MW(el)
    mw_f, mw_cl, mw_s = MW("F"), MW("Cl"), MW("S")

    # --- allocation -----------------------------------------------------------------------
    def take(a: np.ndarray, b: np.ndarray):
        m = np.minimum(a, b)
        return m, a - m, b - m

    si_free = N["SiO2"]
    ti, al, fe3, fe2, mg, ca = (
        N["TiO2"],
        N["Al2O3"],
        N["Fe2O3"],
        N["FeO"],
        N["MgO"],
        N["CaO"],
    )
    na, k, cr = N["Na2O"], N["K2O"], N["Cr2O3"]
    p, f_at, cl_at, s_at = N["P2O5"], N["F"], N["Cl"], N["S"]
    co2, so3, zr = N["CO2"], N["SO3"], N["ZrO2"]
    o_free = zero.copy()  # moles of O released (F, Cl, S replace O of an oxide)

    n_zrn = zr
    # apatite: 3CaO.P2O5.(1/3)CaO, or 3CaO.P2O5.(1/3)CaF2 as far as F goes
    p_used = np.minimum(p, 0.3 * ca)
    p_free = p - p_used
    ca = ca - p_used * 10 / 3
    n_ap_f = np.minimum(p_used, 1.5 * f_at)
    n_ap_o = p_used - n_ap_f
    f_at = f_at - n_ap_f * 2 / 3
    o_free = o_free + n_ap_f / 3
    # fluorite, halite, thenardite, pyrite
    n_flr = np.minimum(f_at / 2, ca)
    ca, f_at = ca - n_flr, f_at - 2 * n_flr
    o_free = o_free + n_flr
    n_hl = np.minimum(cl_at, 2 * na)
    na, cl_at = na - n_hl / 2, cl_at - n_hl
    o_free = o_free + n_hl / 2
    n_thn, so3, na = take(so3, na)
    n_py = np.minimum(s_at / 2, fe2)
    fe2, s_at = fe2 - n_py, s_at - 2 * n_py
    o_free = o_free + n_py
    # carbonates
    n_nat = np.where(carb == "natrite", np.minimum(co2, na), 0.0)
    na, co2 = na - n_nat, co2 - n_nat
    n_cal = np.where(carb != "free", np.minimum(co2, ca), 0.0)
    ca, co2 = ca - n_cal, co2 - n_cal
    # chromite, ilmenite
    n_chr, cr, fe2 = take(cr, fe2)
    n_ilm, ti, fe2 = take(ti, fe2)
    # feldspars and feldspathoid precursors
    n_or, k, al = take(k, al)
    n_ks = k  # K2O left after Al2O3 is gone: K2SiO3
    n_ab, na, al = take(na, al)
    n_aeg, na, fe3 = take(na, fe3)
    n_ns = na  # Na2O left: Na2SiO3
    n_an, ca, al = take(ca, al)
    n_crn = al
    n_ttn, ti, ca = take(ti, ca)
    n_rt = ti
    n_mag, fe3, fe2 = take(fe3, fe2)
    n_hem = fe3
    # (Mg,Fe)O shares one Mg/(Mg+Fe) for all the mafic silicates
    mf = mg + fe2
    fm = _share(mg, mf)
    n_di, ca, mf = take(ca, mf)
    n_wo = ca
    n_hy = mf
    n_ol = zero.copy()
    n_prv = zero.copy()
    n_nph = zero.copy()
    n_lct = zero.copy()
    n_kls = zero.copy()
    n_lrn = zero.copy()

    silica = (
        n_zrn + 6 * n_or + n_ks + 6 * n_ab + 4 * n_aeg + n_ns + 2 * n_an + n_ttn
        + 2 * n_di + n_wo + n_hy
    )  # fmt: skip
    qz_signed = si_free - silica
    deficit = np.maximum(-qz_signed, 0.0)

    # --- silica deficiency: Verma et al. (2003) steps, then anorthite -> larnite + corundum ---
    x = np.minimum(n_hy, 2 * deficit)  # 2 MSiO3 -> M2SiO4 + SiO2
    n_hy, n_ol, deficit = n_hy - x, n_ol + x / 2, deficit - x / 2
    x = np.minimum(n_ttn, deficit)  # CaTiSiO5 -> CaTiO3 + SiO2
    n_ttn, n_prv, deficit = n_ttn - x, n_prv + x, deficit - x
    x = np.minimum(n_ab, deficit / 4)  # Ab -> Nph + 4 SiO2
    n_ab, n_nph, deficit = n_ab - x, n_nph + x, deficit - 4 * x
    x = np.minimum(n_or, deficit / 2)  # Or -> Lct + 2 SiO2
    n_or, n_lct, deficit = n_or - x, n_lct + x, deficit - 2 * x
    x = np.minimum(n_wo, 2 * deficit)  # 2 CaSiO3 -> Ca2SiO4 + SiO2
    n_wo, n_lrn, deficit = n_wo - x, n_lrn + x / 2, deficit - x / 2
    x = np.minimum(n_di, deficit)  # CaMSi2O6 -> 1/2 Ca2SiO4 + 1/2 M2SiO4 + SiO2
    n_di, n_lrn, n_ol, deficit = n_di - x, n_lrn + x / 2, n_ol + x / 2, deficit - x
    x = np.minimum(n_lct, deficit / 2)  # Lct -> Kls + 2 SiO2
    n_lct, n_kls, deficit = n_lct - x, n_kls + x, deficit - 2 * x
    x = np.minimum(
        n_an, deficit * 2 / 3
    )  # 2 An -> Ca2SiO4 + 2 Al2O3 + 3 SiO2 (Pruseth, 2009)
    n_an, n_lrn, n_crn, deficit = n_an - x, n_lrn + x / 2, n_crn + x, deficit - 1.5 * x
    n_qz = np.maximum(qz_signed, 0.0)

    # --- masses ---------------------------------------------------------------------------
    w_si, w_ti, w_al, w_fe3 = W["SiO2"], W["TiO2"], W["Al2O3"], W["Fe2O3"]
    w_fe2, w_mg, w_ca, w_na, w_k = W["FeO"], W["MgO"], W["CaO"], W["Na2O"], W["K2O"]
    m = {
        "Qz": n_qz * w_si,
        "Zrn": n_zrn * (W["ZrO2"] + w_si),
        "Or": n_or * (w_k + w_al + 6 * w_si),
        "Ab": n_ab * (w_na + w_al + 6 * w_si),
        "An": n_an * (w_ca + w_al + 2 * w_si),
        "Lct": n_lct * (w_k + w_al + 4 * w_si),
        "Nph": n_nph * (w_na + w_al + 2 * w_si),
        "Kls": n_kls * (w_k + w_al + 2 * w_si),
        "Crn": n_crn * w_al,
        "Aeg": n_aeg * (w_na + w_fe3 + 4 * w_si),
        "Ns": n_ns * (w_na + w_si),
        "Ks": n_ks * (w_k + w_si),
        "Wo": n_wo * (w_ca + w_si),
        "Lrn": n_lrn * (2 * w_ca + w_si),
        "Chr": n_chr * (w_fe2 + W["Cr2O3"]),
        "Mag": n_mag * (w_fe2 + w_fe3),
        "Hem": n_hem * w_fe3,
        "Ilm": n_ilm * (w_fe2 + w_ti),
        "Ttn": n_ttn * (w_ca + w_ti + w_si),
        "Prv": n_prv * (w_ca + w_ti),
        "Rt": n_rt * w_ti,
        "Ap": n_ap_o * (10 / 3 * w_ca + W["P2O5"])
        + n_ap_f * (10 / 3 * w_ca + W["P2O5"] + 2 / 3 * mw_f - _O / 3),
        "Flr": n_flr * (w_ca + 2 * mw_f - _O),
        "Hl": n_hl * (w_na / 2 + mw_cl - _O / 2),
        "Thn": n_thn * (w_na + W["SO3"]),
        "Py": n_py * (w_fe2 + 2 * mw_s - _O),
        "Cal": n_cal * (w_ca + W["CO2"]),
        "Nat": n_nat * (w_na + W["CO2"]),
    }
    # Mg/Fe members: Di/Hd (CaMSi2O6), Hy -> En/Fs (MSiO3), Ol -> Fo/Fa (M2SiO4)
    di_m, hy_m, ol_m = w_ca + w_si * 2, w_si, w_si
    m["Di"] = n_di * fm * (di_m + w_mg)
    m["Hd"] = n_di * (1 - fm) * (di_m + w_fe2)
    m["En"] = n_hy * fm * (hy_m + w_mg)
    m["Fs"] = n_hy * (1 - fm) * (hy_m + w_fe2)
    m["Fo"] = n_ol * fm * (ol_m + 2 * w_mg)  # n_ol counts M2SiO4 units
    m["Fa"] = n_ol * (1 - fm) * (ol_m + 2 * w_fe2)

    ok = valid
    minerals = np.column_stack([np.where(ok, m[name], np.nan) for name in MINERALS])
    res = pd.DataFrame(minerals, index=inp.index, columns=list(MINERALS))

    free = {
        "CO2": co2 * W["CO2"],
        "SO3": so3 * W["SO3"],
        "P2O5": p_free * W["P2O5"],
        "F": f_at * mw_f,
        "Cl": cl_at * mw_cl,
        "S": s_at * mw_s,
        "Cr2O3": cr * W["Cr2O3"],
    }
    if group:
        res["Cpx"] = res.pop("Di") + res.pop("Hd")
        res["Opx"] = res.pop("En") + res.pop("Fs")
        res["Ol"] = res.pop("Fo") + res.pop("Fa")
    res = res.loc[:, (res.fillna(0) != 0).any(axis=0)]
    res["Total"] = np.where(ok, np.nansum(res.to_numpy(), axis=1), np.nan)

    if details:
        free_sum = sum(free.values())
        def_mass = deficit * w_si
        res["Fe_ratio"] = np.where(ok, fe_ratio_out, np.nan)
        for name, val in free.items():
            if (val > 0).any():
                res[f"Free_{name}"] = np.where(ok, val, np.nan)
        res["Free_O"] = np.where(ok, o_free * _O, np.nan)
        res["DefSiO2"] = np.where(ok, def_mass, np.nan)
        res["Sum_adj"] = np.where(ok, total, np.nan)
        res["Closure"] = np.where(
            ok, res["Total"] + free_sum + o_free * _O - def_mass - total, np.nan
        )
    return res
