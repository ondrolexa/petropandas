"""Activity models shared by the net-transfer barometers of garnet assemblages.

All functions are vectorised numpy on arrays of cations or mole fractions and take the temperature in K.

* ``garnet_activities_gs1984``: Ca-Mg-Fe-Mn garnet,
  the Wohl form of Ganguly and Saxena (1984, Appendix A) with their Table 2 binary parameters and no ternary
  terms (as Perkins and Chipera 1985 use it); activities of the end members are ``(X gamma)^3``.
* ``plagioclase_an_newton1983``: anorthite activity
  of plagioclase, eqs. 5 and 6 of Perkins and Chipera (1985), after Newton (1983).
* ``opx_two_site_activities``: ideal two-site
  enstatite and ferrosilite activities of orthopyroxene (Wood and Banno 1973, eqs. 24-25).
* `holdaway_garnet_polynomials` and `holdaway_plagioclase_polynomials`: the Margules polynomials of the AV garnet
  model of Holdaway (2000) and of plagioclase, as coded in the workbook of Wu et al. (2004); used by Holdaway (2000)
  and Wu et al. (2004).
* `white_mica_site_variables`, `white_mica_activities_ch2002` and `garnet_py_alm_ch2002`: the white-mica
  mixing model of Coggon and Holland (2002, appendix) and the garnet activities used with it.
* `KM_A5` to `KM_A7`: the garnet Margules terms of Kaneko and Miyano (2004), Appendix A5-A7, per cation site.
"""

from __future__ import annotations

import numpy as np

R_CAL = 1.9872  # cal/(mol K), assumed (not printed in the papers that use these models)

_CA, _MG, _FE, _MN = 0, 1, 2, 3


def _wmat(t: np.ndarray) -> list[list[np.ndarray | float]]:
    """Binary Margules parameters (cal) of Ganguly and Saxena (1984) Table 2; ``w[i][j]`` is ``W_i(j)``.

    The entropy term ``-1.5 T`` sits on both directions of every Ca binary (it reproduces the ``-3.0 T`` of the
    printed Appendix A.3); the Mn binaries other than Mg-Mn are zero, an assumption of the vault check that only
    matters through ``X_Mn`` (0.02-0.09 in the Perkins and Chipera samples).
    """
    w: list[list[np.ndarray | float]] = [[0.0] * 4 for _ in range(4)]
    w[_CA][_MG] = 4047.0 - 1.5 * t
    w[_MG][_CA] = 1000.0 - 1.5 * t
    w[_CA][_FE] = -630.0 - 1.5 * t
    w[_FE][_CA] = 4620.0 - 1.5 * t
    w[_FE][_MG] = 200.0
    w[_MG][_FE] = 2500.0
    w[_MG][_MN] = w[_MN][_MG] = 3000.0
    return w


def _rt_ln_gamma(i: int, x: list[np.ndarray], t: np.ndarray) -> np.ndarray:
    """``RT ln gamma_i`` of the Wohl form for component ``i`` with the other three components, all ternary C = 0."""
    w = _wmat(t)
    others = [j for j in range(4) if j != i]
    s = 0.0
    for j in others:
        s = s + x[j] ** 2 * (w[i][j] + 2 * x[i] * (w[j][i] - w[i][j]))
    for a in range(3):
        for b in range(a + 1, 3):
            j, k = others[a], others[b]
            s = s + x[j] * x[k] * (
                0.5 * ((w[j][i] + w[i][j] + w[k][i] + w[i][k]) - w[j][k] - w[k][j])
                + x[i] * ((w[j][i] - w[i][j]) + (w[k][i] - w[i][k]))
                + (x[j] - x[k]) * (w[j][k] - w[k][j])
            )
    j, k, m = others
    return s + 2 * x[j] * x[k] * x[m] * (w[m][j] - w[j][m])


def garnet_activities_gs1984(
    ca: np.ndarray,
    mg: np.ndarray,
    fe: np.ndarray,
    mn: np.ndarray,
    t_k: np.ndarray | float,
) -> dict[str, np.ndarray]:
    """End-member activities of Ca-Mg-Fe-Mn garnet, ``(X gamma)^3``, from cations per formula unit.

    Args:
        ca, mg, fe, mn: Cations (or any proportional amounts) of Ca, Mg, Fe²⁺ and Mn on the X site.
        t_k: Temperature in K.

    Returns:
        ``{"Gr": ..., "Py": ..., "Alm": ..., "Sps": ...}``, the activities of grossular, pyrope, almandine
        and spessartine.

    Examples:
        >>> from petropandas.thermobaro._activities import garnet_activities_gs1984
        >>> a = garnet_activities_gs1984(0.05, 0.30, 0.60, 0.05, 973.15)
        >>> a["Py"]
    """
    ca, mg, fe, mn = (np.asarray(v, dtype=float) for v in (ca, mg, fe, mn))
    tot = ca + mg + fe + mn
    x = [ca / tot, mg / tot, fe / tot, mn / tot]
    t = np.asarray(t_k, dtype=float)
    out = {}
    for name, i in (("Gr", _CA), ("Py", _MG), ("Alm", _FE), ("Sps", _MN)):
        gamma = np.exp(_rt_ln_gamma(i, x, t) / (R_CAL * t))
        out[name] = (x[i] * gamma) ** 3
    return out


def plagioclase_an_newton1983(x_an: np.ndarray, t_k: np.ndarray | float) -> np.ndarray:
    """Anorthite activity ``a_An = gamma X_An (1 + X_An)^2 / 4`` with ``T ln gamma = X_Ab^2 (1032 + 4727 X_An)``.

    Eqs. 5 and 6 of Perkins and Chipera (1985), after Newton (1983); ``X_Ab = 1 - X_An`` (Or is neglected).

    Args:
        x_an: Anorthite mole fraction.
        t_k: Temperature in K.

    Returns:
        The anorthite activity.

    Examples:
        >>> plagioclase_an_newton1983(0.3, 973.15)
    """
    x_an = np.asarray(x_an, dtype=float)
    ln_g = (1.0 - x_an) ** 2 * (1032.0 + 4727.0 * x_an) / np.asarray(t_k, dtype=float)
    return np.exp(ln_g) * x_an * (1.0 + x_an) ** 2 / 4.0


def opx_two_site_activities(
    ca: np.ndarray,
    na: np.ndarray,
    mn: np.ndarray,
    al_vi: np.ndarray,
    cr: np.ndarray,
    ti: np.ndarray,
    fe3: np.ndarray,
    mg: np.ndarray,
    fe2: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Ideal two-site activities of enstatite and ferrosilite, ``(a_En, a_Fs)``, from cations per 6 oxygens.

    Ca, Na and Mn block M2; Al(VI), Cr, Ti and Fe³⁺ block M1; Mg and Fe²⁺ share what is left at one
    Mg/(Mg + Fe²⁺), so ``a_En = pool1 pool2 X_Mg^2`` and ``a_Fs = pool1 pool2 X_Fe^2`` (Wood and Banno 1973,
    eqs. 24-25; an idealised activity, not a thermodynamic one).

    Args:
        ca, na, mn: Cations on M2 (per 6 oxygens) that block that site.
        al_vi, cr, ti, fe3: Cations on M1 that block that site (Al(VI) is Al - (2 - Si)).
        mg, fe2: Mg and Fe²⁺, shared by what is left of both sites at one Mg/(Mg + Fe²⁺).

    Returns:
        ``(a_En, a_Fs)``, the ideal activities of enstatite and ferrosilite.
    """
    pool2 = 1.0 - ca - na - mn
    pool1 = 1.0 - al_vi - cr - ti - fe3
    x_mg = mg / (mg + fe2)
    return pool1 * pool2 * x_mg**2, pool1 * pool2 * (1.0 - x_mg) ** 2


def holdaway_garnet_polynomials(alm, pyr, gro, sps):
    """Margules polynomials of the AV garnet model of Holdaway (2000), as coded in the workbook of Wu et al. (2004).

    ``a`` is in J/K, ``b`` in J/bar and ``c`` in J (the entropy, volume and enthalpy parts of the excess terms of
    Fe, Mg and Ca); ``alm``, ``pyr``, ``gro``, ``sps`` are the mole fractions of Fe, Mg, Ca and Mn. Transcribed by
    program from the authors' spreadsheet (columns BL-BV) and checked there to 1e-10 (relative).

    Args:
        alm, pyr, gro, sps: Mole fractions of almandine (Fe), pyrope (Mg), grossular (Ca) and spessartine (Mn),
            scalars or arrays.

    Returns:
        Dict with the nine polynomials ``Fea, Feb, Fec, Mga, Mgb, Mgc, Caa, Cab, Cac``: the ``a`` terms in J/K, the
        ``b`` terms in J/bar and the ``c`` terms in J, for Fe, Mg and Ca.
    """
    Fea = (
        5.993 * pyr * pyr
        - 9.67 * gro * gro
        - 11.006 * alm * pyr
        + 0.674 * alm * gro
        - 9.5725 * pyr * gro
        - 22.765 * pyr * sps
        - 4.6665 * gro * sps
        + 11.006 * alm * alm * pyr
        - 0.674 * alm * alm * gro
        - 11.986 * pyr * pyr * alm
        + 37.966 * pyr * pyr * gro
        + 46.02 * pyr * pyr * sps
        + 19.34 * gro * gro * alm
        + 25.746 * gro * gro * pyr
        + 46.02 * sps * sps * pyr
        + 19.145 * alm * pyr * gro
        + 45.53 * alm * pyr * sps
        + 9.333 * alm * gro * sps
        + 77.876 * pyr * gro * sps
    )
    Feb = (
        -0.034 * pyr * pyr
        + 0.135 * gro * gro
        + 0.024 * sps * sps
        + 0.1 * alm * pyr
        + 0.08 * alm * gro
        + 0.048 * alm * sps
        - 0.0515 * pyr * gro
        + 0.07 * pyr * sps
        + 0.1765 * gro * sps
        - 0.1 * alm * alm * pyr
        - 0.08 * alm * alm * gro
        - 0.048 * alm * alm * sps
        + 0.068 * pyr * pyr * alm
        - 0.136 * pyr * pyr * gro
        - 0.076 * pyr * pyr * sps
        - 0.27 * gro * gro * alm
        - 0.28 * gro * gro * pyr
        - 0.13 * gro * gro * sps
        - 0.048 * sps * sps * alm
        - 0.076 * sps * sps * pyr
        - 0.13 * sps * sps * gro
        + 0.103 * alm * pyr * gro
        - 0.14 * alm * pyr * sps
        - 0.353 * alm * gro * sps
        - 0.414 * pyr * gro * sps
    )
    Fec = (
        -5672 * pyr * pyr
        + 19932 * gro * gro
        + 1617 * sps * sps
        + 23244 * alm * pyr
        - 2608 * alm * gro
        + 3234 * alm * sps
        + 31326.5 * pyr * gro
        + 45841 * pyr * sps
        + 12356 * gro * sps
        - 23244 * alm * alm * pyr
        + 2608 * alm * alm * gro
        - 3234 * alm * alm * sps
        + 11344 * pyr * pyr * alm
        - 132228 * pyr * pyr * gro
        - 82498 * pyr * pyr * sps
        - 39864 * gro * gro * alm
        - 51518 * gro * gro * pyr
        - 2850 * gro * gro * sps
        - 3234 * sps * sps * alm
        - 82498 * sps * sps * pyr
        - 2850 * sps * sps * gro
        - 62653 * alm * pyr * gro
        - 91682 * alm * pyr * sps
        - 24712 * alm * gro * sps
        - 177221 * pyr * gro * sps
    )
    Mga = (
        -5.503 * alm * alm
        - 12.873 * gro * gro
        - 23.01 * sps * sps
        + 11.986 * alm * pyr
        - 9.5725 * alm * gro
        - 22.765 * alm * sps
        - 37.966 * pyr * gro
        - 46.02 * pyr * sps
        - 38.938 * gro * sps
        + 11.006 * alm * alm * pyr
        - 0.674 * alm * alm * gro
        - 11.986 * pyr * pyr * alm
        + 37.966 * pyr * pyr * gro
        + 46.02 * pyr * pyr * sps
        + 19.34 * gro * gro * alm
        + 25.746 * gro * gro * pyr
        + 46.02 * sps * sps * pyr
        + 19.145 * alm * pyr * gro
        + 45.53 * alm * pyr * sps
        + 9.333 * alm * gro * sps
        + 77.876 * pyr * gro * sps
    )
    Mgb = (
        0.05 * alm * alm
        + 0.14 * gro * gro
        + 0.038 * sps * sps
        - 0.068 * alm * pyr
        - 0.0515 * alm * gro
        + 0.07 * alm * sps
        + 0.136 * pyr * gro
        + 0.076 * pyr * sps
        + 0.207 * gro * sps
        - 0.1 * alm * alm * pyr
        - 0.08 * alm * alm * gro
        - 0.048 * alm * alm * sps
        + 0.068 * pyr * pyr * alm
        - 0.136 * pyr * pyr * gro
        - 0.076 * pyr * pyr * sps
        - 0.27 * gro * gro * alm
        - 0.28 * gro * gro * pyr
        - 0.13 * gro * gro * sps
        - 0.048 * sps * sps * alm
        - 0.076 * sps * sps * pyr
        - 0.13 * sps * sps * gro
        + 0.103 * alm * pyr * gro
        - 0.14 * alm * pyr * sps
        - 0.353 * alm * gro * sps
        - 0.414 * pyr * gro * sps
    )
    Mgc = (
        11622 * alm * alm
        + 25759 * gro * gro
        + 41249 * sps * sps
        - 11344 * alm * pyr
        + 31326.5 * alm * gro
        + 45841 * alm * sps
        + 132228 * pyr * gro
        + 82498 * pyr * sps
        + 88610.5 * gro * sps
        - 23244 * alm * alm * pyr
        + 2608 * alm * alm * gro
        - 3234 * alm * alm * sps
        + 11344 * pyr * pyr * alm
        - 132228 * pyr * pyr * gro
        - 82498 * pyr * pyr * sps
        - 39864 * gro * gro * alm
        - 51518 * gro * gro * pyr
        - 2850 * gro * gro * sps
        - 3234 * sps * sps * alm
        - 82498 * sps * sps * pyr
        - 2850 * sps * sps * gro
        - 62653 * alm * pyr * gro
        - 91682 * alm * pyr * sps
        - 24712 * alm * gro * sps
        - 177221 * pyr * gro * sps
    )
    Caa = (
        0.337 * alm * alm
        - 18.983 * pyr * pyr
        - 9.5725 * alm * pyr
        - 19.34 * alm * gro
        - 4.6665 * alm * sps
        - 25.746 * pyr * gro
        - 38.938 * pyr * sps
        + 11.006 * alm * alm * pyr
        - 0.674 * alm * alm * gro
        - 11.986 * pyr * pyr * alm
        + 37.966 * pyr * pyr * gro
        + 46.02 * pyr * pyr * sps
        + 19.34 * gro * gro * alm
        + 25.746 * gro * gro * pyr
        + 46.02 * sps * sps * pyr
        + 19.145 * alm * pyr * gro
        + 45.53 * alm * pyr * sps
        + 9.333 * alm * gro * sps
        + 77.876 * pyr * gro * sps
    )
    Cab = (
        0.04 * alm * alm
        + 0.068 * pyr * pyr
        + 0.065 * sps * sps
        - 0.0515 * alm * pyr
        + 0.27 * alm * gro
        + 0.1765 * alm * sps
        + 0.28 * pyr * gro
        + 0.207 * pyr * sps
        + 0.13 * gro * sps
        - 0.1 * alm * alm * pyr
        - 0.08 * alm * alm * gro
        - 0.048 * alm * alm * sps
        + 0.068 * pyr * pyr * alm
        - 0.136 * pyr * pyr * gro
        - 0.076 * pyr * pyr * sps
        - 0.27 * gro * gro * alm
        - 0.28 * gro * gro * pyr
        - 0.13 * gro * gro * sps
        - 0.048 * sps * sps * alm
        - 0.076 * sps * sps * pyr
        - 0.13 * sps * sps * gro
        + 0.103 * alm * pyr * gro
        - 0.14 * alm * pyr * sps
        - 0.353 * alm * gro * sps
        - 0.414 * pyr * gro * sps
    )
    Cac = (
        -1304 * alm * alm
        + 66114 * pyr * pyr
        + 1425 * sps * sps
        + 31326.5 * alm * pyr
        + 39864 * alm * gro
        + 12356 * alm * sps
        + 51518 * pyr * gro
        + 88610.5 * pyr * sps
        + 2850 * gro * sps
        - 23244 * alm * alm * pyr
        + 2608 * alm * alm * gro
        - 3234 * alm * alm * sps
        + 11344 * pyr * pyr * alm
        - 132228 * pyr * pyr * gro
        - 82498 * pyr * pyr * sps
        - 39864 * gro * gro * alm
        - 51518 * gro * gro * pyr
        - 2850 * gro * gro * sps
        - 3234 * sps * sps * alm
        - 82498 * sps * sps * pyr
        - 2850 * sps * sps * gro
        - 62653 * alm * pyr * gro
        - 91682 * alm * pyr * sps
        - 24712 * alm * gro * sps
        - 177221 * pyr * gro * sps
    )
    return {
        "Fea": Fea,
        "Feb": Feb,
        "Fec": Fec,
        "Mga": Mga,
        "Mgb": Mgb,
        "Mgc": Mgc,
        "Caa": Caa,
        "Cab": Cab,
        "Cac": Cac,
    }


def holdaway_plagioclase_polynomials(an, ab, kfs):
    """Margules polynomials ``Fa`` (J/K), ``Fb`` (J/bar), ``Fc`` (J) of plagioclase in the workbook of Wu et al. (2004).

    ``an``, ``ab``, ``kfs`` are the mole fractions of anorthite, albite and K-feldspar (columns CA-CC).

    Args:
        an, ab, kfs: Mole fractions of anorthite, albite and K-feldspar, scalars or arrays.

    Returns:
        ``(Fa, Fb, Fc)``: the polynomials in J/K, J/bar and J.
    """
    Fa = (
        20.6 * ab * ab * kfs
        + 20.6 * kfs * kfs * ab
        - 10.3 * ab * kfs
        + 20.6 * an * ab * kfs
    )
    Fb = (
        -0.788 * ab * ab * kfs
        - 0.788 * kfs * kfs * ab
        + 0.24 * kfs * kfs * an
        - 0.12 * kfs * kfs
        - 0.76 * ab * kfs
        + 1.52 * an * ab * kfs
    )
    Fc = (
        -16942 * ab * ab * an
        - 54640 * ab * ab * kfs
        - 56452 * an * an * ab
        - 94792 * an * an * kfs
        - 37620 * kfs * kfs * ab
        - 104936 * kfs * kfs * an
        + 8471 * ab * ab
        + 52468 * kfs * kfs
        + 56452 * an * ab
        + 100045.5 * ab * kfs
        + 94792 * an * kfs
        - 200091 * an * ab * kfs
    )
    return Fa, Fb, Fc


KM_A5 = (-1891, -3874, -1942, -13211, 11529, -20278, -24668, -14202, -12219, -25418)
"""Kaneko and Miyano (2004) Appendix A5 (W_H, J), A6 (W_S, J/K) and A7 (W_V, J/bar), per cation site; the coefficients multiply ``Mg2, Fe2, Ca2, Mn2, MgFe, FeCa, MgCa, FeMn, MgMn, CaMn`` (products of the garnet mole fractions, e.g. ``MgFe = X_Mg X_Fe``). The erratum (Lithos 86, 347) multiplies them by 3 in eq. 10. ``W_H`` coefficients (J) of Appendix A5, per cation site."""
KM_A6 = (-2.00, -1.83, -1.07, -7.67, 7.66, -7.01, -5.87, -7.59, -7.75, -11.42)
"""``W_S`` coefficients (J/K) of Appendix A6, per cation site."""
KM_A7 = (0.000, 0.000, -0.009, -0.005, 0.000, -0.009, 0.067, -0.005, -0.005, 0.005)
"""``W_V`` coefficients (J/bar) of Appendix A7, per cation site."""


def kaneko_miyano_margules(
    ca: np.ndarray, mg: np.ndarray, fe: np.ndarray, mn: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(W_H, W_S, W_V)`` per cation site of garnet from A5-A7 of Kaneko and Miyano (2004).

    Args:
        ca, mg, fe, mn: Mole fractions of Ca, Mg, Fe²⁺ and Mn on the garnet X site.

    Returns:
        ``(W_H, W_S, W_V)`` in J, J/K and J/bar per cation site (multiply by 3 for eq. 10, as the erratum says).

    Examples:
        >>> kaneko_miyano_margules(0.05, 0.30, 0.60, 0.05)
    """
    terms = (
        mg * mg,
        fe * fe,
        ca * ca,
        mn * mn,
        mg * fe,
        fe * ca,
        mg * ca,
        fe * mn,
        mg * mn,
        ca * mn,
    )
    return tuple(  # type: ignore[return-value]
        sum(c * t for c, t in zip(coeffs, terms, strict=True))
        for coeffs in (KM_A5, KM_A6, KM_A7)
    )


# -----------------------------------------------------------------------------
# White mica, Coggon and Holland (2002)
# -----------------------------------------------------------------------------
R_KJ = 8.3145e-3  # kJ/(mol K), not printed by Coggon and Holland (assumption)
_W_PY_ALM_CH02 = 2.5  # kJ, their fit (p. 688)


def white_mica_site_variables(
    si, ti, al, fe2, fe3, mg, na, ca, k=None
) -> dict[str, np.ndarray]:
    """The eight composition variables of the Coggon and Holland (2002) white-mica model.

    Args:
        si, ti, al, fe2, fe3, mg, na, ca: Cations of white mica per 11 oxygens.
        k: Potassium; not an independent variable (``X_K = 1 - z - na - ca``), accepted for completeness. If
            given it sets ``z = 1 - na - k - ca``, otherwise the interlayer is taken as full.

    Returns:
        ``{"x", "y", "z", "na", "ca", "t", "f", "p"}``: Fe²⁺/(Fe²⁺+Mg), Al on one T1 site, interlayer vacancy,
        Na, Ca, Ti, Fe³⁺ and the trioctahedral excess.

    Examples:
        >>> from petropandas.thermobaro._activities import white_mica_site_variables
        >>> v = white_mica_site_variables(3.3, 0.01, 2.4, 0.1, 0.02, 0.25, 0.05, 0.0, 0.9)
    """
    si, ti, al, fe2, fe3, mg, na, ca = (
        np.asarray(v, dtype=float) for v in (si, ti, al, fe2, fe3, mg, na, ca)
    )
    femg = fe2 + mg
    z = 0.0 * si if k is None else 1.0 - na - np.asarray(k, dtype=float) - ca
    return {
        "x": np.where(femg > 0, fe2 / np.where(femg > 0, femg, 1.0), 0.0),
        "y": 2.0 - si / 2.0,
        "z": z,
        "na": na,
        "ca": ca,
        "t": ti,
        "f": fe3,
        "p": si + ti + al + fe2 + fe3 + mg - 6.0,
    }


def white_mica_activities_ch2002(
    variables: dict,
    p_kbar: np.ndarray | float,
    t_k: np.ndarray | float,
    v_k: float = 0.63,
) -> dict[str, np.ndarray]:
    """End-member activities of white mica after Coggon and Holland (2002, appendix pp. 695-696, Table A2).

    Ideal mixing on sites times a van Laar activity coefficient over nine end members (mu, pa, ma, cel, fcel,
    prl, tmu, fmu, phl). The Al fraction on M2A is ``2y + z - t - ca - p``: the paper prints ``y`` for ``2y``,
    which does not reproduce its own Table 5.

    Args:
        variables: Output of `white_mica_site_variables`.
        p_kbar: Pressure in kbar.
        t_k: Temperature in K.
        v_k: Pseudovolume of the potassic end members: 0.63 (appendix) or 0.67 (p. 690). It is also used for
            phl, for which none is printed.

    Returns:
        Activities ``{"mu", "pa", "cel", "fcel", "ma", "prl"}``.

    Examples:
        >>> from petropandas.thermobaro._activities import (
        ...     white_mica_activities_ch2002, white_mica_site_variables)
        >>> v = white_mica_site_variables(3.3, 0.01, 2.4, 0.1, 0.02, 0.25, 0.05, 0.0, 0.9)
        >>> a = white_mica_activities_ch2002(v, 20.0, 873.15)
        >>> a["cel"]
    """
    x, y, z, na, ca, t, f, p = (
        np.asarray(variables[key], dtype=float)
        for key in ("x", "y", "z", "na", "ca", "t", "f", "p")
    )
    pk = np.asarray(p_kbar, dtype=float)
    tk = np.asarray(t_k, dtype=float)
    rest = 1.0 + 3.0 * p + t + ca - 2.0 * y - z
    prop = {
        "mu": 2.0 * y - na - 2.0 * ca - 2.0 * t - f - p,
        "cel": (1.0 - x) * rest - 3.0 * p,
        "fcel": x * rest,
        "pa": na,
        "ma": ca,
        "prl": z,
        "tmu": t,
        "fmu": f,
        "phl": p,
    }
    al_m2a = 2.0 * y + z - t - ca - p
    femg_m2a = 1.0 - 2.0 * y - z + t + ca + p
    al_m2b, v_m1, k = 1.0 - f - t - p, 1.0 - p, 1.0 - z - na - ca
    muscovitic = 4.0 * v_m1 * al_m2a * al_m2b * y * (1.0 - y)
    celadonitic = v_m1 * femg_m2a * al_m2b * (1.0 - y) ** 2
    ideal = {
        "mu": k * muscovitic,
        "pa": na * muscovitic,
        "cel": k * (1.0 - x) * celadonitic,
        "fcel": k * x * celadonitic,
        "ma": ca * v_m1 * al_m2a * al_m2b * y**2,
        "prl": z * v_m1 * al_m2a * al_m2b * (1.0 - y) ** 2,
    }
    volume = dict.fromkeys(prop, v_k) | {"pa": 0.37, "ma": 0.37, "prl": 0.50}
    solvus = 10.12 + 0.0034 * tk + 0.353 * pk
    w = {
        ("mu", "pa"): solvus,
        ("mu", "ma"): 30.0,
        ("mu", "cel"): 0.2 * pk,
        ("mu", "fcel"): 0.2 * pk,
        ("mu", "prl"): 20.0 + 0.2 * pk,
        ("pa", "ma"): 14.5,
        ("pa", "cel"): 52.0,
        ("pa", "fcel"): 52.0,
        ("pa", "prl"): 20.0 + 0.2 * pk,
        ("ma", "cel"): 30.0,
        ("ma", "fcel"): 30.0,
        ("ma", "prl"): 30.0 + 0.2 * pk,
        ("cel", "prl"): 25.0 + 0.2 * pk,
        ("fcel", "prl"): 25.0 + 0.2 * pk,
    }
    total = sum(prop[e] * volume[e] for e in prop)
    phi = {e: prop[e] * volume[e] / total for e in prop}
    out = {}
    for end, a_ideal in ideal.items():
        rt_ln_gamma = 0.0
        for (i, j), w_ij in w.items():
            q_i = (1.0 if i == end else 0.0) - phi[i]
            q_j = (1.0 if j == end else 0.0) - phi[j]
            rt_ln_gamma = rt_ln_gamma - q_i * q_j * w_ij * 2.0 * volume[end] / (
                volume[i] + volume[j]
            )
        out[end] = a_ideal * np.exp(rt_ln_gamma / (R_KJ * tk))
    return out


def garnet_py_alm_ch2002(
    ca, mg, fe, mn, t_k: np.ndarray | float, model: str = "ch2002"
) -> dict[str, np.ndarray]:
    """Pyrope and almandine activities for the Coggon and Holland (2002) equilibria.

    Args:
        ca, mg, fe, mn: Cations of Ca, Mg, Fe²⁺ and Mn on the X site.
        t_k: Temperature in K.
        model: ``"ch2002"`` mixes three sites with only ``W(py-alm) = 2.5 kJ``, the value of their fit, taken per
            three-cation formula unit (assumption); ``"gs1984"`` uses `garnet_activities_gs1984`; ``"ideal"``
            is ``X**3``. The paper prescribes no garnet model for natural samples.

    Returns:
        ``{"Py": ..., "Alm": ...}``.

    Raises:
        ValueError: For an unknown model.
    """
    if model == "gs1984":
        a = garnet_activities_gs1984(ca, mg, fe, mn, t_k)
        return {"Py": a["Py"], "Alm": a["Alm"]}
    if model not in ("ch2002", "ideal"):
        msg = f"unknown garnet model {model!r}; use 'ch2002', 'gs1984' or 'ideal'"
        raise ValueError(msg)
    ca, mg, fe, mn = (np.asarray(v, dtype=float) for v in (ca, mg, fe, mn))
    total = ca + mg + fe + mn
    py, alm = mg / total, fe / total
    w = _W_PY_ALM_CH02 if model == "ch2002" else 0.0
    rt = R_KJ * np.asarray(t_k, dtype=float)
    return {
        "Py": py**3 * np.exp(w * alm * (1.0 - py) / rt),
        "Alm": alm**3 * np.exp(w * py * (1.0 - alm) / rt),
    }
