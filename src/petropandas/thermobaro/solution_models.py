"""Metamorphic thermobarometers built on solution models, one calibration object per paper.

* **Grt-Hbl** (``GrahamPowell1984``): Fe-Mg exchange of garnet and hornblende with a Ca term, T from ``ln K_D`` and ``X_Ca``
  of garnet; all iron of the hornblende counts as Fe2+ (the paper rejects Fe3+ estimates).
* **Ol-Sp** (``Fabries1979``): Fe-Mg exchange of olivine and spinel with the Cr and Fe3+ of the spinel (700-1200 C).
* **Cc-Dol** (``BicklePowell1977``, ``AnovitzEssene1987``): Mg (and Fe) in calcite coexisting with dolomite;
  Bickle and Powell take the pressure, Anovitz and Essene do not.
* **Sd-Ank** (``AnovitzEssene1987SdAnk``): Fe-Mg partitioning between siderite and ankerite; the authors say it is
  not an accurate thermometer.
* **Two-feldspar** (``Stormer1975``): albite in alkali feldspar and plagioclase, pressure required.
* **GASP** (``HodgesSpear1982``): barometer from garnet, plagioclase, Al2SiO5 and quartz at a given temperature.

Every calibration takes a table of the component columns of its method, or the analyses by role
(``cal.temperature(grt=..., amp=...)``); results follow the usual contract (``T_C`` or ``P_kbar`` and ``in_range``).
The equation of each paper is reproduced against its printed test values or against the vault's independent
recomputation, as the benchmark ``kind`` says; the notes below record where a paper's own example does not reproduce.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from petropandas.thermobaro._base import Calibration, MethodSpec, Role, Values, resolve

_R_NH = 1.987  # cal/(mol K), not printed (assumption)
_CONV_NH = 23.901  # cal per kbar cm3 (1 cal = 4.184 J)
_R_CAL = 1.9872  # cal/(mol K), as in the vault checks (not printed in Hodges and Spear 1982 or Bickle and Powell 1977)
_ANY = (-np.inf, np.inf)


def _col(df: pd.DataFrame, name: str) -> np.ndarray:
    return df[name].to_numpy(dtype=float) if name in df.columns else np.zeros(len(df))


def _bisect(
    func: Callable, lo: float, hi: float, shape: tuple[int, ...], n: int = 80
) -> np.ndarray:
    """Vectorised bisection of ``func(T) = 0`` on [lo, hi]; NaN where there is no sign change."""
    a, b = np.full(shape, lo), np.full(shape, hi)
    fa, fb = func(a), func(b)
    bad = ~(np.isfinite(fa) & np.isfinite(fb) & (fa * fb <= 0))
    for _ in range(n):
        m = 0.5 * (a + b)
        fm = func(m)
        left = fa * fm <= 0
        b = np.where(left, m, b)
        a = np.where(left, a, m)
        fa = np.where(left, fa, fm)
    return np.where(bad, np.nan, 0.5 * (a + b))


@dataclass(frozen=True)
class SolutionCalibration(Calibration):
    """A thermometer (``kind="T"``) or barometer (``kind="P"``) given by one function of a component table.

    ``equation(columns, x, **options)`` returns T in °C (or P in kbar), where ``columns`` maps the column names to
    arrays and ``x`` is the pressure in kbar (thermometers), the temperature in °C (barometers) or ``None``.
    ``valid(columns)`` may return a boolean array that further restricts ``in_range``.
    """

    kind: str = "T"
    columns: tuple[str, ...] = ()
    optional_columns: tuple[str, ...] = ()
    equation: Callable[..., np.ndarray] = field(default=lambda c, x, **o: c, repr=False)
    pressure_use: str = "none"  # thermometers: "none", "optional" or "required"
    valid: Callable[[dict[str, np.ndarray]], np.ndarray] | None = field(
        default=None, repr=False
    )
    option_names: tuple[str, ...] = ()
    method_spec: MethodSpec | None = field(default=None, repr=False)

    @property
    def spec(self) -> MethodSpec | None:  # type: ignore[override]
        return self.method_spec

    @property
    def options(self) -> tuple[str, ...]:  # type: ignore[override]
        return self.option_names

    @property
    def solves_for(self) -> str:  # type: ignore[override]
        return self.kind

    @property
    def accepts_pressure(self) -> bool:
        return self.kind == "T" and self.pressure_use != "none"

    @property
    def needs_pressure(self) -> bool:
        return self.kind == "T" and self.pressure_use == "required"

    def _arrays(self, data: pd.DataFrame) -> dict[str, np.ndarray]:
        missing = [c for c in self.columns if c not in data.columns]
        if missing:
            msg = f"data lacks column(s) {missing}; the {self.method} table has {list(self.columns)}"
            raise ValueError(msg)
        out = {c: data[c].to_numpy(dtype=float) for c in self.columns}
        for c in self.optional_columns:
            out[c] = (
                data[c].to_numpy(dtype=float)
                if c in data.columns
                else np.zeros(len(data))
            )
        return out

    def _check(self, options: dict[str, Any]) -> None:
        unknown = set(options) - set(self.option_names)
        if unknown:
            msg = f"{self.name} has no option(s) {sorted(unknown)}"
            raise TypeError(msg)

    def temperature(  # type: ignore[override]
        self, data: pd.DataFrame, *, pressure_kbar: Values = None, **options: Any
    ) -> pd.DataFrame:
        """Temperature in °C of the rows of ``data``.

        Args:
            data: Component table of the method (or give the phases by role).
            pressure_kbar: Pressure in kbar where the calibration has a pressure term.
            **options: Calibration options (see ``options``).

        Returns:
            DataFrame with ``T_C`` (and ``P_kbar``) and ``in_range``; ``attrs`` holds the metadata.

        Raises:
            ValueError: For a barometer, a missing column, or a missing or surplus pressure.
            TypeError: For an unknown option.
        """
        if self.kind != "T":
            msg = f"{self.name} solves for pressure; use pressure(data, temperature_c=...)"
            raise ValueError(msg)
        self._check(options)
        if self.pressure_use == "required" and pressure_kbar is None:
            msg = f"{self.name} needs pressure_kbar"
            raise ValueError(msg)
        if self.pressure_use == "none" and pressure_kbar is not None:
            msg = f"{self.name} has no pressure term"
            raise ValueError(msg)
        c = self._arrays(data)
        p = (
            None
            if pressure_kbar is None
            else np.asarray(resolve(pressure_kbar, data, data.index), dtype=float)
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            t_c = self.equation(c, p, **options)
        extra: dict[str, np.ndarray] = {}
        if isinstance(
            t_c, tuple
        ):  # (T_C, {column: values}) for methods with more than one result
            t_c, extra = t_c
        ok = None if self.valid is None else self.valid(c)
        return self._result(data.index, t_c, p, extra=extra, extra_ok=ok)

    def pressure(  # type: ignore[override]
        self, data: pd.DataFrame, *, temperature_c: Values = None, **options: Any
    ) -> pd.DataFrame:
        """Pressure in kbar of the rows of ``data`` at ``temperature_c`` (°C)."""
        if self.kind != "P":
            msg = f"{self.name} solves for temperature; use temperature(data)"
            raise ValueError(msg)
        self._check(options)
        if temperature_c is None:
            msg = f"{self.name} needs temperature_c"
            raise ValueError(msg)
        c = self._arrays(data)
        t = np.asarray(resolve(temperature_c, data, data.index), dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            p = self.equation(c, t, **options)
        lo, hi = self.p_range_kbar if self.p_range_kbar else _ANY
        ok = np.isfinite(p) & (p >= lo) & (p <= hi)
        if self.valid is not None:
            ok &= self.valid(c)
        out = pd.DataFrame({"P_kbar": p, "T_C": t, "in_range": ok}, index=data.index)
        out.attrs.update(
            calibration=self.name,
            method=self.method,
            reference=self.reference,
            uncertainty=self.uncertainty,
        )
        return out


# ---------------------------------------------------------------------------------------------------------------
# Garnet-hornblende (Graham and Powell 1984)
# ---------------------------------------------------------------------------------------------------------------
GRT_HBL_COLUMNS = ("grt_Fe", "grt_Mg", "grt_Mn", "grt_Ca", "amp_Fe2", "amp_Mg")


def _grt_hbl_table(frames: dict, minerals: dict) -> pd.DataFrame:
    from petropandas.thermobaro.amphibole_liquid import amphibole_cations

    g = frames["grt"].mineral.formula(minerals["grt"]).ions_raw
    a = amphibole_cations(frames["amp"])
    return pd.DataFrame(
        {
            "grt_Fe": _col(g, "Fe{2+}") + _col(g, "Fe{3+}"),
            "grt_Mg": _col(g, "Mg{2+}"),
            "grt_Mn": _col(g, "Mn{2+}"),
            "grt_Ca": _col(g, "Ca{2+}"),
            "amp_Fe2": a["a_Fe"].to_numpy(),
            "amp_Mg": a["a_Mg"].to_numpy(),
        },
        index=frames["grt"].index,
    )


GRT_HBL_SPEC = MethodSpec(
    roles=(Role("grt", "Grt"), Role("amp", "Amp")), build=_grt_hbl_table
)


def _grahampowell(c: dict, p: np.ndarray | None) -> np.ndarray:
    total = c["grt_Fe"] + c["grt_Mg"] + c["grt_Mn"] + c["grt_Ca"]
    x_ca = c["grt_Ca"] / total
    ln_kd = np.log((c["grt_Fe"] / c["grt_Mg"]) / (c["amp_Fe2"] / c["amp_Mg"]))
    return (2880.0 + 3280.0 * x_ca) / (ln_kd + 2.426) - 273.15


def _grahampowell_valid(c: dict) -> np.ndarray:
    total = c["grt_Fe"] + c["grt_Mg"] + c["grt_Mn"] + c["grt_Ca"]
    return c["grt_Mn"] / total < 0.1  # applicability, p. 20


GrahamPowell1984 = SolutionCalibration(
    name="GrahamPowell1984",
    method="Grt-Hbl",
    reference="Graham and Powell 1984, J. metamorphic Geol. 2, 13-31, eq. 7",
    t_range_c=(-np.inf, 850.0),
    kelvin_offset=273.15,
    uncertainty="95% confidence 12-41 C on the calibration rocks (Table 1)",
    columns=GRT_HBL_COLUMNS,
    equation=_grahampowell,
    valid=_grahampowell_valid,
    method_spec=GRT_HBL_SPEC,
)

# ---------------------------------------------------------------------------------------------------------------
# Olivine-spinel (Fabries 1979)
# ---------------------------------------------------------------------------------------------------------------
OL_SP_COLUMNS = ("ol_Fe", "ol_Mg", "sp_Fe2", "sp_Mg", "sp_Cr", "sp_Al", "sp_Fe3")


def _ol_sp_table(frames: dict, minerals: dict) -> pd.DataFrame:
    o = frames["ol"].mineral.formula(minerals["ol"]).ions_raw
    s = frames["sp"].mineral.formula(minerals["sp"]).ions
    return pd.DataFrame(
        {
            "ol_Fe": _col(o, "Fe{2+}") + _col(o, "Fe{3+}"),
            "ol_Mg": _col(o, "Mg{2+}"),
            "sp_Fe2": _col(s, "Fe{2+}"),
            "sp_Mg": _col(s, "Mg{2+}"),
            "sp_Cr": _col(s, "Cr{3+}"),
            "sp_Al": _col(s, "Al{3+}"),
            "sp_Fe3": _col(s, "Fe{3+}"),
        },
        index=frames["ol"].index,
    )


OL_SP_SPEC = MethodSpec(roles=(Role("ol", "Ol"), Role("sp", "Spl")), build=_ol_sp_table)


def _fabries(c: dict, p: np.ndarray | None) -> np.ndarray:
    tri = c["sp_Cr"] + c["sp_Al"] + c["sp_Fe3"]
    y_cr, y_fe3 = c["sp_Cr"] / tri, c["sp_Fe3"] / tri
    ln_kd = np.log((c["ol_Mg"] / c["ol_Fe"]) * (c["sp_Fe2"] / c["sp_Mg"]))
    return (4250.0 * y_cr + 1343.0) / (
        ln_kd - 4.0 * y_fe3 + 1.825 * y_cr + 0.571
    ) - 273.15


Fabries1979 = SolutionCalibration(
    name="Fabries1979",
    method="Ol-Sp",
    reference="Fabries 1979, Contrib. Mineral. Petrol. 69, 329-336, eq. 17",
    t_range_c=(700.0, 1200.0),
    kelvin_offset=273.15,
    uncertainty="+-50 C analytical (p. 332); 845+-37, 930+-25, 908+-50, 931 C on the experiments of Table 2",
    columns=OL_SP_COLUMNS,
    equation=_fabries,
    method_spec=OL_SP_SPEC,
)

# ---------------------------------------------------------------------------------------------------------------
# Calcite-dolomite (Bickle and Powell 1977, Anovitz and Essene 1987)
# ---------------------------------------------------------------------------------------------------------------
CC_COLUMNS = ("cc_Mg", "cc_Fe")


def _cc_table(frames: dict, minerals: dict) -> pd.DataFrame:
    f = frames["cc"].mineral.formula(minerals["cc"]).ions_raw
    total = sum(_col(f, k) for k in ("Ca{2+}", "Mg{2+}", "Fe{2+}", "Mn{2+}"))
    return pd.DataFrame(
        {
            "cc_Mg": _col(f, "Mg{2+}") / total,
            "cc_Fe": (_col(f, "Fe{2+}") + _col(f, "Fe{3+}")) / total,
        },
        index=frames["cc"].index,
    )


CC_SPEC = MethodSpec(roles=(Role("cc", "Cc"),), build=_cc_table)


def _x_mg_solvus(t_k: np.ndarray, p_bar: np.ndarray) -> np.ndarray:
    """Eq. 1 (Goldsmith and Newton 1969 as printed by Bickle and Powell): X_Mg of calcite on the solvus."""
    return np.exp(0.847 - 3091.0 / t_k) + (p_bar - 1.0) * (0.17e-8 * t_k - 0.33e-6)


def _bicklepowell(c: dict, p: np.ndarray | None) -> np.ndarray:
    p_bar = np.asarray(p) * 1000.0
    w_camg = 5360.0 - 0.032 * p_bar  # cal/mol
    w_cafe = 3800.0
    x_mg, x_fe = c["cc_Mg"], c["cc_Fe"]

    def f(t: np.ndarray) -> np.ndarray:
        return _x_mg_solvus(t, p_bar) - (
            x_mg + x_fe * np.exp((w_cafe - w_camg) / (_R_CAL * t))
        )

    return _bisect(f, 450.0, 1100.0, x_mg.shape) - 273.15


BicklePowell1977 = SolutionCalibration(
    name="BicklePowell1977",
    method="Cc-Dol",
    reference="Bickle and Powell 1977, Contrib. Mineral. Petrol. 59, 281-292, eq. 1 (Mg only, cc_Fe = 0) and eq. 7 (iron in calcite)",
    t_range_c=_ANY,
    kelvin_offset=273.15,
    uncertainty="not stated; the recomputed Table 1 is 2 to 11 C from the printed temperatures",
    columns=CC_COLUMNS,
    equation=_bicklepowell,
    pressure_use="required",
    method_spec=CC_SPEC,
)


def _anovitz_t_mg(x: np.ndarray) -> np.ndarray:
    return -2360.0 * x - 0.01345 / x**2 + 2620.0 * x**2 + 2608.0 * x**0.5 + 334.0


def _anovitz(c: dict, p: np.ndarray | None) -> np.ndarray:
    x, f = c["cc_Mg"], c["cc_Fe"]
    r, q = f / x, f * x
    t = (
        _anovitz_t_mg(x)
        + 1718.0 * f
        - 10610.0 * f**2
        + 22.49 * r
        - 26260.0 * q
        + 1.333 * r**2
        + 0.32837e7 * q**2
    )
    return t - 273.15


AnovitzEssene1987 = SolutionCalibration(
    name="AnovitzEssene1987",
    method="Cc-Dol",
    reference="Anovitz and Essene 1987, J. Petrol. 28, 389-414, eq. 23 (Mg only, cc_Fe = 0) and eq. 31 (Fe-Mg), Table 3",
    t_range_c=(200.0, 900.0),
    kelvin_offset=273.15,
    uncertainty="fit range 473-1173 K; Table 4 agrees to 3-7 K (printed to 10 K)",
    columns=CC_COLUMNS,
    equation=_anovitz,
    method_spec=CC_SPEC,
)

# ---------------------------------------------------------------------------------------------------------------
# Siderite-ankerite (Anovitz and Essene 1987)
# ---------------------------------------------------------------------------------------------------------------
SD_ANK_COLUMNS = ("sd_Fe", "sd_Mg", "ank_Fe", "ank_Mg")


def _sd_ank_table(frames: dict, minerals: dict) -> pd.DataFrame:
    out = {}
    for role in ("sd", "ank"):
        f = frames[role].mineral.formula(minerals[role]).ions_raw
        out[f"{role}_Fe"] = _col(f, "Fe{2+}") + _col(f, "Fe{3+}")
        out[f"{role}_Mg"] = _col(f, "Mg{2+}")
    return pd.DataFrame(out, index=frames["sd"].index)


SD_ANK_SPEC = MethodSpec(
    roles=(Role("sd", "Cc"), Role("ank", "Dol")), build=_sd_ank_table
)


def _anovitz_sd_ank(c: dict, p: np.ndarray | None) -> np.ndarray:
    k_d = (c["ank_Fe"] / c["ank_Mg"]) / (c["sd_Fe"] / c["sd_Mg"])
    return (k_d + 0.691) / 0.00176 - 273.15


AnovitzEssene1987SdAnk = SolutionCalibration(
    name="AnovitzEssene1987SdAnk",
    method="Sd-Ank",
    reference="Anovitz and Essene 1987, J. Petrol. 28, 389-414, eq. 32 (p. 410)",
    t_range_c=(250.0, 550.0),  # the calculated diagrams; no range is stated
    kelvin_offset=273.15,
    uncertainty="not stated; the authors say the large scatter of the natural data means this is not an accurate thermometer",
    columns=SD_ANK_COLUMNS,
    equation=_anovitz_sd_ank,
    method_spec=SD_ANK_SPEC,
)

# ---------------------------------------------------------------------------------------------------------------
# Two-feldspar (Stormer 1975)
# ---------------------------------------------------------------------------------------------------------------
FSP2_COLUMNS = ("afs_Ab", "pl_Ab")


def _fsp2_table(frames: dict, minerals: dict) -> pd.DataFrame:
    a = frames["afs"].mineral.formula(minerals["afs"]).end_members() / 100.0
    p = frames["pl"].mineral.formula(minerals["pl"]).end_members() / 100.0
    return pd.DataFrame(
        {"afs_Ab": a["Ab"].to_numpy(), "pl_Ab": p["Ab"].to_numpy()},
        index=frames["afs"].index,
    )


FSP2_SPEC = MethodSpec(roles=(Role("afs", "Kfs"), Role("pl", "Pl")), build=_fsp2_table)


def _stormer(c: dict, p: np.ndarray | None) -> np.ndarray:
    x, xp = c["afs_Ab"], c["pl_Ab"]
    p_bar = np.asarray(p) * 1000.0
    num = (
        6326.7
        - 9963.2 * x
        + 943.3 * x**2
        + 2690.2 * x**3
        + (0.0925 - 0.1458 * x + 0.0141 * x**2 + 0.0392 * x**3) * p_bar
    )
    den = -_R_CAL * np.log(x / xp) + 4.6321 - 10.815 * x + 7.7345 * x**2 - 1.5512 * x**3
    return num / den - 273.15


Stormer1975 = SolutionCalibration(
    name="Stormer1975",
    method="Two-Feldspar",
    reference="Stormer 1975, Am. Mineral. 60, 667-674, eq. 18 (P in bar; X^2 coefficient 943.3 as printed, 946.3 from eqs. 14-15)",
    t_range_c=(400.0, 1200.0),
    kelvin_offset=273.15,
    uncertainty="+-30 C within the solid-line area of Fig. 3 (p. 673)",
    columns=FSP2_COLUMNS,
    equation=_stormer,
    pressure_use="required",
    method_spec=FSP2_SPEC,
)

# ---------------------------------------------------------------------------------------------------------------
# GASP (Hodges and Spear 1982)
# ---------------------------------------------------------------------------------------------------------------
GASP_COLUMNS = ("grt_Fe", "grt_Mg", "grt_Mn", "grt_Ca", "pl_An")


def _gasp_table(frames: dict, minerals: dict) -> pd.DataFrame:
    g = frames["grt"].mineral.formula(minerals["grt"]).ions_raw
    p = frames["pl"].mineral.formula(minerals["pl"]).end_members() / 100.0
    return pd.DataFrame(
        {
            "grt_Fe": _col(g, "Fe{2+}") + _col(g, "Fe{3+}"),
            "grt_Mg": _col(g, "Mg{2+}"),
            "grt_Mn": _col(g, "Mn{2+}"),
            "grt_Ca": _col(g, "Ca{2+}"),
            "pl_An": p["An"].to_numpy(),
        },
        index=frames["grt"].index,
    )


GASP_SPEC = MethodSpec(roles=(Role("grt", "Grt"), Role("pl", "Pl")), build=_gasp_table)


def _hodgesspear(
    c: dict, t_c: np.ndarray, gamma_an: float = 2.0, dv_cal_bar: float = 1.3045
) -> np.ndarray:
    t = np.asarray(t_c) + 273.15
    tot = c["grt_Fe"] + c["grt_Mg"] + c["grt_Mn"] + c["grt_Ca"]
    al, py, gr, sp = (
        c["grt_Fe"] / tot,
        c["grt_Mg"] / tot,
        c["grt_Ca"] / tot,
        c["grt_Mn"] / tot,
    )
    a_gr = gr * np.exp((3300.0 - 1.5 * t) * (py**2 + al * py + py * sp) / (_R_CAL * t))
    ln_k = 3.0 * (np.log(gamma_an * c["pl_An"]) - np.log(a_gr))
    p_bar = -(9192.0 - 30.786 * t + _R_CAL * t * ln_k) / dv_cal_bar
    return p_bar / 1000.0


HodgesSpear1982 = SolutionCalibration(
    name="HodgesSpear1982",
    method="GASP",
    reference="Hodges and Spear 1982, Am. Mineral. 67, 1118-1134, equilibrium 2* (Newton and Haselton 1981 form), eqs. 10, 13",
    t_range_c=_ANY,
    kelvin_offset=273.15,
    uncertainty="not stated; the printed Table 9 is reproduced within about 0.25 kbar with a constant dV (the paper's dV varies with composition)",
    kind="P",
    columns=GASP_COLUMNS,
    equation=_hodgesspear,
    option_names=("gamma_an", "dv_cal_bar"),
    method_spec=GASP_SPEC,
)


def _newton_haselton(
    c: dict,
    t_c: np.ndarray,
    polymorph: str | None = None,
    dv_cm3: Any = None,
) -> np.ndarray:
    if polymorph not in ("kyanite", "sillimanite"):
        msg = "NewtonHaselton1981 needs polymorph='kyanite' or 'sillimanite' (the Al2SiO5 of the assemblage)"
        raise ValueError(msg)
    ky = polymorph == "kyanite"
    dv0 = (
        66.2 if ky else 54.70
    )  # cm3: kyanite printed (p. 134); sillimanite fitted to Table 2 (not printed)
    dv_bar = dv0 if dv_cm3 is None else np.asarray(dv_cm3, dtype=float)
    t_c = np.asarray(t_c, dtype=float)
    t = t_c + 273.15
    tot = c["grt_Fe"] + c["grt_Mg"] + c["grt_Mn"] + c["grt_Ca"]
    x_gr, x_py, x_al = c["grt_Ca"] / tot, c["grt_Mg"] / tot, c["grt_Fe"] / tot
    w = 3300.0 - 1.5 * t  # cal, eq. 7
    a_gr = x_gr * np.exp(w * (x_py**2 + x_py * x_al) / (_R_NH * t))  # eq. 9
    x_an = c["pl_An"]
    a_an = (
        x_an
        * (1.0 + x_an) ** 2
        / 4.0
        * np.exp((1.0 - x_an) ** 2 / (_R_NH * t) * (2050.0 + 9392.0 * x_an))
    )  # eq. 10
    p0 = (-2.1 + 0.0232 * t_c) if ky else (-0.6 + 0.0236 * t_c)  # eq. 3, kbar
    return (p0 * dv0 * _CONV_NH + 3.0 * _R_NH * t * np.log(a_gr / a_an)) / (
        dv_bar * _CONV_NH
    )


NewtonHaselton1981 = SolutionCalibration(
    name="NewtonHaselton1981",
    method="GASP",
    reference="Newton and Haselton 1981, in Thermodynamics of Minerals and Melts, Springer, 131-147, eqs. 2, 3, 7, 9, 10",
    t_range_c=_ANY,
    kelvin_offset=273.15,
    uncertainty="+-1.1 kbar between the four experimental end-member lines at 727 C; +-0.8 kbar average spread in one terrain (pp. 133-142)",
    kind="P",
    columns=GASP_COLUMNS,
    equation=_newton_haselton,
    option_names=("polymorph", "dv_cm3"),
    method_spec=GASP_SPEC,
)

CALIBRATIONS = (
    GrahamPowell1984,
    Fabries1979,
    BicklePowell1977,
    AnovitzEssene1987,
    AnovitzEssene1987SdAnk,
    Stormer1975,
    HodgesSpear1982,
    NewtonHaselton1981,
)
