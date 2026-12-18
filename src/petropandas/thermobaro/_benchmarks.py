"""Run the benchmark cases of ``petropandas.data.thermobaro_benchmarks`` through the calibrations."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd

from petropandas.thermobaro import (
    amphibole_liquid,
    amphibole_plagioclase,
    biotite,
    chlorite,
    fe_ti_oxides,
    feldspar_liquid,
    feldspar_ternary,
    garnet_biotite,
    garnet_biotite_barometers,
    garnet_clinopyroxene,
    garnet_cordierite,
    garnet_hornblende_barometers,
    garnet_muscovite,
    garnet_orthopyroxene,
    olivine_liquid,
    pyroxene,
    pyroxene_liquid,
    saturation,
    solution_models,
    two_pyroxene,
    white_mica,
)
from petropandas.thermobaro._registry import registry

_COMPOSITION = {
    "Grt-Bt": [*garnet_biotite.GRT_COLUMNS, *garnet_biotite.BT_COLUMNS],
    "Grt-Cpx": [*garnet_clinopyroxene.GRT_COLUMNS, *garnet_clinopyroxene.CPX_COLUMNS],
    "Opx-Cpx": [
        *pyroxene.OPX_COLUMNS,
        *pyroxene.CPX_COLUMNS,
        "opx_aEn",
        "cpx_aEn",
        *two_pyroxene.COLUMNS,
    ],
    "Ca-in-Opx": [*pyroxene.OPX_COLUMNS, *pyroxene.CPX_COLUMNS],
    "Na-Opx-Cpx": [*pyroxene.OPX_COLUMNS, *pyroxene.CPX_COLUMNS],
    "Amp-Pl": [*amphibole_plagioclase.AMP_COLUMNS, *amphibole_plagioclase.PLAG_COLUMNS],
    "Al-in-Hbl": list(amphibole_plagioclase.AMP_COLUMNS),
    "Al-in-Opx": [
        *pyroxene.OPX_COLUMNS,
        *pyroxene.OPX_BAROMETER_COLUMNS,
        *pyroxene.CPX_COLUMNS,
        *pyroxene.GRT_COLUMNS,
    ],
    "Opx-Cpx-P": [
        *pyroxene.OPX_COLUMNS,
        *pyroxene.CPX_COLUMNS,
        "opx_aEn",
        "cpx_aEn",
        *two_pyroxene.COLUMNS,
    ],
    "Zrn-saturation": list(saturation.ZRN_COLUMNS),
    "Ap-saturation": list(saturation.AP_COLUMNS),
    "Ti-in-biotite": list(biotite.BT_COLUMNS),
    "Cpx-Liq-P": [*pyroxene_liquid.LIQ_COLUMNS, *pyroxene_liquid.CPX_COLUMNS],
    "Mt-Ilm": [*fe_ti_oxides.MT_COLUMNS, *fe_ti_oxides.ILM_COLUMNS],
    "Cpx-Liq": [*pyroxene_liquid.LIQ_COLUMNS, *pyroxene_liquid.CPX_COLUMNS],
    "Ol-Liq": list(olivine_liquid.LIQUID_COLUMNS),
    "Opx-Liq": ["MgO", "FeO", "Na2O", "K2O"],
    "Grt-Hbl": list(solution_models.GRT_HBL_COLUMNS),
    "Grt-Opx": list(garnet_orthopyroxene.GRT_OPX_COLUMNS),
    "Grt-Crd": list(garnet_cordierite.COLUMNS),
    "Grt-Bt-Pl-Qz": list(garnet_biotite_barometers.COLUMNS),
    "Grt-Ms": list(garnet_muscovite.GM_COLUMNS),
    "Grt-Phe": list(white_mica.GRT_PHE_COLUMNS),
    "Si-in-Phe": list(white_mica.SI_PHE_COLUMNS),
    "Grt-Ky-Phe-Qz": list(white_mica.CH02_COLUMNS),
    "Grt-Ms-Pl-Qz": list(garnet_muscovite.GMPQ_COLUMNS),
    "Grt-Opx-Pl-Qz": list(garnet_orthopyroxene.GRT_OPX_PL_COLUMNS),
    "Grt-Hbl-Pl-Qz": list(garnet_hornblende_barometers.COLUMNS),
    "Ol-Sp": list(solution_models.OL_SP_COLUMNS),
    "Cc-Dol": list(solution_models.CC_COLUMNS),
    "Sd-Ank": list(solution_models.SD_ANK_COLUMNS),
    "Two-Feldspar": [*solution_models.FSP2_COLUMNS, *feldspar_ternary.COLUMNS],
    "GASP": list(solution_models.GASP_COLUMNS),
    "Chl-Qz": list(chlorite.CHL_COLUMNS),
    "Amp-T": list(amphibole_liquid.AMP_COLUMNS),
    "Amp-Liq": [*amphibole_liquid.AMP_COLUMNS, *amphibole_liquid.LIQ_COLUMNS],
    "Amp-Liq-P": [*amphibole_liquid.AMP_COLUMNS, *amphibole_liquid.LIQ_COLUMNS],
    "Pl-Liq": [*feldspar_liquid.LIQ_COLUMNS, *feldspar_liquid.PL_COLUMNS],
    "Pl-Liq-P": [*feldspar_liquid.LIQ_COLUMNS, *feldspar_liquid.PL_COLUMNS],
    "Afs-Liq": [*feldspar_liquid.LIQ_COLUMNS, *feldspar_liquid.AFS_COLUMNS],
}


#: columns that only some calibrations of a method take; passed when the case has them
_OPTIONAL_COLUMNS = (
    "opx_AlIV",
    "grt_Mn",
    "grt_Ca",
    *(c for c in white_mica.CH02_COLUMNS if c.startswith("ms_")),
    "SiO2",
    "pl_Cn",
    "afs_Cn",
    "bt_Fe3",
    "chl_Fe3",
)


def _parse_options(text: object) -> dict[str, Any]:
    """``"a=1;b=x;c=True"`` -> ``{"a": 1.0, "b": "x", "c": True}``."""
    if not isinstance(text, str) or not text.strip():
        return {}
    out: dict[str, Any] = {}
    for part in text.split(";"):
        key, _, val = part.partition("=")
        key, val = key.strip(), val.strip()
        if val in ("True", "False"):
            out[key] = val == "True"
        else:
            try:
                out[key] = float(val)
            except ValueError:
                out[key] = val
    return out


def benchmark(
    method: str | None = None,
    calibration: str | None = None,
    kind: str | None = None,
    cases: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Compute every benchmark case with the calibration it names and compare with the expected value.

    The cases are in ``petropandas.data.thermobaro_benchmarks``: inputs, the expected temperature
    (``expected_T_C``, ``tol_C``) or, for barometers, the expected pressure (``expected_P_kbar``,
    ``tol_kbar``, at the temperature ``temperature_c``), whether it was ``printed``, quoted by a
    ``secondary`` paper or ``recomputed`` by an independent implementation, and the source and locator.

    Args:
        method: Only this method (e.g. ``"Ti-in-zircon"``).
        calibration: Only this calibration (e.g. ``"FerryWatson2007"``).
        kind: Only this kind of expected value.
        cases: Your own table with the columns of ``thermobaro_benchmarks``; default the bundled one.

    Returns:
        The selected cases with the columns ``T_C`` and ``P_kbar`` (computed; the one that was not asked for
        is NaN or the input), ``diff_C`` and ``diff_kbar`` (computed - expected), ``passed`` (the difference
        is within ``tol_C`` or ``tol_kbar``) and ``in_range``.
    """
    from petropandas.data import thermobaro_benchmarks

    table = (thermobaro_benchmarks if cases is None else cases).copy()
    if method is not None:
        table = table[table["method"] == method]
    if calibration is not None:
        table = table[table["calibration"] == calibration]
    if kind is not None:
        table = table[table["kind"] == kind]
    t_c, p_kbar, in_range = [], [], []
    for _, row in table.iterrows():
        cal = registry.get(row["method"], row["calibration"])
        options = _parse_options(row.get("options"))
        pressure = row["pressure_kbar"] if pd.notna(row["pressure_kbar"]) else None
        solves_p = cal.solves_for == "P"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            if row["method"] in _COMPOSITION:
                cols = [*_COMPOSITION[row["method"]], *_OPTIONAL_COLUMNS]
                data = pd.DataFrame(
                    [
                        {
                            c: row[c]
                            for c in cols
                            if c in _COMPOSITION[row["method"]] or pd.notna(row[c])
                        }
                    ]
                )
                if solves_p:
                    temp = row.get("temperature_c")
                    kw = {"temperature_c": temp} if pd.notna(temp) else {}
                    res = cal.pressure(data, **kw, **options)
                else:
                    res = cal.temperature(data, pressure_kbar=pressure, **options)
            else:
                kwargs: dict[str, Any] = dict(options)
                if pressure is not None:
                    kwargs["pressure_kbar"] = pressure
                if pd.notna(row["a_sio2"]):
                    kwargs["a_sio2"] = row["a_sio2"]
                if pd.notna(row["a_tio2"]):
                    kwargs["a_tio2"] = row["a_tio2"]
                res = cal.temperature(row["content_ppm"], **kwargs)
        t_c.append(float(res["T_C"].iloc[0]) if "T_C" in res else np.nan)
        p_kbar.append(float(res["P_kbar"].iloc[0]) if "P_kbar" in res else np.nan)
        in_range.append(bool(res["in_range"].iloc[0]))
    out = table.copy()
    out["T_C"] = t_c
    out["P_kbar"] = p_kbar
    out["diff_C"] = out["T_C"] - out["expected_T_C"]
    out["diff_kbar"] = out["P_kbar"] - out["expected_P_kbar"]
    is_p = out["expected_P_kbar"].notna()
    out["passed"] = np.where(
        is_p,
        np.abs(out["diff_kbar"]) <= out["tol_kbar"],
        np.abs(out["diff_C"]) <= out["tol_C"],
    )
    out["in_range"] = in_range
    return out
