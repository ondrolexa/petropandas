"""Compute the numbers frozen by the characterization snapshot.

Shared by ``tests/test_characterization.py`` and
``scripts/make_characterization.py`` (which rewrites the snapshot deliberately).
Every mineral and hpxeos phase is run on the bundled ``data.minerals`` analyses
of the matching mineral name; failures are recorded as text so that a change
from "works" to "raises" (or back) is caught too.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import petropandas as pp
from petropandas import data, thermobaro
from petropandas._minerals import (
    Amp,
    Bt,
    Chl,
    Cld,
    Cpx,
    Crd,
    Ep,
    Fsp,
    Grt,
    Ilm,
    Kfs,
    Mag,
    Ms,
    Ol,
    Opx,
    Pl,
    Spl,
    St,
)  # fmt: skip
from petropandas.hpxeos import igneous, metabasite, metapelite

SNAPSHOT = Path(__file__).parent / "data" / "characterization" / "snapshot.csv.gz"

#: garnet end-members by matrix inversion (formerly the mineral ``GrtFe3``)
GRT_MATRIX = Grt.variant(end_member_method="matrix")

#: bundled ``Mineral`` column value -> built-in minerals run on those analyses
MINERALS = {
    "Garnet": [Grt, GRT_MATRIX],
    "Biotite": [Bt],
    "Plagioclase": [Fsp, Pl],
    "K-feldspar": [Fsp, Kfs],
    "Olivine": [Ol],
    "Magnetite": [Mag],
    "Clinopyroxene": [Cpx],
    "Augite": [Cpx],
    "Omphacite": [Cpx],
    "Orthopyroxene": [Opx],
    "Amphibole": [Amp],
    "Staurolite": [St],
    "Muscovite": [Ms],
    "Chlorite": [Chl],
    "Epidote": [Ep],
    "Chloritoid": [Cld],
    "Cordierite": [Crd],
    "Ilmenite": [Ilm],
    "Spinel": [Spl],
}

#: bundled ``Mineral`` column value -> hpxeos phases
PHASES = {
    "Garnet": ["TC_g"],
    "Biotite": ["TC_bi"],
    "Plagioclase": ["TC_pl4tr"],
    "K-feldspar": ["TC_k4tr"],
    "Muscovite": ["TC_mu"],
    "Chlorite": ["TC_chl"],
    "Staurolite": ["TC_st"],
    "Cordierite": ["TC_cd"],
    "Chloritoid": ["TC_ctd"],
    "Epidote": ["TC_ep"],
    "Spinel": ["TC_sp"],
    "Ilmenite": ["TC_ilmm"],
    "Orthopyroxene": ["TC_opx"],
    "Sapphirine": ["TC_sa"],
    "Margarite": ["TC_ma"],
    "Amphibole": ["TC_hb"],
    "Augite": ["TC_aug"],
    "Omphacite": ["TC_dio"],
    "Olivine": ["TC_ol"],
}

_ANALYSES = ("apfu", "site_allocations", "end_members", "check_stoichiometry")


def _phase(name: str):
    for mod in (metapelite, metabasite, igneous):
        if hasattr(mod, name):
            return getattr(mod, name)
    msg = f"unknown phase {name}"
    raise KeyError(msg)


def _oxides(rows: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in rows.columns if c in pp.ALIASES or c in _OXIDE_COLS]
    return rows[cols].astype(float).fillna(0.0).reset_index(drop=True)


_OXIDE_COLS = [
    "SiO2",
    "TiO2",
    "Al2O3",
    "Cr2O3",
    "Fe2O3",
    "FeO",
    "MnO",
    "MgO",
    "CaO",
    "Na2O",
    "K2O",
    "ZnO",
    "F",
    "Cl",
]


def _flat(df: pd.DataFrame | pd.Series) -> pd.DataFrame:
    if isinstance(df, pd.Series):
        df = df.to_frame()
    out = df.copy()
    out.columns = [
        "|".join(map(str, c)) if isinstance(c, tuple) else str(c) for c in out.columns
    ]
    return out


def compute_all() -> dict[str, pd.DataFrame]:
    """``{key: DataFrame}`` of every frozen result."""
    out: dict[str, pd.DataFrame] = {}
    minerals = data.minerals
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name, group in minerals.groupby("Mineral"):
            ox = _oxides(group)
            targets = [
                ("GarnetFe3+Fe3" if m is GRT_MATRIX else m.name, m)
                for m in MINERALS.get(name, [])
            ]
            targets += [(p, _phase(p)) for p in PHASES.get(name, [])]
            for label, mineral in targets:
                for fn in _ANALYSES:
                    key = f"{name}/{label}/{fn}"
                    try:
                        res = getattr(ox.mineral, fn)(mineral)
                    except Exception as exc:  # noqa: BLE001
                        out[key] = pd.DataFrame({"error": [f"{type(exc).__name__}"]})
                        continue
                    out[key] = _flat(res)
                try:
                    out[f"{name}/{label}/quality"] = _flat(
                        ox.mineral.stoichiometry_quality(mineral)
                    )
                except Exception as exc:  # noqa: BLE001
                    out[f"{name}/{label}/quality"] = pd.DataFrame(
                        {"error": [type(exc).__name__]}
                    )
        bench = thermobaro.benchmark()
        out["thermobaro/benchmark"] = (
            bench[["case_id", "T_C", "P_kbar", "in_range"]]
            .assign(in_range=lambda d: d["in_range"].astype(float))
            .set_index("case_id")
        )
    return out


def to_long(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    parts = []
    for key, df in frames.items():
        df = df.copy()
        df.index = df.index.astype(str)
        stacked = df.stack(future_stack=True) if len(df.columns) else df.iloc[:, :0]
        long = stacked.rename("value").reset_index()
        long.columns = ["row", "col", "value"]
        long.insert(0, "key", key)
        parts.append(long)
    return pd.concat(parts, ignore_index=True)


def write_snapshot() -> None:
    to_long(compute_all()).to_csv(SNAPSHOT, index=False, float_format="%.12g")


def load_snapshot() -> pd.DataFrame:
    return pd.read_csv(SNAPSHOT, dtype={"row": str, "col": str, "value": str})


__all__ = ["compute_all", "load_snapshot", "np", "to_long", "write_snapshot"]
