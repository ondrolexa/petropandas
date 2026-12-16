"""petropandas — electron microprobe mineral analysis toolkit built on pandas."""

__version__ = "0.3.0"

import functools

import pandas as pd

from petropandas import ima, io, thermobaro
from petropandas._accessors import (
    BulkAccessor,
    CationsAccessor,
    ElementsAccessor,
    MineralAccessor,
    MolesAccessor,
    OxidesAccessor,
)
from petropandas._censored import CensoredData, PooledEstimate, rubin_pool
from petropandas._config import PPConfig, ppconfig
from petropandas._core import ALIASES, MW
from petropandas._database import PetroDB
from petropandas._masstransfer import (
    GresensResult,
    IsoconResult,
    alr_inv,
    clr_inv,
    helmert_sbp,
    ilr_inv,
    pivot_sbp,
    sbp_contrast,
)
from petropandas._minerals import (
    Amp,
    Ap,
    Bt,
    Cc,
    Chl,
    Cld,
    Cpx,
    Crd,
    Dol,
    Ep,
    Fsp,
    Grt,
    Ilm,
    Kfs,
    Mag,
    Mineral,
    MineralDatabase,
    Ms,
    Ol,
    Opx,
    Pl,
    Qz,
    Rt,
    Spl,
    St,
    Ttn,
    Zrn,
    mdb,
)
from petropandas._plotting import (
    CalibrationComparePlot,
    GainLossPlot,
    GresensPlot,
    IsoconPlot,
    ProfilePlot,
    PTPlot,
    ScatterPlot,
    TernaryPlot,
)
from petropandas._series import MineralSeriesAccessor

__all__ = [
    "ALIASES",
    "MW",
    "Amp",
    "Ap",
    "Bt",
    "BulkAccessor",
    "CalibrationComparePlot",
    "CationsAccessor",
    "Cc",
    "CensoredData",
    "Chl",
    "Cld",
    "Cpx",
    "Crd",
    "Dol",
    "ElementsAccessor",
    "Ep",
    "Fsp",
    "GainLossPlot",
    "GresensPlot",
    "GresensResult",
    "Grt",
    "Ilm",
    "IsoconPlot",
    "IsoconResult",
    "Kfs",
    "Mag",
    "Mineral",
    "MineralAccessor",
    "MineralDatabase",
    "MineralSeriesAccessor",
    "MolesAccessor",
    "Ms",
    "Ol",
    "Opx",
    "OxidesAccessor",
    "PPConfig",
    "PTPlot",
    "PetroDB",
    "Pl",
    "PooledEstimate",
    "ProfilePlot",
    "Qz",
    "Rt",
    "ScatterPlot",
    "Spl",
    "St",
    "TernaryPlot",
    "Ttn",
    "Zrn",
    "alr_inv",
    "clr_inv",
    "helmert_sbp",
    "ilr_inv",
    "ima",
    "io",
    "mdb",
    "pd",
    "pivot_sbp",
    "ppconfig",
    "rubin_pool",
    "sbp_contrast",
    "thermobaro",
]

# Intercept and inject engine="calamine" as the default
pd.read_excel = functools.partial(pd.read_excel, engine="calamine")
