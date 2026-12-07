"""petropandas — electron microprobe mineral analysis toolkit built on pandas."""

__version__ = "0.2.5"

import functools

import pandas as pd

from petropandas import io
from petropandas._accessors import (
    BulkAccessor,
    CationsAccessor,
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
    Bt,
    Chl,
    Cld,
    Cpx,
    Crd,
    Ep,
    Fsp,
    Grt,
    GrtFe3,
    Ilm,
    Mineral,
    MineralDatabase,
    Ms,
    Opx,
    Spl,
    St,
    Ttn,
    mdb,
)
from petropandas._plotting import (
    GainLossPlot,
    GresensPlot,
    IsoconPlot,
    ProfilePlot,
    ScatterPlot,
    TernaryPlot,
)
from petropandas._series import MineralSeriesAccessor

__all__ = [
    "ALIASES",
    "MW",
    "Amp",
    "Bt",
    "BulkAccessor",
    "CationsAccessor",
    "CensoredData",
    "Chl",
    "Cld",
    "Cpx",
    "Crd",
    "Ep",
    "Fsp",
    "GainLossPlot",
    "GresensPlot",
    "GresensResult",
    "Grt",
    "GrtFe3",
    "Ilm",
    "IsoconPlot",
    "IsoconResult",
    "Mineral",
    "MineralAccessor",
    "MineralDatabase",
    "MineralSeriesAccessor",
    "MolesAccessor",
    "Ms",
    "Opx",
    "OxidesAccessor",
    "PPConfig",
    "PetroDB",
    "PooledEstimate",
    "ProfilePlot",
    "ScatterPlot",
    "Spl",
    "St",
    "TernaryPlot",
    "Ttn",
    "alr_inv",
    "clr_inv",
    "helmert_sbp",
    "ilr_inv",
    "io",
    "mdb",
    "pd",
    "pivot_sbp",
    "ppconfig",
    "rubin_pool",
    "sbp_contrast",
]

# Intercept and inject engine="calamine" as the default
pd.read_excel = functools.partial(pd.read_excel, engine="calamine")
