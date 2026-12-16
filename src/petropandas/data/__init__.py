import importlib.resources

import pandas as pd

res = importlib.resources.files("petropandas").joinpath("data")

src = res.joinpath("avgpelite.csv")
with importlib.resources.as_file(src) as f:
    avgpelite = pd.read_csv(f)

src = res.joinpath("bulk.csv")
with importlib.resources.as_file(src) as f:
    bulk = pd.read_csv(f)

src = res.joinpath("grt_profile.csv")
with importlib.resources.as_file(src) as f:
    grt_profile = pd.read_csv(f)

src = res.joinpath("minerals.csv")
with importlib.resources.as_file(src) as f:
    minerals = pd.read_csv(f)

# ---------------------------------------------------------------------------
# Mass-transfer validation datasets, transcribed from the publications cited
# below. Values are reproduced as printed; quirks of the sources are kept.
# ---------------------------------------------------------------------------

# Grant, J. A. (1986) The isocon diagram -- a simple solution to Gresens'
# equation for metasomatic alteration. Economic Geology 81, 1976-1982,
# doi:10.2113/gsecongeo.81.8.1976. Migmatite paleosome (protolith),
# melanosome (altered) and leucosome; wt% oxides, total Fe as Fe2O3t.
src = res.joinpath("grant1986.csv")
with importlib.resources.as_file(src) as f:
    grant1986 = pd.read_csv(f)

# Leitch, C. H. B. & Day, S. J. (1990) NEWGRES: a Turbo Pascal program to
# solve a modified version of Gresens' hydrothermal alteration equation.
# Computers & Geosciences 16, 925-932, doi:10.1016/0098-3004(90)90103-z.
# Bralorne 1551 vein wall rocks (Table 3); SG = specific gravity, Zr and Y
# in ppm, distance_m from the vein.
src = res.joinpath("leitch_day1990.csv")
with importlib.resources.as_file(src) as f:
    leitch_day1990 = pd.read_csv(f)

# Potdevin, J.-L. (1993) GRESENS 92: a simple Macintosh program of the
# Gresens method. Computers & Geosciences 19, 1229-1238,
# doi:10.1016/0098-3004(93)90027-3. Rouergue gabbro, undeformed (original)
# vs mylonite (altered), Fig. 2 data; traces in ppm, densities taken as 1.
src = res.joinpath("potdevin1993.csv")
with importlib.resources.as_file(src) as f:
    potdevin1993 = pd.read_csv(f)

# Riverin, G. & Hodgson, C. J. (1980) Wall-rock alteration at the Millenbach
# Cu-Zn mine, Noranda, Quebec. Economic Geology 75, 424-444,
# doi:10.2113/gsecongeo.75.3.424. Mean compositions per unit and alteration
# facies (Table 3, p. 433); density in g/cm3, n = number of analyses.
src = res.joinpath("riverin_hodgson1980.csv")
with importlib.resources.as_file(src) as f:
    riverin_hodgson1980 = pd.read_csv(f)

# Ague, J. J. & van Haren, J. L. M. (1996) Assessing metasomatic mass and
# volume changes using the bootstrap, with application to deep crustal
# hydrothermal alteration of marble. Economic Geology 91, 1169-1182,
# doi:10.2113/gsecongeo.91.7.1169. Wepawaug Schist marbles (Table 2,
# p. 1171): unaltered vs altered group; traces in ppm, grain density.
src = res.joinpath("ague_vanharen1996.csv")
with importlib.resources.as_file(src) as f:
    ague_vanharen1996 = pd.read_csv(f, dtype={"Label": str})

# Benchmarks for `petropandas.thermobaro`, extracted from the publications cited in
# the `source` and `locator` columns. `kind` says where `expected_T_C` comes
# from: "printed" (in the paper), "secondary" (printed in a paper that quotes the
# calibration) or "recomputed" (independent implementation, not petropandas).
# `thermobaro.benchmark()` runs them; `options` is "key=value;key=value".
src = res.joinpath("thermobaro_benchmarks.csv")
with importlib.resources.as_file(src) as f:
    thermobaro_benchmarks = pd.read_csv(f, dtype={"options": str})

# Hodges and Spear (1982), Mt. Moosilauke: Tables 2 and 3 (garnet cations per
# 12 O, biotite cations per 22 O) of seven garnet-biotite pairs and the
# temperatures of Table 8 at 3.76 kbar for W_MgMn = 3500, 3000, 2000, 1000, 0 cal.
src = res.joinpath("hodges_spear1982.csv")
with importlib.resources.as_file(src) as f:
    hodges_spear1982 = pd.read_csv(f)

# Ferry and Spear (1978), Table 2A: experimental temperature (C) and ln K of
# (Mg/Fe)garnet / (Mg/Fe)biotite at 2.07 kbar.
src = res.joinpath("ferry_spear1978.csv")
with importlib.resources.as_file(src) as f:
    ferry_spear1978 = pd.read_csv(f)

# ---------------------------------------------------------------------------
# CIPW norm validation datasets, transcribed from the publications cited
# below (rebuilt by scripts/extract_cipw_datasets.py). Values are reproduced
# as printed; columns ``norm_*`` hold the norm the authors published.
# ---------------------------------------------------------------------------

# Al-Mishwat, A. T. (2015) CIPWFULL: a program for the CIPW norm.
# Mathematical Geosciences 47, 441-453, doi:10.1007/s11004-014-9568-4,
# Online Resource 5: 119 analyses of volcanic (V) and plutonic (P) rocks from
# textbooks, with the CIPWFULL norm (Fe2O3/FeO adjusted by its own rule, so
# compare with fe_adjust="none" only where both iron oxides are given).
src = res.joinpath("cipw_almishwat2015.csv")
with importlib.resources.as_file(src) as f:
    cipw_almishwat2015 = pd.read_csv(f)

# Al-Mishwat (2015), Online Resource 1: ten rocks normed with the measured
# iron, all iron as Fe2O3 and all iron as FeO (column Fe_treatment).
src = res.joinpath("cipw_almishwat2015_fe.csv")
with importlib.resources.as_file(src) as f:
    cipw_almishwat2015_fe = pd.read_csv(f)

# Pruseth, K. L. (2009) An algorithm and program for the CIPW norm. Journal of
# Earth System Science 118, 101-113, doi:10.1007/s12040-009-0010-1: the worked
# examples (an iron-rich ultrabasic rock with the iron as analysed and
# partitioned with Le Maitre, 1976, and the comparison with SINCLAS).
src = res.joinpath("cipw_pruseth2009.csv")
with importlib.resources.as_file(src) as f:
    cipw_pruseth2009 = pd.read_csv(f)

# Example laboratory reports for `petropandas.io` (synthetic values in the
# exact layouts of Bureau Veritas and its predecessor ACME): paths, keyed by
# file name, for use with `petropandas.io.read_bureau_veritas`.
reports = {
    p.name: p for p in res.joinpath("reports").iterdir() if p.name.endswith(".csv")
}

__all__ = [
    "ague_vanharen1996",
    "avgpelite",
    "bulk",
    "cipw_almishwat2015",
    "cipw_almishwat2015_fe",
    "cipw_pruseth2009",
    "ferry_spear1978",
    "grant1986",
    "grt_profile",
    "hodges_spear1982",
    "leitch_day1990",
    "minerals",
    "potdevin1993",
    "reports",
    "riverin_hodgson1980",
    "thermobaro_benchmarks",
]
