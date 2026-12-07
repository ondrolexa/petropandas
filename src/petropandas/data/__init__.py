import importlib.resources

import pandas as pd

res = importlib.resources.files("petropandas").joinpath("data")

src = res.joinpath("avgpelite.csv")
with importlib.resources.as_file(src) as f:
    avgpelite = pd.read_csv(f)

src = res.joinpath("bulk.csv")
with importlib.resources.as_file(src) as f:
    bulk = pd.read_csv(f)

src = res.joinpath("sazava.csv")
with importlib.resources.as_file(src) as f:
    sazava = pd.read_csv(f)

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
    "grant1986",
    "grt_profile",
    "leitch_day1990",
    "minerals",
    "potdevin1993",
    "reports",
    "riverin_hodgson1980",
    "sazava",
]
