"""Mass-transfer (isocon, Gresens) and CoDa tests.

Expected values and tolerances are the published numbers checked by the
MassTransfer vault's ``check_examples.py``; a failing test is a finding,
never a reason to adjust the expected value.
"""

import numpy as np
import pandas as pd
import pytest

from petropandas import _masstransfer as mt
from petropandas import alr_inv, clr_inv, ilr_inv, pivot_sbp, sbp_contrast

# --- Grant (1986) -----------------------------------------------------------


def test_grant1986_slope_fe2o3_immobile(grant1986):
    r = grant1986.bulk.isocon("paleosome", frame="immobile", immobile=["Fe2O3"])
    assert r.slope["melanosome"] == pytest.approx(1.955, abs=1e-3)
    assert r.frame == "immobile"
    assert r.immobile == ("Fe2O3",)
    assert "paleosome" not in r.altered.index


def test_grant1986_table4_mass_remaining(grant1986):
    # Table 4 col. 4 was computed with Grant's rounded slope 1.96 (Fig. 6)
    r = grant1986.bulk.isocon("paleosome", frame="slope", slope=1.96)
    remaining = r.dC.loc["melanosome"] + r.ref
    col4 = [24.96, 0.43, 10.38, 4.42, 0.06, 3.54, 3.40, 1.71, 1.85, 0.28]
    np.testing.assert_allclose(remaining.to_numpy(), col4, atol=0.006)


def test_isocon_dC_rel_mass_consistency(grant1986):
    r = grant1986.bulk.isocon("paleosome", frame="immobile", immobile=["Fe2O3"])
    s = r.slope["melanosome"]
    np.testing.assert_allclose(
        r.dC.loc["melanosome"], r.altered.loc["melanosome"] / s - r.ref
    )
    np.testing.assert_allclose(r.rel.loc["melanosome"], r.dC.loc["melanosome"] / r.ref)
    assert r.dC.loc["melanosome", "Fe2O3"] == pytest.approx(0.0, abs=1e-12)
    assert r.mass_change["melanosome"] == pytest.approx(1 / s - 1)
    assert r.volume_change is None


def test_isocon_ref_as_series_and_single_row_frame(grant1986):
    ref = grant1986.loc["paleosome"]
    altered = grant1986.loc[["melanosome"]]
    by_label = grant1986.bulk.isocon("paleosome", frame="mass")
    by_series = altered.bulk.isocon(ref, frame="mass")
    by_frame = altered.bulk.isocon(grant1986.loc[["paleosome"]], frame="mass")
    for r in (by_series, by_frame):
        pd.testing.assert_series_equal(
            r.dC.loc["melanosome"], by_label.dC.loc["melanosome"]
        )


def test_isocon_mass_and_volume_frames(grant1986):
    df = grant1986.assign(rho=[2.70, 2.90, 2.60])
    m = df.bulk.isocon("paleosome", frame="mass", density="rho")
    v = df.bulk.isocon("paleosome", frame="volume", density="rho")
    assert (m.slope == 1).all()
    assert v.ref_density == pytest.approx(2.70)
    np.testing.assert_allclose(v.slope, 2.70 / np.array([2.90, 2.60]))
    np.testing.assert_allclose(v.volume_change, 0.0, atol=1e-12)
    assert m.volume_change["melanosome"] == pytest.approx(2.70 / 2.90 - 1)


def test_isocon_summary(grant1986):
    s = grant1986.bulk.isocon(
        "paleosome", frame="immobile", immobile=["Fe2O3"]
    ).summary()
    assert list(s.columns) == [
        "slope",
        "mass_change",
        "volume_change",
        "frame",
        "immobile",
    ]
    assert s.loc["melanosome", "immobile"] == "Fe2O3"


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"frame": "nonsense"}, "frame must be one of"),
        ({"frame": "volume"}, "needs both density"),
        ({"frame": "immobile"}, "needs immobile"),
        ({"frame": "immobile", "immobile": ["Zr"]}, "not among the parts"),
        ({"frame": "slope"}, "needs slope"),
    ],
)
def test_isocon_frame_errors(grant1986, kwargs, match):
    with pytest.raises(ValueError, match=match):
        grant1986.bulk.isocon("paleosome", **kwargs)


def test_isocon_requires_frame(grant1986):
    with pytest.raises(TypeError):
        grant1986.bulk.isocon("paleosome")


def test_isocon_unknown_reference_label(grant1986):
    with pytest.raises(ValueError, match="not a row label"):
        grant1986.bulk.isocon("nope", frame="mass")


def test_slope_immobile_fits():
    CO = np.array([1.0, 2.0])
    CA = np.array([[2.0, 3.0]])
    assert mt.slope_immobile(CO, CA, fit="lsq")[0] == pytest.approx(8 / 5)
    assert mt.slope_immobile(CO, CA, fit="sum")[0] == pytest.approx(5 / 3)
    with pytest.raises(ValueError, match="fit must be"):
        mt.slope_immobile(CO, CA, fit="eye")


# --- Ague & van Haren (1996) --------------------------------------------------

AGUE_IMMOBILE = ["Zr", "Zn", "Ni", "Nb", "Co"]


@pytest.fixture()
def ague_result(wepawaug):
    unaltered = wepawaug[wepawaug["group"] == "unaltered"]
    altered = wepawaug[wepawaug["group"] == "altered"]
    aml_A = altered.bulk.centre(columns=["LOI"])
    return aml_A.bulk.isocon(
        unaltered,
        frame="immobile",
        immobile=AGUE_IMMOBILE,
        fit="sum",
        density=float(altered["density"].mean()),
        ref_density="density",  # read from the unaltered suite (mean)
        columns=["LOI"],
    )


def test_ague_altered_k2o_mean_and_2sd(wepawaug):
    k2o = wepawaug.loc[wepawaug["group"] == "altered", "K2O"]
    assert k2o.mean() == pytest.approx(0.58, abs=0.005)
    assert 2 * k2o.std(ddof=1) == pytest.approx(1.20, abs=0.01)


def test_ague_reference_ratio(ague_result):
    # Ague's r = C^O/C^A of the immobile set = 1 / Grant slope (p. 1179)
    assert 1 / ague_result.slope.iloc[0] == pytest.approx(0.74, abs=0.005)


def test_ague_table4_best_estimates(ague_result):
    tau = 100 * ague_result.rel.iloc[0]
    sel = ["LOI", "SiO2", "TiO2", "K2O", "Rb", "Sr", "Ba"]
    np.testing.assert_allclose(
        tau[sel].to_numpy(), [-52, -22, -20, -91, -86, -45, -92], atol=1.6
    )


def test_ague_total_mass_change(ague_result):
    assert 100 * ague_result.mass_change.iloc[0] == pytest.approx(-27, abs=1.6)


def test_ague_volume_change(ague_result):
    # p. 1179: grain densities 2.79 -> 3.01; vault reproduction -31.3 vs -32
    assert ague_result.ref_density == pytest.approx(2.79, abs=0.006)
    assert 100 * ague_result.volume_change.iloc[0] == pytest.approx(-32, abs=1.0)


def test_ague_mean_grain_densities(wepawaug):
    rho = wepawaug.groupby("group")["density"].mean()
    np.testing.assert_allclose(
        [rho["unaltered"], rho["altered"]], [2.79, 3.01], atol=0.006
    )


def test_centre_keeps_ppm_units_and_closes_to_100(wepawaug):
    c = wepawaug.bulk.centre(groupby="group", columns=["LOI"])
    assert list(c.index) == ["altered", "unaltered"]
    ppm = ["Rb", "Sr", "Ba", "Zr", "Zn", "Ni", "Nb", "Co"]
    total = c.drop(columns=ppm).sum(axis=1) + c[ppm].sum(axis=1) * 1e-4
    np.testing.assert_allclose(total, 100.0)
    assert c.loc["unaltered", "Sr"] > 100  # still ppm, not wt%


# --- Gresens (1967), Leitch & Day (1990), Potdevin (1993) ----------------------

LD_TABLE3 = {
    "C032/1": (-0.2114, -0.2871, 0.0913),
    "C032/3": (0.2058, 0.1111, 0.1896),
    "C032/8": (-0.1999, -0.2091, 0.0202),
}


@pytest.mark.parametrize("sample", sorted(LD_TABLE3))
def test_leitch_day_table3_log_fv(bralorne, sample):
    g = bralorne.bulk.gresens("C093", density="SG")
    got = g.log_fv(["Al2O3", "TiO2", "Zr"]).loc[sample]
    np.testing.assert_allclose(got[:3].to_numpy(), LD_TABLE3[sample], atol=1.5e-4)


def test_leitch_day_mean_log_fv(bralorne):
    g = bralorne.bulk.gresens("C093", density="SG")
    mean = g.log_fv(["Al2O3", "TiO2", "Zr"]).loc["C032/3", "mean"]
    assert mean == pytest.approx(0.1688, abs=1e-4)


@pytest.mark.parametrize(
    ("immobile", "expected"),
    [("K2O", (-30.02, -9.35)), ("CaO", (24.71, 7.76))],
)
def test_potdevin_table1(rouergue, immobile, expected):
    g = rouergue.bulk.gresens("undeformed", density="density_rel")
    x = g.x(g.fv_at_zero[immobile]).loc["mylonite", ["SiO2", "Al2O3"]]
    np.testing.assert_allclose(x.to_numpy(), expected, atol=0.01)
    assert g.x(g.fv_at_zero[immobile]).loc["mylonite", immobile] == pytest.approx(0)


def test_gresens_matches_isocon(rouergue):
    # x_n at f_v = (rho^O/rho^A) / slope equals the isocon dC
    iso = rouergue.bulk.isocon("undeformed", frame="immobile", immobile=["TiO2"])
    g = rouergue.bulk.gresens("undeformed", density=1.0, ref_density=1.0)
    fv = 1 / iso.slope
    pd.testing.assert_frame_equal(g.x(fv), iso.dC)
    pd.testing.assert_frame_equal(g.x(fv, relative=True), iso.rel)


def test_gresens_needs_densities(rouergue):
    with pytest.raises(ValueError, match="needs both density"):
        rouergue.bulk.gresens("undeformed", density=None)


# --- Compositional data (Egozcue & Pawlowsky-Glahn 2019) ---------------------

FIVE = ["And", "Ara", "Ast", "IBal", "ICan"]


def test_epg_table1_perturbation_difference(mhgi):
    x0, x1 = mhgi.loc[2000, FIVE], mhgi.loc[2001, FIVE]
    np.testing.assert_allclose(
        mt.perturb_diff(x1, x0, kappa=1.0),
        [0.2005, 0.1988, 0.2011, 0.1992, 0.2004],
        atol=6e-5,
    )


def test_epg_balance(mhgi):
    b = mt.balance(mhgi.loc[[2000, 2014]], ["IBal", "ICan"], ["Ceu", "Mel"])
    np.testing.assert_allclose(b, [0.164, 0.132], atol=5e-4)


def test_clr_rows_sum_to_zero(mhgi):
    assert np.abs(mt.clr(mhgi).sum(axis=1)).max() < 1e-12


def test_pivot_contrast_identity():
    V = sbp_contrast(pivot_sbp(19))
    np.testing.assert_allclose(V @ V.T, np.eye(19) - np.ones((19, 19)) / 19, atol=1e-12)


def test_invalid_sbp_raises():
    with pytest.raises(ValueError, match="orthonormal|at least one"):
        sbp_contrast([[1, 1, 0], [1, -1, 0]])


def test_ilr_alr_clr_round_trips(mhgi):
    closed = mt.closure(mhgi, kappa=1.0)
    np.testing.assert_allclose(ilr_inv(mt.ilr(mhgi), kappa=1.0), closed, atol=1e-12)
    np.testing.assert_allclose(alr_inv(mt.alr(mhgi.to_numpy()), kappa=1.0), closed)
    np.testing.assert_allclose(clr_inv(mt.clr(mhgi), kappa=1.0), closed, atol=1e-12)


def test_aitchison_distance_pairwise_form(mhgi):
    X = mhgi.to_numpy(dtype=float)
    lx0, lx1 = np.log(X[0]), np.log(X[1])
    d_pair = np.sqrt(
        np.sum(((lx0[:, None] - lx0) - (lx1[:, None] - lx1)) ** 2) / (2 * 19)
    )
    assert mt.aitchison_distance(X[0], X[1]) == pytest.approx(d_pair, abs=1e-12)


def test_total_variance(mhgi):
    t = mt.total_variance(mhgi, convention="sum")
    assert t == pytest.approx(0.022, abs=5e-4)
    assert t == pytest.approx(mt.variation_matrix(mhgi).to_numpy().sum() / (2 * 19))
    assert mt.total_variance(mhgi, convention="mean") == pytest.approx(t / 19)
    with pytest.raises(ValueError, match="convention"):
        mt.total_variance(mhgi, convention="average")


# --- CoDa accessor methods ---------------------------------------------------


def test_bulk_closure_and_clr(wepawaug):
    closed = wepawaug.bulk.closure(columns=["LOI"])
    assert "Total" not in closed.columns
    assert closed.loc["27", "Sr"] > 100  # ppm kept
    clr = wepawaug.bulk.clr(columns=["LOI"])
    assert clr.attrs["petro_units"] == "clr"
    np.testing.assert_allclose(clr.sum(axis=1), 0.0, atol=1e-12)
    back = clr_inv(clr)
    ppm = ["Rb", "Sr", "Ba", "Zr", "Zn", "Ni", "Nb", "Co"]
    common = closed.assign(**{c: closed[c] * 1e-4 for c in ppm})
    np.testing.assert_allclose(back, common, rtol=1e-10)


def test_bulk_alr_and_ilr(grant1986):
    alr = grant1986.bulk.alr("SiO2")
    assert "SiO2" not in alr.columns
    back = alr_inv(alr, "SiO2")[grant1986.bulk().columns]
    np.testing.assert_allclose(back, grant1986.bulk.closure())
    ilr = grant1986.bulk.ilr()
    assert list(ilr.columns) == [f"ilr{i}" for i in range(1, 10)]
    parts = list(grant1986.bulk().columns)
    np.testing.assert_allclose(
        ilr_inv(ilr, parts=parts), grant1986.bulk.closure(), atol=1e-12
    )


def test_bulk_ilr_custom_sbp(grant1986):
    sbp = pd.DataFrame(pivot_sbp(10)[::-1].copy(), columns=grant1986.bulk().columns)
    assert grant1986.bulk.ilr(sbp).shape == (3, 9)


def test_bulk_perturb_and_distance(grant1986):
    ref = grant1986.loc["paleosome"]
    diff = grant1986.bulk.perturb_diff(ref)
    np.testing.assert_allclose(diff.loc["paleosome"], 10.0)  # neutral element
    d = grant1986.bulk.aitchison_distance(ref)
    assert d["paleosome"] == pytest.approx(0.0, abs=1e-12)
    assert d["melanosome"] > 0
    back = grant1986.bulk.perturb(ref)
    assert back.shape == (3, 10)


def test_bulk_total_variance_requires_convention(grant1986):
    with pytest.raises(TypeError):
        grant1986.bulk.total_variance()
    assert grant1986.bulk.total_variance(convention="sum") > 0
    assert grant1986.bulk.variation_matrix().shape == (10, 10)


def test_log_ratio_zero_raises(grant1986):
    df = grant1986.copy()
    df.loc["leucosome", "MnO"] = 0.0
    with pytest.raises(ValueError, match=r"strictly positive.*MnO"):
        df.bulk.clr()


def test_units_override(grant1986):
    df = grant1986.assign(Zr=[150.0, 300.0, 40.0])
    auto = df.bulk.closure()  # Zr detected as ppm: scaled for closure, back to ppm
    wt = df.bulk.closure(units={"Zr": "wt%"})  # Zr in wt%: dominates the closure
    assert auto.loc["paleosome", "Zr"] > 100
    assert wt.loc["paleosome", "Zr"] < 100
    assert auto.attrs["petro_part_units"]["Zr"] == "ppm"
    with pytest.raises(ValueError, match="not among the parts"):
        df.bulk.closure(units={"Rb": "ppm"})
