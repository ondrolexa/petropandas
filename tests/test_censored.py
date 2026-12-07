"""Zeros, detection limits, negatives and missing values."""

import math

import numpy as np
import pandas as pd
import pytest

from petropandas import _censored as cz


@pytest.fixture()
def lab():
    """A lab export: strings for censored cells, ppm traces, a missing value."""
    return pd.DataFrame(
        {
            "SiO2": [60.0, 55.0, 70.0, 65.0],
            "Al2O3": [15.0, 17.0, 13.0, 14.0],
            "MgO": [3.0, "<0.05", 1.0, 2.0],
            "Rb": [120.0, 80.0, "bdl", 95.0],
            "Cr": [40.0, 30.0, 25.0, np.nan],
        },
        index=list("abcd"),
    )


def test_parse_cell():
    assert cz.parse_cell("<0.01") == (pytest.approx(math.nan, nan_ok=True), "bdl", 0.01)
    assert cz.parse_cell(" < 5 ")[1:] == ("bdl", 5.0)
    assert cz.parse_cell("n.d.")[1] == "bdl"
    assert cz.parse_cell("n.a.")[1] == "mar"
    assert cz.parse_cell(np.nan)[1] == "mar"
    assert cz.parse_cell("1,5")[0] == 1.5
    with pytest.raises(ValueError, match="Cannot read"):
        cz.parse_cell("lots")


def test_classify_codes_and_limits():
    raw = pd.DataFrame({"A": [1.0, 0.0, -0.2, 0.05], "B": [2.0, 3.0, 4.0, np.nan]})
    with pytest.raises(ValueError, match="negative='bdl'"):
        cz.classify(raw)
    cd = cz.classify(raw, negative="bdl", dl={"A": 0.1})
    assert list(cd.status["A"]) == ["obs", "bdl", "bdl", "bdl"]  # 0.05 < dl 0.1
    np.testing.assert_allclose(cd.dl["A"].iloc[1:], [0.1, 0.2, 0.1])  # -0.2 wins
    assert list(cd.status["B"]) == ["obs", "obs", "obs", "mar"]
    s = cd.summary()
    assert s.loc["A", "bdl"] == 3 and s.loc["B", "mar"] == 1
    sz = cz.classify(raw.iloc[:2], zero="structural")
    assert sz.status.loc[1, "A"] == "sz"


def test_cleaning_reads_censored_strings(lab):
    # the mineral/oxide pipeline sees censored cells as absent (0)
    ox = lab.oxides()
    assert ox.loc["b", "MgO"] == 0.0
    assert lab.bulk().loc["c", "Rb"] == 0.0


def test_missing_summary_on_raw_cells(lab):
    s = lab.bulk.missing_summary()
    assert s.loc["MgO", "bdl"] == 1
    assert s.loc["Rb", "bdl"] == 1
    assert s.loc["Cr", "mar"] == 1
    assert s.loc["SiO2", "obs"] == 4


def test_log_ratio_error_explains(lab):
    with pytest.raises(ValueError, match=r"MgO: 1 zero/BDL.*Cr: 1 missing"):
        lab.bulk.clr()


@pytest.mark.filterwarnings("ignore:Parts .* are censored")
def test_mult_replacement_keeps_observed_values(lab):
    out = lab.bulk.replace_zeros(dl={"Rb": 2.0}, missing="drop_rows")
    assert list(out.index) == ["a", "b", "c"]  # row d has a missing Cr
    # observed values are kept as measured (zCompositions >= 1.5)
    assert out.loc["b", "SiO2"] == 55.0
    assert out.loc["b", "Rb"] == pytest.approx(80.0)
    # the replaced part takes the share frac*dl/c of the new row total, with
    # c the observed total in the common unit (wt%; Rb and Cr are ppm)
    c = 55 + 17 + 80e-4 + 30e-4
    total = c + out.loc["b", "MgO"]
    assert out.loc["b", "MgO"] / total == pytest.approx(0.65 * 0.05 / c)
    # a detection limit in ppm stays in ppm
    c_c = 70 + 13 + 1 + 25e-4
    rb = out.loc["c", "Rb"] * 1e-4
    assert rb / (c_c + rb) == pytest.approx(0.65 * 2.0e-4 / c_c)
    assert np.isfinite(out.bulk.clr().to_numpy()).all()


@pytest.mark.filterwarnings("ignore:Parts .* are censored")
def test_mult_recloses_closed_data():
    df = pd.DataFrame({"SiO2": [60.0, 70.0], "Al2O3": [40.0, 29.9], "MgO": [0.0, 0.1]})
    out = df.oxides.replace_zeros(dl=0.05)
    np.testing.assert_allclose(out.sum(axis=1), 100.0)


def test_replacement_requires_limits_and_rejects_missing(lab):
    with pytest.raises(ValueError, match="without a detection limit"):
        lab.bulk.replace_zeros(missing="drop_rows")
    with pytest.raises(ValueError, match="missing values"):
        lab.bulk.replace_zeros(dl={"Rb": 2.0})


def test_structural_zeros_not_imputed():
    df = pd.DataFrame({"SiO2": [50.0, 60.0], "FeO": [10.0, 0.0], "Fe2O3": [2.0, 9.0]})
    with pytest.raises(ValueError, match="structural zeros"):
        df.bulk.replace_zeros(zero="structural", dl=0.01)
    am = df.bulk.amalgamate({"FeOt": ["FeO", "Fe2O3"]})
    assert np.isfinite(am.bulk.clr().to_numpy()).all()


@pytest.mark.filterwarnings("ignore:Parts .* are censored")
def test_additive_matches_r_zeroreplace():
    df = pd.DataFrame({"SiO2": [50.0, 60.0], "MgO": [0.0, 5.0]})
    out = df.oxides.replace_zeros("additive", dl=0.3)
    assert out.loc[0, "MgO"] == pytest.approx(0.2)  # 2/3 dl, no re-closure
    assert out.loc[0, "SiO2"] == 50.0


@pytest.mark.filterwarnings("ignore:Parts .* are censored")
def test_moles_convert_detection_limits():
    df = pd.DataFrame({"SiO2": [50.0, 60.0], "MgO": ["<0.3", 5.0]})
    mol = df.moles.replace_zeros("additive", dl=None)
    assert mol.attrs["petro_units"] == "moles"
    assert mol.loc[0, "MgO"] == pytest.approx(2 / 3 * 0.3 / 40.304, rel=1e-3)


def test_censored_normal_fit_recovers_parameters():
    rng = np.random.default_rng(0)
    y = rng.normal(1.0, 0.5, 20000)
    c = 0.8
    obs, cens = y[y >= c], np.full((y < c).sum(), c)
    mu, sigma = cz.censored_normal_fit(obs, cens)
    assert mu == pytest.approx(1.0, abs=0.02)
    assert sigma == pytest.approx(0.5, abs=0.02)


def test_lognormal_replacement():
    rng = np.random.default_rng(1)
    rb = np.exp(rng.normal(np.log(50), 0.6, 60))
    dl = 30.0
    df = pd.DataFrame({"SiO2": 60.0, "Al2O3": 15.0, "Rb": rb})
    df["Rb"] = df["Rb"].where(df["Rb"] >= dl, 0.0)
    out = df.bulk.replace_zeros("lognormal", dl={"Rb": dl})
    imputed = out.loc[df["Rb"] == 0, "Rb"]
    assert ((imputed > 0) & (imputed < dl)).all()
    assert imputed.nunique() == 1  # one limit -> one conditional mean


# --- lrEM -------------------------------------------------------------------------


def _alr_sample(n, seed=0):
    """Three parts with correlated log-ratios (alr divisor: part A)."""
    rng = np.random.default_rng(seed)
    z = rng.multivariate_normal([0.5, -1.0], [[0.3, 0.2], [0.2, 0.4]], n)
    return pd.DataFrame(
        {"A": 10.0, "B": 10.0 * np.exp(z[:, 0]), "C": 10.0 * np.exp(z[:, 1])}
    )


def test_lrem_missing_is_complete_case_regression():
    """Monotone bivariate pattern (C missing, A and B observed): the EM fixed
    point imputes the complete-case OLS prediction (Little & Rubin)."""
    df = _alr_sample(40)
    miss = df.index[::5]
    raw = df.astype(float)
    raw.loc[miss, "C"] = np.nan
    cd = cz.classify(raw)
    out = cz.replace_censored(cd, "lrem", impute_missing=True, tol=1e-12)
    keep = raw["C"].notna()
    x, y = np.log(raw["B"] / raw["A"]), np.log(raw["C"] / raw["A"])
    slope, icpt = np.polyfit(x[keep], y[keep], 1)
    pred = raw["A"][miss] * np.exp(icpt + slope * x[miss])
    np.testing.assert_allclose(out.loc[miss, "C"], pred, rtol=1e-8)
    pd.testing.assert_frame_equal(out[keep], df[keep].astype(float))


def test_lrem_censored_below_limit_and_recovers_mean():
    df = _alr_sample(600, seed=2)
    dl = float(df["C"].quantile(0.25))
    raw = df.copy()
    raw.loc[raw["C"] < dl, "C"] = 0.0
    cd = cz.classify(raw, dl={"C": dl})
    out = cz.replace_censored(cd, "lrem")
    imputed = out.loc[raw["C"] == 0, "C"]
    assert ((imputed > 0) & (imputed < dl)).all()
    assert imputed.nunique() > 1  # depends on each row's observed parts
    true_mean = np.log(df["C"] / df["A"]).mean()
    lrem_mean = np.log(out["C"] / out["A"]).mean()
    # The published M step adds the untruncated residual variance for censored
    # cells, which biases them low: about -0.02 in this setting (20 seeds:
    # -0.019 +- 0.006; with the truncated variance -0.002), see lrem_values.
    assert -0.04 < lrem_mean - true_mean < 0.0


@pytest.mark.filterwarnings("ignore:Parts .* are censored")
def test_lrem_accessor_imputes_censored_and_missing():
    df = _alr_sample(30, seed=4).rename(columns={"A": "SiO2", "B": "Al2O3", "C": "MgO"})
    raw = df.astype(object)
    raw.loc[3, "MgO"] = "<0.5"
    raw.loc[7, "MgO"] = "n.a."
    raw.loc[11, "Al2O3"] = np.nan
    with pytest.raises(ValueError, match="missing='impute'"):
        raw.bulk.replace_zeros("lrem")
    with pytest.raises(ValueError, match="needs method='lrem'"):
        raw.bulk.replace_zeros(missing="impute")
    out, status = raw.bulk.replace_zeros("lrem", missing="impute", return_status=True)
    assert status.loc[3, "MgO"] == "bdl" and status.loc[7, "MgO"] == "mar"
    assert 0 < out.loc[3, "MgO"] < 0.5
    assert out.loc[7, "MgO"] > 0 and out.loc[11, "Al2O3"] > 0
    assert np.isfinite(out.bulk.clr().to_numpy()).all()


@pytest.mark.filterwarnings("ignore:Parts .* are censored")
def test_lrem_rejects_bad_input():
    df = _alr_sample(5)
    raw = df.copy()
    raw.loc[[0, 1], "C"] = 0.0
    with pytest.raises(ValueError, match="more rows than parts"):
        cz.replace_censored(cz.classify(raw.iloc[:3], dl=0.01), "lrem")
    # 2 complete rows for 2 alr coordinates: singular start
    with pytest.raises(ValueError, match="init='mult'"):
        cz.replace_censored(cz.classify(raw.iloc[:4], dl=0.01), "lrem")
    with pytest.raises(ValueError, match="apply to method='lrem'"):
        cz.replace_censored(cz.classify(raw, dl=0.01), "mult", tol=1e-3)


def test_lrem_warns_when_not_converged():
    df = _alr_sample(50, seed=5)
    raw = df.copy()
    raw.loc[raw["C"] < raw["C"].quantile(0.2), "C"] = 0.0
    cd = cz.classify(raw, dl={"C": float(df["C"].quantile(0.2))})
    with pytest.warns(UserWarning, match="did not converge"):
        cz.replace_censored(cd, "lrem", max_iter=1)


def test_lrem_truncated_variance_removes_bias():
    biases = {"residual": [], "truncated": []}
    for seed in range(6):
        df = _alr_sample(600, seed=seed)
        dl = float(df["C"].quantile(0.25))
        raw = df.copy()
        raw.loc[raw["C"] < dl, "C"] = 0.0
        cd = cz.classify(raw, dl={"C": dl})
        true_mean = np.log(df["C"] / df["A"]).mean()
        for v, found in biases.items():
            out = cz.replace_censored(cd, "lrem", variance=v)
            found.append(np.log(out["C"] / out["A"]).mean() - true_mean)
    assert np.mean(biases["residual"]) < -0.01
    assert abs(np.mean(biases["truncated"])) < 0.006
    with pytest.raises(ValueError, match="variance must be"):
        cz.replace_censored(cd, "lrem", variance="exact")


def test_lrem_truncated_variance_leaves_missing_only_data_alone():
    df = _alr_sample(40)
    raw = df.astype(float)
    raw.loc[::5, "C"] = np.nan
    cd = cz.classify(raw)
    a = cz.replace_censored(cd, "lrem", impute_missing=True)
    b = cz.replace_censored(cd, "lrem", impute_missing=True, variance="truncated")
    pd.testing.assert_frame_equal(a, b)
