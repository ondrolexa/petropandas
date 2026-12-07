"""lrDA (log-ratio data augmentation), multiple imputation and Rubin's rules.

Self-contained: samplers are checked against their exact moments, the chain
against properties of the method (Palarea-Albaladejo & Martin-Fernandez
2015, section 3.2.2) and against simulated data with known parameters.
"""

import math

import numpy as np
import pandas as pd
import pytest

from petropandas import _censored as cz
from petropandas import rubin_pool
from petropandas.data import ague_vanharen1996

PARTS = ["SiO2", "TiO2", "Al2O3", "Fe2O3", "MgO", "MnO", "CaO", "Na2O", "K2O", "P2O5"]
DL = {"MnO": 0.2, "Na2O": 0.15, "K2O": 0.05}

pytestmark = pytest.mark.filterwarnings("ignore:Parts .* are censored")


@pytest.fixture()
def raw() -> pd.DataFrame:
    df = ague_vanharen1996[PARTS].astype(float).reset_index(drop=True)
    for part, dl in DL.items():
        df.loc[df[part] < dl, part] = 0.0
    return df


@pytest.fixture()
def data(raw) -> cz.CensoredData:
    return cz.classify(raw, dl=DL)


# --- samplers ------------------------------------------------------------------


def test_ndtri_inverts_the_normal_cdf():
    x = np.linspace(-37, 4, 400)
    np.testing.assert_allclose(cz._ndtri(cz._norm_cdf(x)), x, rtol=1e-12, atol=1e-11)


@pytest.mark.parametrize("a", [2.0, 0.0, -1.5, -4.0, -6.0, -30.0])
def test_truncated_normal_moments(a):
    """Below a: mean -phi(a)/Phi(a), variance 1 - a*lam - lam**2 (the moments
    lrEM uses, P&M 2015 eq. 4)."""
    rng = np.random.default_rng(0)
    n = 200_000
    z = cz._truncnorm_below(np.full(n, a), rng)
    assert (z < a).all()
    lam = float(cz._mills(np.array([a]))[0])
    var = 1 - a * lam - lam**2
    assert z.mean() == pytest.approx(-lam, abs=5 * math.sqrt(var / n))
    assert z.var() == pytest.approx(var, rel=0.02)


def test_inverse_wishart_mean():
    rng = np.random.default_rng(1)
    S = np.array([[2.0, 0.5, 0.1], [0.5, 1.0, -0.2], [0.1, -0.2, 0.5]])
    nu, d = 12, 3
    mean = sum(cz._inv_wishart(nu, S, rng) for _ in range(20_000)) / 20_000
    np.testing.assert_allclose(mean, S / (nu - d - 1), rtol=0.03, atol=0.003)


# --- the chain -------------------------------------------------------------------


def test_lrda_reproducible_and_random(data):
    a = cz.replace_censored(data, "lrda", m=3, rng=7)
    b = cz.replace_censored(data, "lrda", m=3, rng=7)
    c = cz.replace_censored(data, "lrda", m=3, rng=8)
    pd.testing.assert_frame_equal(a, b)
    assert not np.allclose(a, c)


def test_lrda_draws_stay_below_detection_limits(raw, data):
    """Each draw comes from the conditional normal truncated at psi; with the
    divisor observed and the data not closed, every imputed value stays
    below its detection limit (and the average below too)."""
    draws = cz.multiple_imputation(data, 6, rng=3, burn_in=50, thin=20)
    assert len(draws) == 6
    for out in [*draws, cz.replace_censored(data, "lrda", m=6, rng=3)]:
        for part, dl in DL.items():
            cens = raw[part] == 0
            assert (out.loc[cens, part] < dl).all()
            assert (out.loc[cens, part] > 0).all()
        pd.testing.assert_frame_equal(out.where(raw > 0), raw.where(raw > 0))
    # the m data sets differ in the censored cells only
    assert not np.allclose(draws[0], draws[1])


def test_lrda_average_is_geometric_mean_of_imputations(data):
    kw = {"rng": 11, "burn_in": 30, "thin": 10}
    sets = cz.multiple_imputation(data, 4, **kw)
    mean = cz.replace_censored(data, "lrda", m=4, **kw)
    geo = np.exp(sum(np.log(s) for s in sets) / 4)
    np.testing.assert_allclose(mean, geo, rtol=1e-12)


def test_lrda_imputes_missing_values(raw):
    df = raw.copy()
    df.loc[[2, 9], "MgO"] = np.nan
    cd = cz.classify(df, dl=DL)
    with pytest.raises(ValueError, match="missing values"):
        cz.replace_censored(cd, "lrda", rng=0)
    out = cz.replace_censored(cd, "lrda", impute_missing=True, m=3, rng=0)
    assert out.notna().all().all() and (out > 0).all().all()


def test_lrda_closed_data_stay_closed(raw):
    closed = raw.div(raw.sum(axis=1), axis=0) * 100
    dl = {k: pd.Series(v * 100 / raw.sum(axis=1)) for k, v in DL.items()}
    cd = cz.classify(closed, dl=pd.DataFrame(dl).reindex(columns=PARTS))
    out = cz.replace_censored(cd, "lrda", m=2, rng=0)
    np.testing.assert_allclose(out.sum(axis=1), 100.0)


@pytest.mark.parametrize(
    ("kw", "match"),
    [
        ({"m": 0}, "m must be"),
        ({"thin": 0}, "thin must be"),
        ({"burn_in": -1}, "burn_in must be"),
        ({"init": "nope"}, "init must be"),
    ],
)
def test_lrda_argument_checks(data, kw, match):
    with pytest.raises(ValueError, match=match):
        cz.replace_censored(data, "lrda", **kw)


def test_lrda_recovers_the_censored_mean():
    """Simulated alr ~ N(mu, Sigma), 30 % of one part below its limit: the
    pooled mean log-ratio of the imputed data is close to the true one, much
    closer than substituting the limit itself."""
    rng = np.random.default_rng(42)
    n = 400
    mu = np.array([0.0, -1.0])
    cov = np.array([[0.3, 0.2], [0.2, 0.5]])
    y = rng.multivariate_normal(mu, cov, size=n)
    x = np.exp(np.column_stack([np.zeros(n), y]))  # divisor first
    df = pd.DataFrame(x, columns=["a", "b", "c"])
    dl = float(np.quantile(df["c"], 0.3))
    df.loc[df["c"] < dl, "c"] = 0.0
    cd = cz.classify(df, dl={"c": dl})
    sets = cz.multiple_imputation(cd, 5, rng=5, burn_in=100, thin=20)
    pooled = rubin_pool([np.log(s["c"] / s["a"]).mean() for s in sets])
    true_mean = np.log(x[:, 2] / x[:, 0]).mean()
    assert pooled.estimate == pytest.approx(true_mean, abs=0.04)
    sub = np.log(df["c"].where(df["c"] > 0, dl) / df["a"]).mean()
    assert abs(sub - true_mean) > 3 * abs(pooled.estimate - true_mean)
    assert pooled.between > 0


# --- Rubin's rules ---------------------------------------------------------------


def test_rubin_pool_formulas():
    q = [1.0, 2.0, 4.0]
    u = [0.5, 0.25, 0.75]
    r = rubin_pool(q, u)
    assert r.estimate == pytest.approx(7 / 3)
    assert r.within == pytest.approx(0.5)
    assert r.between == pytest.approx(np.var(q, ddof=1))
    assert r.total == pytest.approx(0.5 + (1 + 1 / 3) * np.var(q, ddof=1))
    # Schafer 1997 eqs. 4.29 and 4.26
    b = np.var(q, ddof=1)
    assert r.r == pytest.approx((4 / 3) * b / 0.5)
    assert r.df == pytest.approx(2 * (1 + 0.5 / ((4 / 3) * b)) ** 2)
    s = rubin_pool([pd.Series({"x": 1.0, "y": 0.0}), pd.Series({"x": 3.0, "y": 0.0})])
    assert s.estimate["x"] == 2.0 and s.between["y"] == 0.0
    assert np.isnan(s.within) and np.isnan(s.df)
    with pytest.raises(ValueError, match="at least 2"):
        rubin_pool([1.0])


# --- accessors -------------------------------------------------------------------


def test_accessor_lrda_and_multiple_imputation(raw):
    df = raw.assign(Zr=150.0, sample=[f"s{i}" for i in range(len(raw))])
    df["Zr"] = df["Zr"] + np.arange(len(df))
    out = df.bulk.replace_zeros("lrda", dl=DL, m=3, rng=1, burn_in=30, thin=10)
    assert (out[list(DL)] > 0).all().all()
    assert list(out["sample"]) == list(df["sample"])
    sets = df.bulk.multiple_imputation(3, dl=DL, rng=1, burn_in=30, thin=10)
    assert len(sets) == 3
    geo = np.exp(sum(np.log(s[PARTS + ["Zr"]]) for s in sets) / 3)
    np.testing.assert_allclose(out[PARTS + ["Zr"]], geo, rtol=1e-10)
    pooled = rubin_pool([s.bulk.centre() for s in sets])
    assert pooled.estimate.shape == (1, len(PARTS) + 1)
    with pytest.raises(ValueError, match="needs method='lrem' or 'lrda'"):
        df.bulk.replace_zeros("mult", dl=DL, missing="impute")
