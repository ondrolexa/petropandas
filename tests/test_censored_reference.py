"""Zero replacement against closed forms, likelihood theory and stated properties.

Self-contained: the expected values are formulas from the method papers
(Martin-Fernandez et al. 2003; Palarea-Albaladejo & Martin-Fernandez 2015,
"P&M 2015") applied to petropandas' own Wepawaug data, not outputs of other
software. The comparison with the R packages zCompositions and compositions
is a development step, ``scripts/compare_with_r.py``.
"""

import math

import numpy as np
import pandas as pd
import pytest

from petropandas import _censored as cz
from petropandas.data import ague_vanharen1996

PARTS = ["SiO2", "TiO2", "Al2O3", "Fe2O3", "MgO", "MnO", "CaO", "Na2O", "K2O", "P2O5"]
DL = {"MnO": 0.2, "Na2O": 0.15, "K2O": 0.05}

pytestmark = pytest.mark.filterwarnings("ignore:Parts .* are censored")


@pytest.fixture()
def raw() -> pd.DataFrame:
    """Wepawaug majors, values below the detection limits DL set to 0."""
    df = ague_vanharen1996[PARTS].astype(float).reset_index(drop=True)
    for part, dl in DL.items():
        df.loc[df[part] < dl, part] = 0.0
    return df


@pytest.fixture()
def data(raw) -> cz.CensoredData:
    return cz.classify(raw, dl=DL)


def test_fixture_has_censored_cells(data):
    assert data.summary()["bdl"].to_dict() == {
        **dict.fromkeys(PARTS, 0),
        "MnO": 1,
        "Na2O": 2,
        "K2O": 2,
    }


# --- multiplicative and additive replacement ---------------------------------


def test_mult_is_eq5_with_eq3_rescaling(raw, data):
    """P&M 2015 eq. (5) with the non-closed re-scaling of eq. (3): observed
    values kept, censored r = 0.65 DL divided by 1 - sum(r)/c, c the observed
    row total (Martin-Fernandez et al. 2003, eq. 6, then rescaled)."""
    out = cz.replace_censored(data, "mult")
    cens = raw == 0
    r = pd.DataFrame(0.0, index=raw.index, columns=PARTS)
    for part, dl in DL.items():
        r.loc[cens[part], part] = 0.65 * dl
    c = raw.sum(axis=1)
    expected = raw.where(~cens, r.div(1 - r.sum(axis=1) / c, axis=0))
    np.testing.assert_allclose(out, expected, rtol=0, atol=1e-13)


def test_mult_eq6_in_closed_form(raw, data):
    """After closing both, eq. (6) of Martin-Fernandez et al. (2003): censored
    cells take delta, observed ones are scaled by 1 - sum(delta)/c."""
    closed = raw.div(raw.sum(axis=1), axis=0) * 100
    cens = raw == 0
    delta = pd.DataFrame(0.0, index=raw.index, columns=PARTS)
    for part, dl in DL.items():
        delta.loc[cens[part], part] = 0.65 * dl * 100 / raw.sum(axis=1)[cens[part]]
    expected = closed.mul(1 - delta.sum(axis=1) / 100, axis=0).where(~cens, delta)
    out = cz.replace_censored(data, "mult")
    out = out.div(out.sum(axis=1), axis=0) * 100
    np.testing.assert_allclose(out, expected, rtol=0, atol=1e-12)


def test_additive_is_two_thirds_dl(raw, data):
    out = cz.replace_censored(data, "additive")
    for part, dl in DL.items():
        cens = raw[part] == 0
        np.testing.assert_allclose(out.loc[cens, part], 2 / 3 * dl)
    pd.testing.assert_frame_equal(out.where(raw > 0), raw.where(raw > 0))


# --- lognormal -----------------------------------------------------------------


def _censored_loglik(mu: float, sigma: float, y: np.ndarray, c: np.ndarray) -> float:
    """Left-censored normal log-likelihood, written out independently."""
    ll = sum(-0.5 * ((v - mu) / sigma) ** 2 - math.log(sigma) for v in y)
    ll += sum(math.log(0.5 * math.erfc(-(b - mu) / sigma / math.sqrt(2))) for b in c)
    return ll


@pytest.mark.parametrize("part", sorted(DL))
def test_censored_fit_is_the_maximum_likelihood(raw, part):
    y = np.log(raw[part][raw[part] > 0].to_numpy())
    c = np.log(np.full((raw[part] == 0).sum(), DL[part]))
    mu, sigma = cz.censored_normal_fit(y, c, tol=1e-12)
    best = _censored_loglik(mu, sigma, y, c)
    h = 1e-5
    # score equations vanish ...
    d_mu = (
        _censored_loglik(mu + h, sigma, y, c) - _censored_loglik(mu - h, sigma, y, c)
    ) / (2 * h)
    d_sg = (
        _censored_loglik(mu, sigma + h, y, c) - _censored_loglik(mu, sigma - h, y, c)
    ) / (2 * h)
    assert abs(d_mu) < 1e-5 and abs(d_sg) < 1e-5
    # ... at a maximum
    for dm, ds in [(0.01, 0), (-0.01, 0), (0, 0.01), (0, -0.01), (0.01, 0.01)]:
        assert _censored_loglik(mu + dm, sigma + ds, y, c) < best
    # and the censored values pull the mean below the observed-only one
    assert mu < y.mean()


def test_lognormal_is_eq7_with_mult_adjustment(raw, data):
    """P&M 2015 eq. (7): exp(mu - sigma * phi(z)/Phi(z)), z = (ln DL - mu)/sigma,
    then the multiplicative adjustment of the mult method."""
    out = cz.replace_censored(data, "lognormal")
    cens = raw == 0
    r = pd.DataFrame(0.0, index=raw.index, columns=PARTS)
    for part, dl in DL.items():
        y = np.log(raw[part][raw[part] > 0].to_numpy())
        c = np.log(np.full(cens[part].sum(), dl))
        mu, sigma = cz.censored_normal_fit(y, c)
        z = (math.log(dl) - mu) / sigma
        phi = math.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)
        Phi = 0.5 * math.erfc(-z / math.sqrt(2))
        r.loc[cens[part], part] = math.exp(mu - sigma * phi / Phi)
        assert math.exp(mu - sigma * phi / Phi) < dl
    expected = raw.where(~cens, r.div(1 - r.sum(axis=1) / raw.sum(axis=1), axis=0))
    np.testing.assert_allclose(out, expected, rtol=0, atol=1e-12)


# --- lrEM ------------------------------------------------------------------------


def test_regression_is_the_conditional_normal():
    """The E-step regression (P&M 2015, eq. 4: ML regression parameters and
    conditional variance) is that of the conditional normal distribution."""
    rng = np.random.default_rng(3)
    L = rng.normal(size=(5, 5))
    C, M = L @ L.T + np.eye(5), rng.normal(size=5)
    obs, mis = np.array([0, 2, 3]), np.array([1, 4])
    b0, beta, resid = cz._regression(M, C, obs, mis)
    Coo, Com = C[np.ix_(obs, obs)], C[np.ix_(obs, mis)]
    np.testing.assert_allclose(beta, np.linalg.solve(Coo, Com))
    np.testing.assert_allclose(b0, M[mis] - M[obs] @ beta)
    np.testing.assert_allclose(
        resid, C[np.ix_(mis, mis)] - Com.T @ np.linalg.solve(Coo, Com)
    )
    # conditional expectation via the joint precision matrix agrees
    P = np.linalg.inv(C)
    x_obs = rng.normal(size=3)
    cond_mean = M[mis] - np.linalg.solve(
        P[np.ix_(mis, mis)], P[np.ix_(mis, obs)] @ (x_obs - M[obs])
    )
    np.testing.assert_allclose(b0 + x_obs @ beta, cond_mean)


def _lrem(data, **kw):
    return cz.replace_censored(
        data, "lrem", init="mult", tol=1e-12, max_iter=20000, **kw
    )


@pytest.mark.parametrize("variance", ["residual", "truncated"])
def test_lrem_does_not_depend_on_the_alr_divisor(raw, variance):
    """P&M 2015, p. 88: results do not depend on the component used as
    alr divisor (petropandas takes the first part observed in every row)."""
    a = _lrem(cz.classify(raw, dl=DL), variance=variance)
    order = ["CaO", *[p for p in PARTS if p != "CaO"]]
    b = _lrem(cz.classify(raw[order], dl=DL), variance=variance)[PARTS]
    np.testing.assert_allclose(a, b, rtol=1e-7)


def test_lrem_is_equivariant_under_a_change_of_units(raw):
    """A change of units of one part is a perturbation: the imputed values of
    the other parts do not change, those of a rescaled censored part scale."""
    a = _lrem(cz.classify(raw, dl=DL))
    scaled = raw.assign(SiO2=raw["SiO2"] * 1e4, K2O=raw["K2O"] * 1e4)
    b = _lrem(cz.classify(scaled, dl={**DL, "K2O": DL["K2O"] * 1e4}))
    b = b.assign(SiO2=b["SiO2"] / 1e4, K2O=b["K2O"] / 1e4)
    # the adjustment for closed data does not apply (rows sums differ)
    np.testing.assert_allclose(a, b, rtol=1e-7)


def test_lrem_censored_values_stay_below_their_limits_in_alr(raw, data):
    """Eq. (4) produces values below the mapped threshold psi = ln(DL/x_pos)."""
    out = _lrem(data)
    pos = out["SiO2"]  # first part observed in every row: the alr divisor
    for part, dl in DL.items():
        cens = raw[part] == 0
        ratio = out.loc[cens, part] / pos[cens]
        assert (ratio < dl / raw.loc[cens, "SiO2"]).all()
    pd.testing.assert_frame_equal(out.where(raw > 0), raw.where(raw > 0))
