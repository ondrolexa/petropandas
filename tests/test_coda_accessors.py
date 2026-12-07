"""CoDa on every composition accessor, units, and the conventions of R compositions.

The expected values are the textbook definitions behind the conventions of the
R package ``compositions`` (normalised Helmert contrasts as ilr basis, closed
geometric mean, variation matrix, trace of the clr covariance, last part as
alr divisor), written out here; no R output is used (the live comparison is
``scripts/compare_with_r.py``).
"""

import numpy as np
import pandas as pd
import pytest

from petropandas import _masstransfer as mt
from petropandas import clr_inv, helmert_sbp, ilr_inv, pivot_sbp, sbp_contrast


def _r_ilr_base(D: int) -> np.ndarray:
    """compositions::ilrBase(D=D): t(normalize(t(contr.helmert(D))))."""
    H = np.zeros((D, D - 1))
    for j in range(1, D):
        H[:j, j - 1] = -1.0
        H[j, j - 1] = float(j)
    return H / np.linalg.norm(H, axis=0)


@pytest.fixture()
def majors(grant1986):
    return grant1986[["SiO2", "TiO2", "Al2O3", "Fe2O3t", "MgO", "CaO", "Na2O", "K2O"]]


# --- agreement with R compositions ------------------------------------------


def test_helmert_basis_equals_r_ilrbase():
    for D in (2, 3, 5, 19):
        np.testing.assert_allclose(
            sbp_contrast(helmert_sbp(D)), _r_ilr_base(D), atol=1e-14
        )


def test_helmert_is_reversed_pivot(mhgi):
    X = mhgi.to_numpy(dtype=float)
    z_r = mt.ilr(X, basis="helmert")
    z_rev = mt.ilr(X[:, ::-1])[:, ::-1]
    np.testing.assert_allclose(z_r, z_rev, atol=1e-12)


def test_bases_agree_on_distances(mhgi):
    zp = mt.ilr(mhgi).to_numpy()
    zh = mt.ilr(mhgi, basis="helmert").to_numpy()
    np.testing.assert_allclose(
        np.linalg.norm(zp[0] - zp[1:], axis=1), np.linalg.norm(zh[0] - zh[1:], axis=1)
    )
    np.testing.assert_allclose(
        np.linalg.norm(zp[0] - zp[1:], axis=1),
        mt.aitchison_distance(
            mhgi.iloc[1:], np.broadcast_to(mhgi.iloc[0], (len(mhgi) - 1, 19))
        ),
    )


def test_r_summary_statistics(mhgi):
    X = mhgi.to_numpy(dtype=float)
    clr = np.log(X) - np.log(X).mean(axis=1, keepdims=True)
    # mean.acomp: clrInv(colMeans(clr))
    r_mean = np.exp(clr.mean(axis=0))
    np.testing.assert_allclose(mt.centre(X, kappa=1.0), r_mean / r_mean.sum())
    # variation.acomp: var(clr_i) + var(clr_j) - 2 cov(clr_i, clr_j), n-1
    C = np.cov(clr.T)
    T = np.diag(C)[:, None] + np.diag(C)[None, :] - 2 * C
    np.testing.assert_allclose(mt.variation_matrix(X), T, atol=1e-14)
    # mvar(acomp) = trace of the clr covariance
    assert mt.total_variance(X, convention="sum") == pytest.approx(np.trace(C))


def test_r_alr_default_is_last_part(majors):
    alr = majors.bulk.alr()
    assert "K2O" not in alr.columns
    np.testing.assert_allclose(
        alr["SiO2"], np.log(majors["SiO2"] / majors["K2O"]), rtol=1e-12
    )


# --- one implementation, every accessor --------------------------------------


def test_oxides_and_bulk_agree_on_oxide_data(majors):
    pd.testing.assert_frame_equal(
        majors.oxides.clr(), majors.bulk.clr(), check_exact=False, atol=1e-12
    )


def test_unit_free_statistics_agree_across_accessors(majors):
    v_wt = majors.oxides.variation_matrix()
    v_mol = majors.moles.variation_matrix()
    np.testing.assert_allclose(v_wt, v_mol, atol=1e-12)
    t_wt = majors.oxides.total_variance(convention="sum")
    assert majors.moles.total_variance(convention="sum") == pytest.approx(t_wt)
    ref = majors.iloc[0]
    d_wt = majors.oxides.aitchison_distance(ref)
    d_mol = majors.moles.aitchison_distance(majors.moles().iloc[0])
    np.testing.assert_allclose(d_wt, d_mol, atol=1e-12)


def test_molar_clr_is_a_perturbation_of_wt_clr(majors):
    wt, mol = majors.oxides.clr(), majors.moles.clr()
    assert mol.attrs["petro_units"] == "clr"
    diff = (wt - mol).to_numpy()
    # clr(x) - clr(x / MW) is the same vector (clr of MW) in every row
    np.testing.assert_allclose(diff, np.broadcast_to(diff[0], diff.shape), atol=1e-12)
    assert np.abs(diff[0]).max() > 0.1


def test_moles_closure_and_centre_tagged(majors):
    closed = majors.moles.closure()
    assert closed.attrs["petro_units"] == "moles"
    np.testing.assert_allclose(closed.sum(axis=1), 100.0)
    c = majors.moles.centre()
    assert c.attrs["petro_units"] == "moles"
    assert c.shape == (1, 8)


def test_cations_need_apfu(majors):
    with pytest.raises(ValueError, match="need APFU"):
        majors.cations.clr()
    apfu = majors.cations(n_oxygens=8)
    clr = apfu.cations.clr()
    assert clr.attrs["petro_units"] == "clr"
    np.testing.assert_allclose(clr.sum(axis=1), 0.0, atol=1e-12)


def test_bulk_only_arguments_rejected_elsewhere(majors):
    with pytest.raises(ValueError, match="df.bulk only"):
        majors.oxides.clr(units="ppm")


def test_ilr_attrs_allow_inversion(majors):
    z = majors.oxides.ilr(basis="helmert")
    assert z.attrs["petro_parts"] == list(majors.columns.str.replace("t", ""))
    back = ilr_inv(z)
    assert list(back.columns) == z.attrs["petro_parts"]
    np.testing.assert_allclose(back, majors.oxides.closure(), atol=1e-10)
    np.testing.assert_allclose(clr_inv(majors.oxides.clr()), majors.oxides.closure())


def test_balance_and_power(majors):
    b = majors.oxides.balance(["Na2O", "K2O"], ["CaO"])
    expected = np.sqrt(2 / 3) * (
        0.5 * np.log(majors["Na2O"] * majors["K2O"]) - np.log(majors["CaO"])
    )
    np.testing.assert_allclose(b, expected)
    pd.testing.assert_frame_equal(
        majors.oxides.power(1.0), majors.oxides.closure(), check_exact=False
    )


def test_perturb_inverts_perturb_diff(grant1986):
    df = grant1986.assign(Zr=[150.0, 300.0, 40.0])
    ref = df.loc[["paleosome"]]
    diff = df.bulk.perturb_diff(ref)
    assert diff.attrs["petro_units"] == "closed"
    back = ref.bulk.perturb(diff.loc["melanosome"])
    np.testing.assert_allclose(
        back.iloc[0], df.bulk.closure().loc["melanosome"], rtol=1e-10
    )


def test_amalgamate_and_subcomposition(grant1986):
    df = grant1986.assign(Zr=[150.0, 300.0, 40.0], group=["a", "b", "b"])
    am = df.bulk.amalgamate({"FM": ["Fe2O3", "MgO", "MnO"]})
    assert "FM" in am.columns and "MgO" not in am.columns
    assert "group" in am.columns
    np.testing.assert_allclose(
        am["FM"], df[["Fe2O3t", "MgO", "MnO"]].sum(axis=1), rtol=1e-12
    )
    # the amalgamated part is remembered for later bulk calls
    assert "FM" in am.bulk.clr().columns
    sub = df.bulk.subcomposition(["SiO2", "Al2O3", "Zr"], kappa=100)
    assert {"SiO2", "Al2O3", "Zr", "group"} <= set(sub.columns)
    assert "MgO" not in sub.columns
    np.testing.assert_allclose(sub["SiO2"] + sub["Al2O3"] + sub["Zr"] * 1e-4, 100.0)


# --- units -------------------------------------------------------------------


def test_unit_headers_parsed_and_scaled():
    df = pd.DataFrame(
        {
            "SiO2 (wt%)": [60.0, 50.0],
            "Al2O3": [15.0, 20.0],
            "Rb_ppm": [100.0, 50.0],
            "Au [ppb]": [5.0, 20.0],
        }
    )
    units = df.bulk.part_units()
    assert units.to_dict() == {"SiO2": "wt%", "Al2O3": "wt%", "Rb": "ppm", "Au": "ppb"}
    closed = df.bulk.closure()
    total = closed["SiO2"] + closed["Al2O3"] + closed["Rb"] * 1e-4 + closed["Au"] * 1e-7
    np.testing.assert_allclose(total, 100.0)


def test_ions_are_not_ppm():
    df = pd.DataFrame({"Fe{2+}": [1.0], "Zr": [100.0], "LOI": [2.0]})
    units = df.bulk.part_units(columns=["LOI"])
    assert units["Fe{2+}"] == "wt%" and units["LOI"] == "wt%" and units["Zr"] == "ppm"


def test_ambiguous_elements_warn():
    df = pd.DataFrame({"SiO2": [60.0], "S": [0.5]})
    with pytest.warns(UserWarning, match="assumed to be in ppm"):
        df.bulk.part_units()
    stored = df.bulk.set_units({"S": "wt%"})
    assert stored.bulk.part_units()["S"] == "wt%"


def test_to_units_round_trip(wepawaug):
    ppm = wepawaug.bulk.to_units("ppm")
    assert ppm.loc["27", "SiO2"] == pytest.approx(wepawaug.loc["27", "SiO2"] * 1e4)
    assert ppm.loc["27", "Sr"] == pytest.approx(wepawaug.loc["27", "Sr"])
    back = ppm.bulk.to_units({"SiO2": "wt%"})
    assert back.loc["27", "SiO2"] == pytest.approx(wepawaug.loc["27", "SiO2"])
    # unit choice is a perturbation: distances do not change
    np.testing.assert_allclose(
        ppm.bulk.variation_matrix(), wepawaug.bulk.variation_matrix(), atol=1e-12
    )


def test_drop_rows_missing(grant1986):
    df = grant1986.copy()
    df.loc["leucosome", "MnO"] = 0.0
    with pytest.raises(ValueError, match=r"strictly positive.*MnO: 1 zero/BDL"):
        df.bulk.clr()
    clr = df.bulk.clr(missing="drop_rows")
    assert list(clr.index) == ["paleosome", "melanosome"]


def test_pivot_sbp_unchanged():
    np.testing.assert_array_equal(pivot_sbp(3), [[1, -1, -1], [0, 1, -1]])
