"""hpxeos chlorites (TC_chl) share the 28-charge normaliser of the built-in Chl."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from petropandas import Chl, data
from petropandas.hpxeos import metabasite as mb
from petropandas.hpxeos import metapelite as mp

PHASES = [
    pytest.param(mp.TC_chl, 8, id="metapelite"),
    pytest.param(mb.TC_chl, 7, id="metabasite"),
]


@pytest.fixture
def bundled() -> pd.DataFrame:
    d = data.minerals
    return d[d.Mineral == "Chlorite"]


@pytest.mark.parametrize(("phase", "n_em"), PHASES)
class TestTcChl:
    def test_bundled_data_with_feo_and_fe2o3(self, bundled, phase, n_em) -> None:
        # regression: FeO and Fe2O3 both used to be renamed Fe{2+} (duplicate labels)
        assert {"FeO", "Fe2O3"} <= set(bundled.columns)
        with pytest.warns(UserWarning, match="order parameters"):
            em = bundled.mineral.end_members(phase)
        assert em.shape == (len(bundled), n_em)
        assert np.allclose(em.sum(axis=1), 100.0)

    def test_ions_equal_chl_and_carry_fe3(self, bundled, phase, n_em) -> None:
        ions = phase.formula(bundled).ions
        assert ions.columns.is_unique
        assert "Fe{3+}" in ions.columns
        ref = Chl.formula(bundled).ions
        shared = ions.columns.intersection(ref.columns)
        assert np.allclose(ions[shared], ref[shared])

    def test_warns_only_at_default_order_parameters(self, bundled, phase, n_em) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            bundled.mineral.end_members(
                phase, order_parameters={"QAl": 0.3, "Q1": 0.2, "Q4": 0.2}
            )
        with pytest.warns(UserWarning, match="clin"):
            bundled.mineral.end_members(phase)

    def test_no_fe2o3_still_works(self, phase, n_em) -> None:
        df = pd.DataFrame(
            {
                "SiO2": [26.0],
                "Al2O3": [21.0],
                "FeO": [20.0],
                "MgO": [18.0],
                "MnO": [0.2],
            }
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            assert df.mineral.end_members(phase).shape == (1, n_em)


def test_charge_normalisation_is_a_mineral_field() -> None:
    assert Chl.charge_normalisation == 28
    assert Chl.variant(fe3="none") == Chl.variant(fe3="none")
