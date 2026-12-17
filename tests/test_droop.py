"""Droop (1987) and Schumacher (1991) Fe3+ estimates, checked against ideal end-member compositions.

An end-member entered with all iron as FeO must recalculate to its ideal formula.
"""

import pandas as pd
import pytest

from petropandas import MW, Grt, Mag
from petropandas._calc import split_valence, to_apfu


def _oxides(**moles: float) -> pd.DataFrame:
    """Oxide wt% from moles per formula unit."""
    return pd.DataFrame({ox: [n * MW(ox)] for ox, n in moles.items()})


@pytest.mark.parametrize(
    ("mineral", "oxides", "ideal"),
    [
        (  # andradite Ca3Fe2Si3O12
            Grt,
            {"SiO2": 3, "CaO": 3, "FeO": 2},
            {"Si{4+}": 3, "Ca{2+}": 3, "Fe{3+}": 2, "Fe{2+}": 0},
        ),
        (  # magnetite Fe3O4
            Mag,
            {"FeO": 3},
            {"Fe{3+}": 2, "Fe{2+}": 1},
        ),
    ],
    ids=["andradite", "magnetite"],
)
def test_end_member_from_total_iron(mineral, oxides, ideal):
    ions = mineral.formula(_oxides(**oxides)).ions
    for ion, value in ideal.items():
        assert ions[ion].iloc[0] == pytest.approx(value, abs=1e-6), ion


def test_all_iron_ferric_keeps_the_oxygen_basis():
    """More Fe3+ is required than there is iron: all ferric, charges still 2 O."""
    apfu = to_apfu(_oxides(SiO2=3.2, CaO=3, FeO=0.5), n_oxygens=12)
    result = split_valence(apfu, "Fe", "droop", n_oxygens=12, ideal_cations=6)
    assert result["Fe{2+}"].iloc[0] == 0.0
    charge = 4 * result["Si{4+}"] + 2 * result["Ca{2+}"] + 3 * result["Fe{3+}"]
    assert charge.iloc[0] == pytest.approx(24.0)


def test_no_ferric_iron_leaves_the_formula_unchanged():
    apfu = to_apfu(_oxides(SiO2=3.1, FeO=3, Al2O3=1), n_oxygens=12)
    result = split_valence(apfu, "Fe", "droop", n_oxygens=12, ideal_cations=8)
    assert result["Fe{3+}"].iloc[0] == 0.0
    assert result["Si{4+}"].iloc[0] == apfu["Si{4+}"].iloc[0]


def test_halogens_are_not_counted_as_cations():
    oxides = _oxides(SiO2=3, CaO=3, FeO=2)
    apfu = to_apfu(oxides.assign(F=1.0), n_oxygens=12)
    result = split_valence(apfu, "Fe", "droop", n_oxygens=12, ideal_cations=8)
    assert result["Si{4+}"].iloc[0] == pytest.approx(3.0)
    assert result["F"].iloc[0] == apfu["F"].iloc[0]


@pytest.mark.parametrize("element", ["Fe", "Mn"])
def test_schumacher_is_droop_with_all_cations(element):
    apfu = to_apfu(_oxides(SiO2=3, CaO=3, **{f"{element}O": 2}), n_oxygens=12)
    droop, schumacher = (
        split_valence(apfu, element, method, n_oxygens=12, ideal_cations=8)
        for method in ("droop", "schumacher")
    )
    pd.testing.assert_frame_equal(droop, schumacher)
    assert droop["Si{4+}"].iloc[0] == pytest.approx(3.0)
