"""PTPlot and CalibrationComparePlot."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from petropandas import CalibrationComparePlot, PTPlot, data
from petropandas import thermobaro as tb
from petropandas.thermobaro import solution_models as sm


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


@pytest.fixture
def pairs() -> dict[str, pd.DataFrame]:
    m = data.minerals
    return {
        "grt": m[m.Mineral == "Garnet"].head(3).reset_index(drop=True),
        "bt": m[m.Mineral == "Biotite"].head(3).reset_index(drop=True),
    }


class TestPTPlot:
    def test_points_open_where_flagged(self) -> None:
        res = pd.DataFrame(
            {"T_C": [600.0, 700.0, 800.0], "P_kbar": [5.0, 8.0, 10.0],
             "converged": [True, False, True], "in_range": [True, True, False]}
        )  # fmt: skip
        p = PTPlot()
        p.add(res, label="run")
        _, ax = p.render()
        filled, opened = ax.collections
        assert len(filled.get_offsets()) == 1 and len(opened.get_offsets()) == 2
        assert ax.get_xlabel() == "T (°C)"

    def test_missing_columns(self) -> None:
        with pytest.raises(ValueError, match="T_C"):
            PTPlot().add(pd.DataFrame({"P_kbar": [1.0]}))

    def test_curves_cross_at_the_solution(self) -> None:
        d = pd.DataFrame({"cc_Mg": [0.05], "cc_Fe": [0.0]})
        p = PTPlot()
        p.add_curve(sm.BicklePowell1977, data=d)  # T falls with P
        p.add_curve(sm.AnovitzEssene1987, data=d)  # no pressure term: vertical line
        _, ax = p.render()
        bp, ae = ax.lines
        assert bp.get_xdata()[0] > bp.get_xdata()[-1]
        assert np.ptp(ae.get_xdata()) == 0 and ae.get_ydata().tolist() == [0.0, 20.0]

    def test_barometer_and_phases(self, pairs: dict) -> None:
        pl = pd.DataFrame(
            [{"SiO2": 56.0, "Al2O3": 27.0, "CaO": 9.5, "Na2O": 6.0, "K2O": 0.2}]
        )
        p = PTPlot()
        p.add_curve(sm.HodgesSpear1982, phases={"grt": pairs["grt"], "pl": pl})
        _, ax = p.render()
        assert len(ax.lines[0].get_xdata()) == 100

    def test_needs_one_source(self) -> None:
        with pytest.raises(ValueError, match="exactly one"):
            PTPlot().add_curve(sm.Stormer1975)


class TestComparePlot:
    def test_strips_per_calibration(self, pairs: dict) -> None:
        c = tb.compare("Grt-Bt", pairs, pressure_kbar=5)
        p = CalibrationComparePlot()
        p.add(c)
        _, ax = p.render()
        labels = [t.get_text() for t in ax.get_legend().get_texts()]
        assert labels == [
            "FerrySpear1978",
            "HodgesSpear1982",
            "GangulySaxena1984",
            "Holdaway1997",
            "Holdaway2000",
            "KanekoMiyano2004A",
            "KanekoMiyano2004B",
        ]
        assert ax.get_xlabel() == "pair"

    def test_reference_draws_one_to_one(self, pairs: dict) -> None:
        c = tb.compare("Grt-Bt", pairs, pressure_kbar=5)
        p = CalibrationComparePlot()
        p.add(c, reference=[550.0, 540.0, 560.0])
        _, ax = p.render()
        assert ax.get_xlabel() == "reference T (°C)"
        assert ax.get_xlim() == ax.get_ylim() and len(ax.lines) == 1

    def test_unknown_quantity(self, pairs: dict) -> None:
        c = tb.compare("Grt-Bt", pairs, pressure_kbar=5)
        with pytest.raises(ValueError, match="P_kbar"):
            CalibrationComparePlot(quantity="P_kbar").add(c)
