"""Tests of the thermometer calibration objects against printed and recomputed values.

Sources of the expected values are named per test; recomputed values come from the
Thermobaro vault Calculation notes and are marked as such.
"""

import warnings
from typing import ClassVar

import numpy as np
import pandas as pd
import pytest

from petropandas import data
from petropandas import thermobaro as tb
from petropandas.thermobaro import amphibole_barometer as ab
from petropandas.thermobaro import (
    amphibole_liquid,
    beattie,
    biotite,
    feldspar_ternary,
    plagioclase_liquid,
    quartz,
    registry,
    rutile,
    saturation,
    solution_models,
    titanite,
    zircon,
)
from petropandas.thermobaro import amphibole_plagioclase as ap
from petropandas.thermobaro import chlorite as chm
from petropandas.thermobaro import fe_ti_oxides as fto
from petropandas.thermobaro import feldspar_liquid as fl
from petropandas.thermobaro import garnet_biotite as gb
from petropandas.thermobaro import garnet_biotite_barometers as gbb
from petropandas.thermobaro import garnet_clinopyroxene as gc
from petropandas.thermobaro import garnet_cordierite as gcrd
from petropandas.thermobaro import garnet_hornblende_barometers as gh_
from petropandas.thermobaro import garnet_muscovite as gms
from petropandas.thermobaro import garnet_orthopyroxene as go
from petropandas.thermobaro import olivine_liquid as ol
from petropandas.thermobaro import pyroxene as px
from petropandas.thermobaro import pyroxene_liquid as pl
from petropandas.thermobaro import pyroxene_sites as ps
from petropandas.thermobaro import two_pyroxene as tp
from petropandas.thermobaro import white_mica as wm

pytestmark = pytest.mark.filterwarnings(
    "ignore:.*compositions\\(\\) is deprecated:DeprecationWarning"
)


# ---------------------------------------------------------------------------
# Ti-in-zircon
# ---------------------------------------------------------------------------


class TestZircon:
    def test_watson_harrison_2005_printed_values(self) -> None:
        # Watson and Harrison 2005, Fig. 1 and note: about 570 C at 1 ppm and 740 C at 10 ppm
        with pytest.warns(UserWarning, match="outside"):
            t = zircon.WatsonHarrison2005.temperature(np.array([1.0, 10.0]))[
                "T_C"
            ].to_numpy()
        assert t[0] == pytest.approx(570.0, abs=3.0)
        assert t[1] == pytest.approx(740.0, abs=1.5)

    def test_watson_2006_equation_7_uses_273(self) -> None:
        t = zircon.WatsonEtAl2006.temperature(np.array([10.0, 100.0]))["T_C"].to_numpy()
        assert t[0] == pytest.approx(5080.0 / (6.01 - 1.0) - 273.0)
        assert t[1] == pytest.approx(5080.0 / (6.01 - 2.0) - 273.0)

    def test_anderson_2008_table_1(self) -> None:
        # Anderson et al. 2008, Table 1 (printed): Ti 4.1, 6.8, 5.4, 24.9 ppm
        df = pd.DataFrame({"Ti_ppm": [4.1, 6.8, 5.4, 24.9]})
        t_w = zircon.WatsonEtAl2006.temperature("Ti_ppm", data=df)["T_C"].to_numpy()
        assert t_w == pytest.approx([668, 708, 690, 828], abs=1.0)
        t_fw = zircon.FerryWatson2007.temperature("Ti_ppm", data=df, a_tio2=0.7)[
            "T_C"
        ].to_numpy()
        assert t_fw == pytest.approx([698, 743, 722, 881], abs=1.0)
        t_fw2 = zircon.FerryWatson2007.temperature(
            "Ti_ppm", data=df, a_sio2=0.55, a_tio2=0.7
        )["T_C"].to_numpy()
        assert t_fw2[1] == pytest.approx(690.0, abs=1.0)
        assert t_fw2[3] == pytest.approx(813.0, abs=1.0)

    def test_ferry_watson_2007_shifts(self) -> None:
        # Ferry and Watson 2007, pp. 434-435 (printed)
        ti_w = 10 ** (6.01 - 5080.0 / (np.array([1100.0, 750.0, 600.0]) + 273.0))
        t = zircon.FerryWatson2007.temperature(ti_w)["T_C"].to_numpy()
        assert t == pytest.approx([1138, 756, 597], abs=1.0)
        ti750 = float(zircon.FerryWatson2007.ti_at(750.0)[0])
        assert zircon.FerryWatson2007.temperature(ti750, a_tio2=0.5)["T_C"].iloc[
            0
        ] == pytest.approx(820.0, abs=1.0)
        assert zircon.FerryWatson2007.temperature(ti750, a_sio2=0.5)["T_C"].iloc[
            0
        ] == pytest.approx(688.0, abs=1.0)
        assert zircon.FerryWatson2007.temperature(ti750, a_sio2=0.5, a_tio2=0.5)[
            "T_C"
        ].iloc[0] == pytest.approx(750.0, abs=1.0)

    @pytest.mark.parametrize(("p_kbar", "printed"), [(20.0, 702.0), (0.001, 803.0)])
    def test_ferry_watson_2007_pressure(self, p_kbar: float, printed: float) -> None:
        # p. 436 (printed): crystal grown at 750 C and 2 GPa / 1 bar, read at the 1 GPa line
        ti = float(zircon.FerryWatson2007.ti_at(750.0, pressure_kbar=p_kbar)[0])
        assert zircon.FerryWatson2007.temperature(ti)["T_C"].iloc[0] == pytest.approx(
            printed, abs=1.0
        )
        assert zircon.FerryWatson2007.temperature(ti, pressure_kbar=p_kbar)["T_C"].iloc[
            0
        ] == pytest.approx(750.0, abs=0.5)

    def test_uncertainty_only_where_printed(self) -> None:
        assert "T_unc" in zircon.FerryWatson2007.temperature(10.0).columns
        assert "T_unc" not in zircon.WatsonEtAl2006.temperature(10.0).columns
        assert zircon.FerryWatson2007.temperature(10.0)["T_unc"].iloc[
            0
        ] == pytest.approx(11.0, abs=1.0)

    def test_range_flag_and_warning(self) -> None:
        with pytest.warns(UserWarning, match="outside"):
            r = zircon.FerryWatson2007.temperature(np.array([0.01, 10.0]))
        assert r["in_range"].tolist() == [False, True]
        assert np.isnan(r["T_unc"].iloc[0])

    def test_unused_arguments_raise(self) -> None:
        with pytest.raises(ValueError, match="a_sio2"):
            zircon.WatsonHarrison2005.temperature(10.0, a_sio2=0.5)
        with pytest.raises(ValueError, match="pressure"):
            zircon.WatsonEtAl2006.temperature(10.0, pressure_kbar=10.0)

    def test_series_keeps_index(self) -> None:
        s = pd.Series([5.0, 10.0], index=["a", "b"])
        assert list(zircon.FerryWatson2007.temperature(s).index) == ["a", "b"]

    def test_missing_column(self) -> None:
        with pytest.raises(KeyError):
            zircon.FerryWatson2007.temperature(
                "Ti_ppm", data=pd.DataFrame({"x": [1.0]})
            )


# ---------------------------------------------------------------------------
# Ti-in-quartz
# ---------------------------------------------------------------------------


class TestQuartz:
    def test_wark_watson_2006_printed(self) -> None:
        # Wark and Watson 2006, pp. 748, 751, 752 (printed)
        t = quartz.WarkWatson2006.temperature(np.array([3.8, 11.4, 516.0]))[
            "T_C"
        ].to_numpy()
        assert t == pytest.approx([464, 540, 992], abs=1.0)
        ta = quartz.WarkWatson2006.temperature(np.array([55.0, 95.0]), a_tio2=0.6)[
            "T_C"
        ].to_numpy()
        assert ta == pytest.approx([737, 806], abs=1.0)  # printed "about 740 and 810"

    def test_wark_watson_has_no_pressure(self) -> None:
        with pytest.raises(ValueError, match="pressure"):
            quartz.WarkWatson2006.temperature(100.0, pressure_kbar=10.0)
        with pytest.raises(ValueError, match="pressure"):
            quartz.WarkWatson2006.pressure(100.0, 700.0)

    def test_thomas_2010_printed(self) -> None:
        # Thomas et al. 2010, p. 753: 96 ppm at 750 C and 10 kbar; 491 ppm at 2 kbar (see the vault note)
        assert float(
            quartz.ThomasEtAl2010.ti_at(750.0, pressure_kbar=10.0)[0]
        ) == pytest.approx(96.0, abs=1.5)
        assert float(
            quartz.ThomasEtAl2010.ti_at(750.0, pressure_kbar=2.0)[0]
        ) == pytest.approx(491.0, abs=1.5)
        # p. 756: 100 ppm, a_TiO2 0.53, 3 kbar: about 660 C
        t = quartz.ThomasEtAl2010.temperature(100.0, pressure_kbar=3.0, a_tio2=0.53)[
            "T_C"
        ].iloc[0]
        assert t == pytest.approx(660.0, abs=2.0)

    @pytest.mark.parametrize(
        ("p", "expected"), [(5.0, 641.0), (10.0, 755.0), (20.0, 984.0)]
    )
    def test_thomas_2010_recomputed(self, p: float, expected: float) -> None:
        # recomputed in the vault note Calculation - Thomas 2010 Checks
        t = quartz.ThomasEtAl2010.temperature(100.0, pressure_kbar=p)["T_C"].iloc[0]
        assert t == pytest.approx(expected, abs=1.0)

    def test_thomas_pressure_round_trip(self) -> None:
        r = quartz.ThomasEtAl2010.pressure(100.0, 755.15)
        assert r["P_kbar"].iloc[0] == pytest.approx(10.0, abs=0.1)

    @pytest.mark.parametrize(
        ("p", "expected"), [(10.0, 46.0), (2.0, 181.0), (1.0, 267.0)]
    )
    def test_huang_audetat_800c(self, p: float, expected: float) -> None:
        # recomputed values for the printed "about 50, 190, 270 ppm" at 800 C
        assert float(
            quartz.HuangAudetat2012.ti_at(800.0, pressure_kbar=p)[0]
        ) == pytest.approx(expected, abs=1.0)

    @pytest.mark.filterwarnings("ignore:.*outside the calibrated range")
    def test_huang_audetat_second_hand_values(self) -> None:
        # Thomas et al. 2015 (secondary): 925 C and 10 kbar 120 ppm; 392 ppm 10 kbar 1127 C; 94 ppm 20 kbar 1001 C
        assert float(
            quartz.HuangAudetat2012.ti_at(925.0, pressure_kbar=10.0)[0]
        ) == pytest.approx(120.0, abs=1.0)
        t1 = quartz.HuangAudetat2012.temperature(392.0, pressure_kbar=10.0)
        t2 = quartz.HuangAudetat2012.temperature(94.0, pressure_kbar=20.0)
        assert t1["T_C"].iloc[0] == pytest.approx(1127.0, abs=1.0)
        assert t2["T_C"].iloc[0] == pytest.approx(1001.0, abs=1.0)
        assert not t1["in_range"].iloc[0]

    def test_huang_audetat_pressure_round_trip(self) -> None:
        assert quartz.HuangAudetat2012.pressure(267.03, 800.0)["P_kbar"].iloc[
            0
        ] == pytest.approx(1.0, abs=0.1)

    def test_appendix_conversion_round_trip(self) -> None:
        x = quartz.ti_ppm_to_mole_fraction(100.0)
        assert float(quartz.mole_fraction_to_ti_ppm(x)) == pytest.approx(100.0)

    def test_pressure_needed(self) -> None:
        with pytest.raises(ValueError, match="needs pressure_kbar"):
            quartz.ThomasEtAl2010.temperature(100.0)

    def test_range_flag(self) -> None:
        with pytest.warns(UserWarning, match="outside"):
            r = quartz.ThomasEtAl2010.temperature(
                np.array([100.0, 3000.0]), pressure_kbar=10.0
            )
        assert r["in_range"].tolist() == [True, False]


# ---------------------------------------------------------------------------
# Zr-in-rutile
# ---------------------------------------------------------------------------


class TestRutile:
    def test_zack_2004(self) -> None:
        # p. 479 (printed): doubling Zr adds 93 C (eq. 3) and 89 C (eq. 4)
        d3 = (
            rutile.ZackEtAl2004Mean.temperature(200.0)["T_C"].iloc[0]
            - rutile.ZackEtAl2004Mean.temperature(100.0)["T_C"].iloc[0]
        )
        d4 = (
            rutile.ZackEtAl2004.temperature(200.0)["T_C"].iloc[0]
            - rutile.ZackEtAl2004.temperature(100.0)["T_C"].iloc[0]
        )
        assert d3 == pytest.approx(93.0, abs=0.6)
        assert d4 == pytest.approx(89.0, abs=0.6)
        # quoted by Watson et al. 2006, p. 425 (secondary): about 720 and 373 C at 300 and 20 ppm
        with pytest.warns(UserWarning, match="outside"):
            t = rutile.ZackEtAl2004.temperature(np.array([300.0, 20.0]))[
                "T_C"
            ].to_numpy()
        assert t == pytest.approx([718.9, 372.9], abs=0.2)

    def test_watson_2006(self) -> None:
        # p. 425 (printed): about 640 C at 300 ppm and 464 C at 20 ppm
        t = rutile.WatsonEtAl2006.temperature(np.array([300.0, 20.0]))["T_C"].to_numpy()
        assert t == pytest.approx([642.4, 464.7], abs=1.0)

    def test_ferry_watson_2007(self) -> None:
        # pp. 434, 436 (printed)
        zr_w = 10 ** (7.36 - 4470.0 / (np.array([1100.0, 750.0, 500.0]) + 273.0))
        t = rutile.FerryWatson2007.temperature(zr_w)["T_C"].to_numpy()
        assert t == pytest.approx([1093, 750, 502], abs=1.0)
        zr750 = float(10 ** (7.420 - 4530.0 / (750.0 + 273.15)))
        assert rutile.FerryWatson2007.temperature(zr750, a_sio2=0.5)["T_C"].iloc[
            0
        ] == pytest.approx(685.0, abs=1.0)

    @pytest.mark.parametrize(("p_kbar", "printed"), [(20.0, 681.0), (0.001, 830.0)])
    def test_ferry_watson_2007_pressure(self, p_kbar: float, printed: float) -> None:
        # p. 436 (printed): rutile made at 750 C and 2 GPa / 1 bar, read at the 1 GPa line
        zr750 = float(10 ** (7.420 - 4530.0 / (750.0 + 273.15)))
        dlog = (
            -6.27 * 1000.0 * (p_kbar / 10.0 - 1.0) / (2.303 * 8.3145 * (750.0 + 273.15))
        )
        zr = zr750 * 10**dlog
        assert rutile.FerryWatson2007.temperature(zr)["T_C"].iloc[0] == pytest.approx(
            printed, abs=1.0
        )
        assert rutile.FerryWatson2007.temperature(zr, pressure_kbar=p_kbar)["T_C"].iloc[
            0
        ] == pytest.approx(750.0, abs=0.5)

    @pytest.mark.filterwarnings("ignore:.*outside the calibrated range")
    def test_tomkins_2007(self) -> None:
        # recomputed in the vault note Calculation - Tomkins 2007 Checks (the paper prints no (Zr, P) -> T value)
        a = rutile.TomkinsEtAl2007.temperature(300.0, pressure_kbar=10.0)
        c = rutile.TomkinsEtAl2007.temperature(
            300.0, pressure_kbar=30.0, polymorph="coesite"
        )
        assert a["T_C"].iloc[0] == pytest.approx(649.7, abs=0.2)
        assert c["T_C"].iloc[0] == pytest.approx(732.4, abs=0.2)
        assert not a["in_range"].iloc[0]

    @pytest.mark.filterwarnings("ignore:.*outside the calibrated range")
    def test_tomkins_auto_polymorph(self) -> None:
        hi = rutile.TomkinsEtAl2007.temperature(
            300.0, pressure_kbar=10.0, polymorph="auto"
        )
        lo = rutile.TomkinsEtAl2007.temperature(
            300.0, pressure_kbar=1.0, polymorph="auto"
        )
        beta = rutile.TomkinsEtAl2007.temperature(
            300.0, pressure_kbar=1.0, polymorph="beta"
        )
        assert hi["T_C"].iloc[0] == pytest.approx(649.7, abs=0.2)
        assert lo["T_C"].iloc[0] == pytest.approx(beta["T_C"].iloc[0])

    @pytest.mark.parametrize(
        ("cal", "printed"),
        [
            (rutile.KohnCombined2020, [418, 455, 497, 544, 597, 658, 727, 807]),
            (rutile.KohnExperimental2020, [408, 445, 487, 534, 587, 647, 717, 797]),
        ],
    )
    def test_kohn_2020_table_2(self, cal: rutile._Kohn, printed: list[int]) -> None:
        # Kohn 2020, Table 2 (printed), 15 kbar, alpha-quartz
        zr = np.array([10, 20, 40, 80, 160, 320, 640, 1280.0])
        tx = cal.temperature(zr, pressure_kbar=15.0, kohn_form="X")["T_C"].to_numpy()
        tp = cal.temperature(zr, pressure_kbar=15.0, kohn_form="ppm")["T_C"].to_numpy()
        assert tx == pytest.approx(printed, abs=1.0)
        assert tp == pytest.approx(
            printed, abs=4.0
        )  # the ppm form approximates the X form

    def test_kohn_polymorph_errors(self) -> None:
        with pytest.raises(ValueError, match="polymorph"):
            rutile.KohnCombined2020.temperature(
                100.0, pressure_kbar=10.0, polymorph="beta"
            )
        with pytest.raises(ValueError, match="kohn_form"):
            rutile.KohnCombined2020.temperature(
                100.0, pressure_kbar=10.0, kohn_form="log"
            )

    def test_argument_errors(self) -> None:
        with pytest.raises(ValueError, match="needs pressure_kbar"):
            rutile.TomkinsEtAl2007.temperature(300.0)
        with pytest.raises(ValueError, match="pressure"):
            rutile.WatsonEtAl2006.temperature(300.0, pressure_kbar=10.0)
        with pytest.raises(ValueError, match="a_sio2"):
            rutile.ZackEtAl2004.temperature(300.0, a_sio2=0.5)
        with pytest.raises(TypeError, match="no option"):
            rutile.WatsonEtAl2006.temperature(300.0, polymorph="alpha")


# ---------------------------------------------------------------------------
# Garnet-biotite
# ---------------------------------------------------------------------------

# Hodges and Spear 1982, Tables 2 and 3 (garnet Fe, Mg, Mn, Ca per 12 O; biotite Fe, Mg, Ti, AlVI per 22 O)
_HS_SAMPLES = ["78B", "80D", "90A", "92D", "145E", "146B", "146D"]
_HS_GRT = [
    (2.224, 0.270, 0.324, 0.074),
    (2.282, 0.267, 0.277, 0.163),
    (2.187, 0.296, 0.415, 0.089),
    (2.295, 0.286, 0.336, 0.062),
    (2.336, 0.242, 0.377, 0.047),
    (2.066, 0.361, 0.487, 0.115),
    (2.026, 0.290, 0.502, 0.113),
]
_HS_BT = [
    (2.320, 2.262, 0.163, 1.008),
    (2.580, 2.228, 0.145, 0.907),
    (2.322, 2.360, 0.147, 0.975),
    (2.443, 2.235, 0.158, 0.970),
    (2.659, 1.977, 0.163, 0.964),
    (2.159, 2.494, 0.158, 0.971),
    (2.163, 2.502, 0.147, 0.969),
]


def _hs_table() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "grt_Fe": [g[0] for g in _HS_GRT],
            "grt_Mg": [g[1] for g in _HS_GRT],
            "grt_Mn": [g[2] for g in _HS_GRT],
            "grt_Ca": [g[3] for g in _HS_GRT],
            "bt_Fe": [b[0] for b in _HS_BT],
            "bt_Mg": [b[1] for b in _HS_BT],
            "bt_Ti": [b[2] for b in _HS_BT],
            "bt_AlVI": [b[3] for b in _HS_BT],
        },
        index=_HS_SAMPLES,
    )


def _ratio_table(grt_fe_mg: float, bt_fe_mg: float, **grt_other: float) -> pd.DataFrame:
    """One pair with prescribed Fe/Mg of garnet and of biotite (Fe + Mg of garnet = 1)."""
    g_mg = 1.0 / (1.0 + grt_fe_mg)
    return pd.DataFrame(
        {
            "grt_Fe": [1.0 - g_mg],
            "grt_Mg": [g_mg],
            "grt_Mn": [grt_other.get("mn", 0.0)],
            "grt_Ca": [grt_other.get("ca", 0.0)],
            "bt_Fe": [bt_fe_mg],
            "bt_Mg": [1.0],
            "bt_Ti": [0.0],
            "bt_AlVI": [0.0],
        }
    )


class TestGarnetBiotite:
    # Ferry and Spear 1978, Table 2A (printed): (T C, ln K) of the experiments, 2.07 kbar
    _FS_2A: ClassVar[list[tuple[int, float]]] = [
        (799, -1.155), (799, -1.258), (738, -1.271), (749, -1.330), (698, -1.342), (698, -1.353),
        (651, -1.459), (651, -1.497), (599, -1.623), (599, -1.728), (550, -1.741), (550, -1.811),
    ]  # fmt: skip

    @staticmethod
    def _fs_table(ln_k: np.ndarray) -> pd.DataFrame:
        """Pairs with biotite Mg/Fe = 1 and garnet Mg/Fe = K."""
        k = np.exp(ln_k)
        n = len(k)
        return pd.DataFrame(
            {"grt_Fe": np.ones(n), "grt_Mg": k, "grt_Mn": np.zeros(n), "grt_Ca": np.zeros(n),
             "bt_Fe": np.ones(n), "bt_Mg": np.ones(n), "bt_Ti": np.zeros(n), "bt_AlVI": np.zeros(n)}
        )  # fmt: skip

    @pytest.mark.filterwarnings("ignore:.*outside the calibrated range")
    def test_ferry_spear_equation_1(self) -> None:
        ln_k = np.array([k for _, k in self._FS_2A])
        t = gb.FerrySpear1978.temperature(self._fs_table(ln_k))["T_C"].to_numpy()
        assert t == pytest.approx(2109.0 / (0.782 - ln_k) - 273.15, abs=0.1)
        # the line through the experiments; individual runs scatter around it (largest recomputed residual 38 C)
        assert np.abs(t - np.array([x for x, _ in self._FS_2A])).max() < 40.0

    def test_ferry_spear_pressure_term(self) -> None:
        d = self._fs_table(np.array([-1.5]))
        t_default = gb.FerrySpear1978.temperature(d)["T_C"].iloc[0]
        t_207 = gb.FerrySpear1978.temperature(d, pressure_kbar=2.07)["T_C"].iloc[0]
        t_10 = gb.FerrySpear1978.temperature(d, pressure_kbar=10.0)["T_C"].iloc[0]
        assert t_default == pytest.approx(t_207)
        assert t_10 == pytest.approx(
            (12454.0 + 570.0) / (4.662 - 3 * 1.987 * -1.5) - 273.15
        )
        assert t_10 > t_207

    def test_ferry_spear_composition_limits(self) -> None:
        ok = self._fs_table(np.array([-1.5]))
        high_ca = _ratio_table(9.0, 1.0, ca=0.5)
        with pytest.warns(UserWarning, match="outside"):
            r = gb.FerrySpear1978.temperature(
                pd.concat([ok, high_ca], ignore_index=True)
            )
        assert r["in_range"].tolist() == [True, False]

    @pytest.mark.parametrize(
        ("sample", "t_calc", "t_printed"),
        [
            ("78B", 478, 477), ("80D", 512, 518), ("90A", 498, 498), ("92D", 501, 500),
            ("145E", 505, 507), ("146B", 537, 538), ("146D", 482, 481),
        ],
    )  # fmt: skip
    def test_hodges_spear_table_8_zero_wmgmn(
        self, sample: str, t_calc: int, t_printed: int
    ) -> None:
        # printed: Table 8, W_MgMn = 0, 3.76 kbar; t_calc: recomputed in the vault note Calculation - Hodges Spear 1982 Checks
        t = gb.HodgesSpear1982.temperature(
            _hs_table().loc[[sample]], pressure_kbar=3.76
        )["T_C"].iloc[0]
        assert t == pytest.approx(t_calc, abs=1.0)
        assert t == pytest.approx(t_printed, abs=6.5)

    def test_hodges_spear_w_mgmn_3500_recomputed(self) -> None:
        # recomputed values; the printed Table 8 is up to 28 C higher at W_MgMn = 3500 (see the vault note)
        t = gb.HodgesSpear1982.temperature(
            _hs_table(), pressure_kbar=3.76, w_mgmn_cal=3500.0
        )["T_C"].to_numpy()
        assert t == pytest.approx([547, 570, 585, 572, 585, 642, 586], abs=1.0)

    def test_hodges_spear_ideal_garnet(self) -> None:
        t = gb.HodgesSpear1982.temperature(_hs_table(), pressure_kbar=3.76, ideal=True)[
            "T_C"
        ].to_numpy()
        assert t == pytest.approx([468, 491, 486, 492, 499, 523, 467], abs=1.0)

    def test_hodges_spear_needs_pressure(self) -> None:
        with pytest.raises(ValueError, match="needs pressure_kbar"):
            gb.HodgesSpear1982.temperature(_hs_table())

    def test_hodges_spear_no_root(self) -> None:
        d = _hs_table().iloc[[0]].copy()
        d["bt_Mg"] = 1e-9  # K enormous: no temperature between 400 and 1600 K
        assert np.isnan(
            gb.HodgesSpear1982.temperature(d, pressure_kbar=3.76)["T_C"].iloc[0]
        )

    def test_ganguly_saxena_text_example(self) -> None:
        # p. 93: garnet Fe 0.55, Mg 0.06, Ca 0.11, Mn 0.28, ln K_D 2.22, 3.5 kbar: 510 C; 628 C for ideal Fe-Mg mixing
        bt_fe_mg = (0.55 / 0.06) / np.exp(2.22)
        d = pd.DataFrame(
            {"grt_Fe": [0.55], "grt_Mg": [0.06], "grt_Mn": [0.28], "grt_Ca": [0.11],
             "bt_Fe": [bt_fe_mg], "bt_Mg": [1.0], "bt_Ti": [0.0], "bt_AlVI": [0.0]}
        )  # fmt: skip
        t = gb.GangulySaxena1984.temperature(d, pressure_kbar=3.5)["T_C"].iloc[0]
        ti = gb.GangulySaxena1984.temperature(d, pressure_kbar=3.5, ideal=True)[
            "T_C"
        ].iloc[0]
        assert t == pytest.approx(512.0, abs=1.0)  # recomputed
        assert t == pytest.approx(510.0, abs=3.0)  # printed
        assert ti == pytest.approx(630.0, abs=1.0)
        assert ti == pytest.approx(628.0, abs=3.0)
        # sensitivity, recomputed: +-500 cal in dW_Mn moves T by about -/+23 C
        t_hi = gb.GangulySaxena1984.temperature(d, pressure_kbar=3.5, dw_mn=3500.0)[
            "T_C"
        ].iloc[0]
        assert t_hi - t == pytest.approx(23.0, abs=1.5)

    def test_ganguly_saxena_range_flag(self) -> None:
        d = _ratio_table(5.0, 1.0, ca=0.5, mn=0.0)
        with pytest.warns(UserWarning, match="outside|range"):
            r = gb.GangulySaxena1984.temperature(d, pressure_kbar=5.0)
        assert not bool(r["in_range"].iloc[0])

    def test_options_and_columns(self) -> None:
        d = _hs_table()
        with pytest.raises(TypeError, match="no option"):
            gb.FerrySpear1978.temperature(d, ideal=True)
        with pytest.raises(ValueError, match="by role"):
            gb.FerrySpear1978.temperature(d.drop(columns=["bt_Ti"]))

    def test_pressure_column(self) -> None:
        d = _hs_table().iloc[:2].copy()
        d["P"] = [3.0, 6.0]
        t = gb.GangulySaxena1984.temperature(d, pressure_kbar="P")["T_C"].to_numpy()
        t0 = gb.GangulySaxena1984.temperature(d.iloc[[0]], pressure_kbar=3.0)[
            "T_C"
        ].iloc[0]
        assert t[0] == pytest.approx(t0)

    def test_compositions_from_oxides(self) -> None:
        from petropandas.data import minerals

        grt = minerals.oxides.select("Garnet", on="Mineral").head(3)
        bt = minerals.oxides.select("Biotite", on="Mineral").head(3)
        d = gb.compositions(grt, bt)
        assert list(d.columns) == [*gb.GRT_COLUMNS, *gb.BT_COLUMNS]
        c_g, c_b = grt.cations(n_oxygens=12), bt.cations(n_oxygens=11)
        assert d["grt_Fe"].iloc[0] == pytest.approx(
            c_g["Fe{2+}"].iloc[0] + c_g["Fe{3+}"].iloc[0]
        )
        assert d["bt_AlVI"].iloc[0] == pytest.approx(
            c_b["Al{3+}"].iloc[0] - (4.0 - c_b["Si{4+}"].iloc[0])
        )
        d2 = gb.compositions(grt, bt, fe="fe2")
        assert (d2["grt_Fe"] <= d["grt_Fe"]).all()
        with pytest.raises(ValueError, match="fe must"):
            gb.compositions(grt, bt, fe="x")
        with pytest.raises(ValueError, match="one row per pair"):
            gb.compositions(grt, bt.head(2))
        r = gb.FerrySpear1978.temperature(d)
        assert len(r) == 3
        assert r.attrs["calibration"] == "FerrySpear1978"


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Grt-Cpx
# ---------------------------------------------------------------------------

# Krogh Ravna 2000, Table 4 (sample SA1-3a), oxides wt%
_GRT_SA1 = {
    "SiO2": 37.50,
    "TiO2": 0.03,
    "Al2O3": 20.21,
    "FeO": 26.30,
    "MnO": 2.94,
    "MgO": 3.25,
    "CaO": 9.45,
}
_CPX_SA1 = {"SiO2": 50.95, "TiO2": 0.23, "Al2O3": 2.42, "FeO": 12.35, "MnO": 0.33, "MgO": 10.93, "CaO": 21.39, "Na2O": 0.62}  # fmt: skip


@pytest.mark.filterwarnings("ignore:.*outside the calibrated range")
class TestGarnetClinopyroxene:
    @staticmethod
    def _pair(x_ca: float, kd: float, mn: float = 0.0) -> pd.DataFrame:
        mg = (1.0 - x_ca - mn) / (1.0 + kd)
        return pd.DataFrame(
            [{"grt_Fe": kd * mg, "grt_Mg": mg, "grt_Mn": mn, "grt_Ca": x_ca, "cpx_Fe": 1.0, "cpx_Mg": 1.0}]
        )  # fmt: skip

    def test_ellis_green_table_4_cima_di_gagnone(self) -> None:
        # Ellis and Green 1979 Table 4, sample 160-4-8: K_D 6.35, X_Ca 0.133, T1 717 C at 25 kbar (printed)
        t = gc.EllisGreen1979.temperature(self._pair(0.133, 6.35), pressure_kbar=25.0)
        assert t["T_C"].iloc[0] == pytest.approx(717.0, abs=1.5)

    def test_krogh_1988_table_1_row(self) -> None:
        # Krogh 1988 Table 1: X_Ca 0.355, ln Kd 2.934, Tc 603 C at 30 kbar (printed)
        d = self._pair(0.355, float(np.exp(2.934)))
        assert gc.Krogh1988.temperature(d, pressure_kbar=30.0)["T_C"].iloc[
            0
        ] == pytest.approx(603.0, abs=1.5)

    def test_krogh_ravna_table_5(self) -> None:
        # Krogh Ravna 2000 Table 5, run C7 at 3.2 GPa: 921 C (this paper), 996 (Krogh 1988), 1004 (Powell 1985), 1019 (Ellis and Green)
        d = pd.DataFrame(
            [{"grt_Fe": 0.522, "grt_Mg": 1.875, "grt_Mn": 0.0, "grt_Ca": 0.540, "cpx_Fe": 0.082, "cpx_Mg": 0.931}]
        )  # fmt: skip
        for cal, printed in (
            (gc.KroghRavna2000, 921.0),
            (gc.Krogh1988, 996.0),
            (gc.Powell1985, 1004.0),
            (gc.EllisGreen1979, 1019.0),
        ):
            res = cal.temperature(d, pressure_kbar=32.0)
            assert res["T_C"].iloc[0] == pytest.approx(printed, abs=1.5), cal.name

    def test_x_ca_with_mn_option(self) -> None:
        # Krogh Ravna 2000 Table 4 quotes Ellis and Green (740 C) and Powell (722 C) with X_Ca = 0.267 including Mn
        d = pd.DataFrame(
            [{"grt_Fe": 1.621, "grt_Mg": 0.383, "grt_Mn": 0.197, "grt_Ca": 0.800, "cpx_Fe": 1.0, "cpx_Mg": 1.767}]
        )  # fmt: skip
        eg = gc.EllisGreen1979.temperature(d, pressure_kbar=10.0, x_ca_with_mn=True)
        pw = gc.Powell1985.temperature(d, pressure_kbar=10.0, x_ca_with_mn=True)
        assert eg["T_C"].iloc[0] == pytest.approx(740.0, abs=1.5)
        assert pw["T_C"].iloc[0] == pytest.approx(722.0, abs=1.5)
        default = gc.EllisGreen1979.temperature(d, pressure_kbar=10.0)
        assert (
            default["T_C"].iloc[0] - eg["T_C"].iloc[0] > 10.0
        )  # Mn in the denominator matters

    def test_pressure_is_required_and_a_column_name_works(self) -> None:
        d = self._pair(0.2, 4.0)
        with pytest.raises(ValueError, match="needs pressure_kbar"):
            gc.Powell1985.temperature(d)
        d["P"] = 20.0
        a = gc.Powell1985.temperature(d, pressure_kbar="P")["T_C"].iloc[0]
        b = gc.Powell1985.temperature(d, pressure_kbar=20.0)["T_C"].iloc[0]
        assert a == pytest.approx(b)
        with pytest.raises(TypeError, match="no option"):
            gc.Krogh1988.temperature(d, pressure_kbar=20.0, x_ca_with_mn=True)

    def test_pressure_slope(self) -> None:
        # the printed pressure terms: 10.86 (Ellis and Green), 10 (Powell, Krogh) and 16.94 K/kbar (Krogh Ravna) in the numerator
        d = self._pair(0.25, 5.0)
        for cal, slope in (
            (gc.EllisGreen1979, 10.86),
            (gc.Powell1985, 10.0),
            (gc.Krogh1988, 10.0),
            (gc.KroghRavna2000, 16.94),
        ):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                t1 = cal.temperature(d, pressure_kbar=10.0)["T_C"].iloc[0]
                t2 = cal.temperature(d, pressure_kbar=20.0)["T_C"].iloc[0]
            ln_kd = np.log(5.0)
            den = (
                ln_kd
                + {
                    "EllisGreen1979": 1.9034,
                    "Powell1985": 1.735,
                    "Krogh1988": 1.393,
                    "KroghRavna2000": 1.223,
                }[cal.name]
            )
            assert t2 - t1 == pytest.approx(10.0 * slope / den, rel=1e-6), cal.name

    def test_range_flags(self) -> None:
        d = self._pair(0.25, 5.0)
        with pytest.warns(UserWarning, match="outside"):
            r = gc.EllisGreen1979.temperature(d, pressure_kbar=5.0)  # below 15 kbar
        assert not r["in_range"].iloc[0]
        with pytest.warns(UserWarning, match="outside"):
            r = gc.Krogh1988.temperature(
                self._pair(0.6, 5.0), pressure_kbar=30.0
            )  # X_Ca above 0.5
        assert not r["in_range"].iloc[0]

    def test_compositions_from_oxides(self) -> None:
        # Krogh Ravna 2000 Table 4: 711 C at 1.0 GPa, cpx Mg/Fe2+ = 1.767. The Droop split reproduces the cpx;
        # for the garnet it gives Fe2+ = 1.59 against the paper's 1.62, hence about 10 C more
        c = gc.compositions(pd.DataFrame([_GRT_SA1]), pd.DataFrame([_CPX_SA1]))
        assert list(c.columns) == [*gc.GRT_COLUMNS, *gc.CPX_COLUMNS]
        t = gc.KroghRavna2000.temperature(c, pressure_kbar=10.0)["T_C"].iloc[0]
        assert t == pytest.approx(711.0, abs=11.0)
        assert c["cpx_Mg"].iloc[0] / c["cpx_Fe"].iloc[0] == pytest.approx(
            1.766917, abs=0.002
        )
        total = gc.compositions(
            pd.DataFrame([_GRT_SA1]), pd.DataFrame([_CPX_SA1]), fe_cpx="total"
        )
        assert total["cpx_Fe"].iloc[0] > c["cpx_Fe"].iloc[0]
        with pytest.raises(ValueError, match="fe_grt"):
            gc.compositions(
                pd.DataFrame([_GRT_SA1]), pd.DataFrame([_CPX_SA1]), fe_grt="x"
            )
        with pytest.raises(ValueError, match="one row per pair"):
            gc.compositions(pd.DataFrame([_GRT_SA1] * 2), pd.DataFrame([_CPX_SA1]))


# ---------------------------------------------------------------------------
# Amp-Pl
# ---------------------------------------------------------------------------

# Blundy and Holland 1990, Table 7, analysis JM64HBL1A (amphibole as printed, cations on 23 O)
_JM64 = {
    "amp_Si": 7.190, "amp_Al": 0.810 + 0.239, "amp_Ti": 0.051, "amp_Fe3": 0.297, "amp_Fe2": 1.153,
    "amp_Mg": 3.291, "amp_Mn": 0.032, "amp_Ca": 1.878, "amp_Na": 0.048 + 0.142, "amp_K": 0.068,
    "plag_Xab": 0.55,
}  # fmt: skip


# Vernon hornblende analysis (same as tests/test_minerals.py), oxide wt%, total Fe as FeO
_VERNON_HBL_OX = {
    "Na2O": 1.20, "MgO": 13.75, "Al2O3": 13.01, "SiO2": 45.42, "K2O": 0.24,
    "CaO": 10.92, "TiO2": 0.74, "MnO": 0.36, "FeO": 12.36,
}  # fmt: skip


@pytest.mark.filterwarnings("ignore:.*outside the calibrated range")
class TestAmphiblePlagioclase:
    def test_site_fractions_are_consistent(self) -> None:
        s = ap.site_fractions(pd.DataFrame([_JM64]))
        assert (s["XSiT1"] + s["XAlT1"]).iloc[0] == pytest.approx(1.0)
        assert (s["XvA"] + s["XNaA"] + s["XKA"]).iloc[0] == pytest.approx(1.0)
        assert s["XCaM4"].iloc[0] == pytest.approx(1.878 / 2.0)
        assert s["XAlM2"].iloc[0] == pytest.approx((1.049 + 7.190 - 8.0) / 2.0)

    def test_blundy_holland_1990_algebra(self) -> None:
        # eq. 4b at Si 6.9, X_ab 0.55, 2 kbar: T = (0.677*2 - 48.98)/(-0.0429 - R ln K)
        d = pd.DataFrame([{**_JM64, "amp_Si": 6.9, "plag_Xab": 0.55}])
        k = (6.9 - 4.0) / (8.0 - 6.9) * 0.55
        expected = (0.677 * 2.0 - 48.98) / (-0.0429 - 0.008314 * np.log(k)) - 273.15
        assert ap.BlundyHolland1990.temperature(d, pressure_kbar=2.0)["T_C"].iloc[
            0
        ] == pytest.approx(expected)
        t4a = ap.BlundyHolland1990.temperature(d, pressure_kbar=2.0, form="4a")[
            "T_C"
        ].iloc[0]
        assert t4a != pytest.approx(expected)
        with pytest.raises(ValueError, match="form"):
            ap.BlundyHolland1990.temperature(d, pressure_kbar=2.0, form="4c")

    def test_pressure_is_required_and_a_column_name_works(self) -> None:
        d = pd.DataFrame([_JM64])
        with pytest.raises(ValueError, match="needs pressure_kbar"):
            ap.HollandBlundy1994B.temperature(d)
        d["P"] = 3.0
        a = ap.HollandBlundy1994B.temperature(d, pressure_kbar="P")["T_C"].iloc[0]
        b = ap.HollandBlundy1994B.temperature(d, pressure_kbar=3.0)["T_C"].iloc[0]
        assert a == pytest.approx(b)
        with pytest.raises(TypeError, match="no option"):
            ap.HollandBlundy1994A.temperature(d, pressure_kbar=3.0, form="4a")

    def test_range_flags(self) -> None:
        low_si = pd.DataFrame([{**_JM64, "amp_Si": 6.9}])
        high_si = pd.DataFrame([{**_JM64, "amp_Si": 7.95}])
        assert ap.BlundyHolland1990.temperature(low_si, pressure_kbar=2.0)[
            "in_range"
        ].iloc[0]
        assert not ap.BlundyHolland1990.temperature(high_si, pressure_kbar=2.0)[
            "in_range"
        ].iloc[0]
        # thermometer B: 0.1 < X_An < 0.9
        x = pd.DataFrame([{**_JM64, "plag_Xab": 0.02}])
        assert not ap.HollandBlundy1994B.temperature(x, pressure_kbar=2.0)[
            "in_range"
        ].iloc[0]

    def test_holland_blundy_fe3_constraints(self) -> None:
        # Holland and Blundy 1994 Appendix B: f_av between the largest lower and smallest upper bound,
        # Fe3+ = 46 (1 - f_av), cations renormalised by f_av; derived consistency, not a printed value
        hbl = pd.DataFrame([_VERNON_HBL_OX, _VERNON_HBL_OX]).fillna(0.0)
        r = ap.holland_blundy_fe3(hbl)
        assert r["consistent"].all()
        assert (r["f_B"] <= r["f_av"]).all() and (r["f_av"] <= r["f_A"]).all()
        assert r["Fe3"].iloc[0] == pytest.approx(46.0 * (1.0 - r["f_av"].iloc[0]))
        c = hbl.cations(n_oxygens=23)
        fe_tot = c["Fe{2+}"].iloc[0]
        assert r["Fe2"].iloc[0] + r["Fe3"].iloc[0] == pytest.approx(
            r["f_av"].iloc[0] * fe_tot
        )
        # the renormalised sum satisfies constraint 1 (sum <= 16) and constraint 6 (Si + Al >= 8)
        s = c.sum(axis=1).iloc[0] * r["f_av"].iloc[0]
        assert s <= 16.0
        assert (c["Si{4+}"].iloc[0] + c["Al{3+}"].iloc[0]) * r["f_av"].iloc[
            0
        ] >= 8.0 - 1e-9
        # an analysis that cannot be made stoichiometric gives NaN
        bad = hbl.copy()
        bad["SiO2"] = 30.0
        assert not ap.holland_blundy_fe3(bad)["consistent"].any()
        assert ap.holland_blundy_fe3(bad)["f_av"].isna().all()
        with pytest.raises(ValueError, match="f9"):
            ap.holland_blundy_fe3(hbl, f9="x")

    def test_compositions_fe3_methods(self) -> None:
        hbl = pd.DataFrame([_VERNON_HBL_OX]).fillna(0.0)
        plag = pd.DataFrame(
            [{"SiO2": 56.0, "Al2O3": 27.5, "CaO": 9.5, "Na2O": 5.8, "K2O": 0.2}]
        )
        a = ap.compositions(hbl, plag)
        b = ap.compositions(hbl, plag, fe3_method="average")
        assert a["amp_Fe3"].iloc[0] != pytest.approx(b["amp_Fe3"].iloc[0])
        assert a["plag_Xab"].iloc[0] == pytest.approx(b["plag_Xab"].iloc[0])

    def test_compositions_from_oxides(self) -> None:
        amph = data.minerals.oxides.select("Amphibole", on="Mineral").head(3)
        plag = data.minerals.oxides.select("Plagioclase", on="Mineral").head(3)
        c = ap.compositions(amph, plag)
        assert list(c.columns) == [*ap.AMP_COLUMNS, *ap.PLAG_COLUMNS]
        assert ((c["plag_Xab"] >= 0) & (c["plag_Xab"] <= 1)).all()
        # the bundled amphiboles are actinolites (Si about 7.9): outside every calibrated range
        for cal in ap.CALIBRATIONS:
            assert not cal.temperature(c, pressure_kbar=6.0)["in_range"].any()
        with pytest.raises(ValueError, match="one row per pair"):
            ap.compositions(amph, plag.head(2))


# ---------------------------------------------------------------------------
# Opx-Cpx, Ca-in-Opx, Na-Opx-Cpx and Al-in-Opx (Brey and Kohler 1990)
# ---------------------------------------------------------------------------

_BK_OPX = {
    "SiO2": 56.99903,
    "Al2O3": 1.25146,
    "Cr2O3": 0.26337,
    "FeO": 6.42004,
    "MgO": 33.52752,
    "CaO": 1.53858,
}
_BK_CPX = {
    "SiO2": 55.56289,
    "Al2O3": 1.89475,
    "Cr2O3": 0.52958,
    "FeO": 4.43318,
    "MgO": 20.33242,
    "CaO": 16.15299,
    "Na2O": 1.09417,
}
_BK_GRT = {"SiO2": 42.25450, "TiO2": 0.28088, "Al2O3": 22.22844, "Cr2O3": 2.22683, "FeO": 7.40843, "MnO": 0.28269, "MgO": 20.73014, "CaO": 4.58810}  # fmt: skip


class TestPyroxene:
    """The worked example of Brey and Kohler 1990 (Appendix, p. 1378) is printed as wt% and AFU."""

    @staticmethod
    def _pair() -> pd.DataFrame:
        return px.compositions(
            pd.DataFrame([_BK_OPX]), pd.DataFrame([_BK_CPX]), pd.DataFrame([_BK_GRT])
        )

    def test_compositions_reproduce_the_printed_afu(self) -> None:
        d = self._pair().iloc[0]
        for key, printed in {
            "opx_Ca": 0.057, "opx_Fe": 0.185648, "opx_Mg": 1.728252, "opx_Al": 0.051,
            "cpx_Ca": 0.619977, "cpx_Na": 0.075997, "cpx_Fe": 0.132812, "cpx_Mg": 1.085832,
            "grt_Ca": 0.348793, "grt_Fe": 0.439601, "grt_Mg": 2.192743, "grt_Al": 1.858838,
        }.items():  # fmt: skip
            assert d[key] == pytest.approx(printed, abs=1.5e-3), key

    def test_printed_t_and_p_from_oxides(self) -> None:
        # printed: T_BKN + P_BKN = 1389 C / 59.1 kb
        r = px.brey_kohler_pt(self._pair())
        assert r["converged"].iloc[0]
        assert r["T_C"].iloc[0] == pytest.approx(1389.0, abs=1.5)
        assert r["P_kbar"].iloc[0] == pytest.approx(59.1, abs=0.1)

    def test_t_bkn_at_the_printed_pressure(self) -> None:
        t = px.BreyKohler1990.temperature(self._pair(), pressure_kbar=59.1)
        assert t["T_C"].iloc[0] == pytest.approx(1389.0, abs=1.5)
        assert bool(t["in_range"].iloc[0])

    def test_al_in_opx_at_the_printed_temperature(self) -> None:
        p = px.BreyKohler1990AlInOpx.pressure(self._pair(), temperature_c=1389.0)
        assert p["P_kbar"].iloc[0] == pytest.approx(59.1, abs=0.1)

    def test_equations_agree_in_the_cms_limit(self) -> None:
        d = self._pair().assign(cpx_Na=0.0, opx_Na=0.0, opx_Fe=0.0, cpx_Fe=0.0)
        # without Fe and Na eq. 9 is eq. 4
        a = px.BreyKohler1990.temperature(d, pressure_kbar=30.0)["T_C"]
        b = px.BreyKohler1990CMS.temperature(d, pressure_kbar=30.0)["T_C"]
        assert float(a.iloc[0]) == pytest.approx(float(b.iloc[0]), abs=1e-9)

    def test_ca_in_opx_and_na_equations(self) -> None:
        d = self._pair().assign(opx_Na=0.01)
        ca = px.BreyKohler1990CaInOpx.temperature(d, pressure_kbar=30.0)["T_C"]
        assert ca.iloc[0] == pytest.approx(
            (6425 + 26.4 * 30) / (-np.log(d["opx_Ca"].iloc[0]) + 1.843) - 273.15
        )
        na = px.BreyKohler1990NaOpxCpx.temperature(d, pressure_kbar=30.0)["T_C"]
        assert na.iloc[0] == pytest.approx(
            (35000 + 61.5 * 30) / (np.log(0.01 / d["cpx_Na"].iloc[0]) ** 2 + 19.8)
            - 273.15
        )

    def test_pressure_flag_and_errors(self) -> None:
        d = self._pair()
        with pytest.warns(UserWarning, match="outside the calibrated range"):
            r = px.BreyKohler1990.temperature(d, pressure_kbar=80.0)
        assert not bool(r["in_range"].iloc[0])
        with pytest.raises(ValueError, match="needs pressure_kbar"):
            px.BreyKohler1990.temperature(d)
        with pytest.raises(ValueError, match="solves for pressure"):
            px.BreyKohler1990AlInOpx.temperature(d)
        with pytest.raises(ValueError, match="needs temperature_c"):
            px.BreyKohler1990AlInOpx.pressure(d)
        with pytest.raises(ValueError, match="lacks column"):
            px.BreyKohler1990.temperature(d[["opx_Ca"]], pressure_kbar=10.0)

    def test_non_peridotite_gives_nan(self) -> None:
        d = self._pair().assign(grt_Ca=0.01, grt_Al=1.0, grt_Cr=0.0, opx_Al=0.0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = px.brey_kohler_pt(d.assign(cpx_Na=0.5))
        assert ((r["converged"]) | r["T_C"].isna()).all()


# ---------------------------------------------------------------------------
# Al-in-hornblende (Anderson and Smith 1995, secondary: Anderson et al. 2008 eq. 9)
# ---------------------------------------------------------------------------


# Anderson and Smith 1995 Table 1 (Mount Stuart batholith): sample, X_Ab(plagioclase), Si, [4]Al, [6]Al of the
# hornblende per 13 cations, then P1 (Schmidt 1992) and T1, P2 (Anderson and Smith) and T2, all printed
_AS_TABLE_1 = (
    ("e91-2b", 0.640, 6.713, 1.287, 0.260, 4.4, 741, 3.1, 760),
    ("w91-8", 0.667, 6.680, 1.320, 0.203, 4.2, 742, 3.0, 761),
    ("w91-1", 0.688, 6.901, 1.099, 0.155, 3.0, 708, 2.6, 714),
    ("e91-15", 0.675, 6.998, 1.002, 0.203, 2.7, 694, 2.5, 697),
    ("IC-1", 0.636, 6.849, 1.151, 0.185, 3.4, 728, 2.6, 739),
    ("IC-7", 0.640, 7.091, 0.909, 0.258, 2.5, 684, 2.5, 685),
    ("93sw-4", 0.688, 6.950, 1.050, 0.140, 2.7, 702, 2.4, 706),
    ("SP-1", 0.635, 7.262, 0.738, 0.326, 2.1, 651, 2.2, 650),
    ("93se-6", 0.680, 7.148, 0.852, 0.197, 2.0, 669, 2.0, 669),
    ("ms-181", 0.717, 7.095, 0.905, 0.133, 1.9, 674, 1.9, 674),
    ("SP-8a", 0.654, 7.322, 0.678, 0.321, 1.7, 636, 1.9, 634),
    ("427", 0.690, 7.074, 0.926, 0.104, 1.9, 685, 1.8, 686),
    ("93se-9", 0.717, 7.124, 0.877, 0.110, 1.7, 670, 1.7, 670),
    ("SP-8b", 0.654, 7.309, 0.692, 0.225, 1.4, 644, 1.5, 643),
    ("e91-14", 0.685, 7.307, 0.693, 0.220, 1.3, 638, 1.5, 637),
    ("93sw-14", 0.720, 7.166, 0.834, 0.092, 1.4, 664, 1.5, 663),
    ("329b", 0.590, 7.340, 0.660, 0.224, 1.2, 653, 1.3, 652),
    ("w91-6a", 0.597, 7.355, 0.645, 0.174, 0.9, 652, 1.0, 650),
    ("93sw-2", 0.680, 7.309, 0.691, 0.118, 0.8, 645, 0.9, 644),
    ("304-1", 0.705, 7.244, 0.756, 0.047, 0.8, 656, 0.9, 655),
    ("93sw-9", 0.677, 7.337, 0.663, 0.088, 0.6, 642, 0.7, 641),
    ("93se-12a", 0.680, 7.405, 0.595, 0.150, 0.5, 624, 0.6, 623),
    ("93sw-6", 0.671, 7.315, 0.685, 0.027, 0.4, 651, 0.5, 651),
)  # fmt: skip


def _table1_amphiboles() -> pd.DataFrame:
    """Hornblendes of Table 1: only Si, Al and X_Ab are printed, so the other cations are set to
    sum to 13 (Fe# 0.50, Fe3+/Fe 0.30); eq. 4a of Blundy and Holland and the barometers use Si, Al and X_Ab only."""
    out = []
    for _, ab_pl, si, al4, al6, *_ in _AS_TABLE_1:
        rest = 13.0 - si - (al4 + al6)
        fe = 0.5 * rest
        out.append(
            {
                "amp_Si": si, "amp_Al": al4 + al6, "amp_Ti": 0.0, "amp_Fe3": 0.3 * fe, "amp_Fe2": 0.7 * fe,
                "amp_Mg": 0.5 * rest, "amp_Mn": 0.0, "amp_Ca": 1.8, "amp_Na": 0.4, "amp_K": 0.1, "plag_Xab": ab_pl,
            }
        )  # fmt: skip
    return pd.DataFrame(out, index=[r[0] for r in _AS_TABLE_1])


class TestAlInHornblende:
    def test_table_1_pressures_p2_from_al_and_t2(self) -> None:
        d = _table1_amphiboles()
        t2 = np.array([r[8] for r in _AS_TABLE_1], dtype=float)
        p = ab.AndersonSmith1995.pressure(d, temperature_c=t2)["P_kbar"].to_numpy()
        printed = np.array([r[7] for r in _AS_TABLE_1])
        assert np.abs(p - printed).max() < 0.06  # printed to 0.1 kbar

    def test_table_1_schmidt_p1(self) -> None:
        d = _table1_amphiboles()
        p = ab.Schmidt1992.pressure(d)["P_kbar"].to_numpy()
        printed = np.array([r[5] for r in _AS_TABLE_1])
        assert np.abs(p - printed).max() < 0.07

    def test_table_1_blundy_holland_4a_temperatures(self) -> None:
        # printed T2 at P2 and T1 at P1: BH90 eq. 4a is what Anderson and Smith used (to 1 C)
        d = _table1_amphiboles()
        bh = ap.BlundyHolland1990
        for p_col, t_col in ((7, 8), (5, 6)):
            p = np.array([r[p_col] for r in _AS_TABLE_1])
            t = bh.temperature(d, pressure_kbar=p, form="4a")["T_C"].to_numpy()
            printed = np.array([r[t_col] for r in _AS_TABLE_1], dtype=float)
            assert np.abs(t - printed).max() < 1.2

    def test_table_1_coupled_solution(self) -> None:
        r = ab.anderson_smith_pt(_table1_amphiboles())
        assert r["converged"].all()
        assert np.abs(r["P_kbar"] - [x[7] for x in _AS_TABLE_1]).max() < 0.1
        assert np.abs(r["T_C"] - [x[8] for x in _AS_TABLE_1]).max() < 1.5

    def test_equation_at_al_2(self) -> None:
        d = _table1_amphiboles().iloc[:1].assign(amp_Al=2.0)
        r700 = ab.AndersonSmith1995.pressure(d, temperature_c=700.0, basis="23O")
        assert r700["P_kbar"].iloc[0] == pytest.approx(
            6.159, abs=0.001
        )  # recomputed in the vault
        r675 = ab.AndersonSmith1995.pressure(d, temperature_c=675.0, basis="23O")
        assert r675["P_kbar"].iloc[0] == pytest.approx(4.76 * 2.0 - 3.01)
        assert ab.JohnsonRutherford1989.pressure(d, basis="23O")["P_kbar"].iloc[
            0
        ] == pytest.approx(4.23 * 2.0 - 3.46)

    def test_13_cation_basis_ignores_the_fe3_split(self) -> None:
        d = _table1_amphiboles().iloc[:2]
        e = d.assign(amp_Fe3=0.0, amp_Fe2=d["amp_Fe2"] + d["amp_Fe3"])
        assert ab.al_total(d) == pytest.approx(ab.al_total(e))
        assert ab.al_total(d) == pytest.approx(
            d["amp_Al"].to_numpy()
        )  # these sum to 13 already

    def test_range_flags(self) -> None:
        d = _table1_amphiboles().iloc[:1]  # P about 3 kbar, T 760 C
        ok = ab.AndersonSmith1995.pressure(d, temperature_c=760.0)
        assert bool(ok["in_range"].iloc[0])
        assert not bool(
            ab.AndersonSmith1995.pressure(d, temperature_c=850.0)["in_range"].iloc[0]
        )
        fe_rich = d.assign(amp_Fe2=d["amp_Fe2"] + d["amp_Mg"] - 0.1, amp_Mg=0.1)
        assert not bool(
            ab.AndersonSmith1995.pressure(fe_rich, temperature_c=760.0)[
                "in_range"
            ].iloc[0]
        )
        low_fe3 = d.assign(amp_Fe2=d["amp_Fe2"] + d["amp_Fe3"], amp_Fe3=0.0)
        assert not bool(
            ab.AndersonSmith1995.pressure(low_fe3, temperature_c=760.0)[
                "in_range"
            ].iloc[0]
        )

    def test_arguments_and_errors(self) -> None:
        d = _table1_amphiboles().iloc[:1]
        with pytest.raises(ValueError, match="needs temperature_c"):
            ab.AndersonSmith1995.pressure(d)
        with pytest.raises(ValueError, match="solves for pressure"):
            ab.AndersonSmith1995.temperature(d)
        with pytest.raises(ValueError, match="basis"):
            ab.al_total(d, "12O")
        with pytest.raises(ValueError, match="lacks column"):
            ab.al_total(d[["amp_Al"]])
        r = ab.AndersonSmith1995.pressure(d.assign(T=700.0), temperature_c="T")
        assert r["T_C"].iloc[0] == 700.0
        assert np.isnan(ab.Schmidt1992.pressure(d)["T_C"].iloc[0])

    def test_unphysical_rows_give_nan_in_the_coupled_solution(self) -> None:
        d = _table1_amphiboles().iloc[:1].assign(amp_Al=0.2, amp_Si=7.9)
        r = ab.anderson_smith_pt(d)
        assert r["P_kbar"].isna().all() or (r["P_kbar"] > 0).all()


_P08_WR = {"SiO2": 50.2, "TiO2": 2.83, "Al2O3": 13.74, "FeO": 11.07, "MnO": 0.17, "MgO": 6.6, "CaO": 10.48, "Na2O": 2.49, "K2O": 0.57, "Cr2O3": 0.202}  # fmt: skip
_P08_CPX = {"SiO2": 52.9, "TiO2": 0.7, "Al2O3": 2.1, "FeO": 7.6, "MgO": 17.9, "CaO": 18.7, "Na2O": 0.27, "Cr2O3": 0.2}  # fmt: skip


class TestClinopyroxeneLiquid:
    """Putirka 2008, eqs. 30-34 and 32d, on the Hawaii pair of Table 4 (p. 102)."""

    @pytest.fixture
    def table(self) -> pd.DataFrame:
        return pl.compositions(pd.DataFrame([_P08_WR]), pd.DataFrame([_P08_CPX]))

    def test_liquid_cation_fractions_table_4(self, table: pd.DataFrame) -> None:
        # printed whole-rock cation fractions of Table 4
        printed = {"liq_Si": 0.4795, "liq_Ti": 0.0203, "liq_Al": 0.1547, "liq_Fe": 0.0884, "liq_Mn": 0.0014,
                   "liq_Mg": 0.0940, "liq_Ca": 0.1072, "liq_Na": 0.0461, "liq_K": 0.0069, "liq_Cr": 0.0015}  # fmt: skip
        for k, v in printed.items():
            assert table[k].iloc[0] == pytest.approx(v, abs=6e-5), k

    def test_cpx_components_table_4(self, table: pd.DataFrame) -> None:
        c = pl._components(table)
        # printed Table 4: Al(IV) 0.0663, Al(VI) 0.0242, Jd 0.0191, CaTs 0.0051, CaTi 0.0306, DiHd 0.6938, EnFs 0.2570
        assert c["alIV"][0] == pytest.approx(0.0663, abs=2e-4)
        assert c["alVI"][0] == pytest.approx(0.0242, abs=2e-4)
        assert c["jd"][0] == pytest.approx(0.0191, abs=2e-4)
        assert c["cats"][0] == pytest.approx(0.0051, abs=2e-4)
        assert c["cati"][0] == pytest.approx(0.0306, abs=2e-4)
        assert c["dihd"][0] == pytest.approx(0.6938, abs=5e-4)
        assert c["ensfs"][0] == pytest.approx(0.2570, abs=5e-4)

    @pytest.mark.parametrize(
        ("cal", "printed"),
        [
            (pl.Putirka2008Eq30, 4.9),
            (pl.Putirka2008Eq31, 6.3),
            (pl.Putirka2008Eq32a, 4.0),
        ],
    )
    def test_barometers_table_4(
        self, table: pd.DataFrame, cal: pl.CpxLiqCalibration, printed: float
    ) -> None:
        r = cal.pressure(table, temperature_c=1214.0)
        assert r["P_kbar"].iloc[0] == pytest.approx(printed, abs=0.06)
        assert bool(r["in_range"].iloc[0])

    @pytest.mark.parametrize(
        ("cal", "printed"),
        [
            (pl.Putirka2008Eq32d, 1199.0),
            (pl.Putirka2008Eq33, 1198.0),
            (pl.Putirka2008Eq34, 1198.0),
        ],
    )
    def test_thermometers_table_4(
        self, table: pd.DataFrame, cal: pl.CpxLiqCalibration, printed: float
    ) -> None:
        # P is not printed; 4.9 kbar (the Eq. 30 pressure) reproduces the printed T within 2 C
        r = cal.temperature(table, pressure_kbar=4.9)
        assert r["T_C"].iloc[0] == pytest.approx(printed, abs=2.0)

    def test_coupled_solution_satisfies_both(self, table: pd.DataFrame) -> None:
        r = pl.putirka_pt(table)
        assert bool(r["converged"].iloc[0])
        t, p = float(r["T_C"].iloc[0]), float(r["P_kbar"].iloc[0])
        assert pl.Putirka2008Eq31.pressure(table, temperature_c=t)["P_kbar"].iloc[
            0
        ] == pytest.approx(p, abs=1e-4)
        assert pl.Putirka2008Eq33.temperature(table, pressure_kbar=p)["T_C"].iloc[
            0
        ] == pytest.approx(t, abs=1e-3)

    def test_clinopyroxene_only_equations_ignore_the_liquid(
        self, table: pd.DataFrame
    ) -> None:
        cpx_only = table[[c for c in table.columns if c.startswith("cpx_")]]
        a = pl.Putirka2008Eq32a.pressure(cpx_only, temperature_c=1214.0)["P_kbar"].iloc[
            0
        ]
        b = pl.Putirka2008Eq32a.pressure(table, temperature_c=1214.0)["P_kbar"].iloc[0]
        assert a == pytest.approx(b)
        liq_only = table[[c for c in table.columns if c.startswith("liq_")]]
        assert pl.Putirka2008Eq34.temperature(liq_only, pressure_kbar=4.9)["T_C"].iloc[
            0
        ] == pytest.approx(
            pl.Putirka2008Eq34.temperature(table, pressure_kbar=4.9)["T_C"].iloc[0]
        )

    def test_errors_and_range_flags(self, table: pd.DataFrame) -> None:
        with pytest.raises(ValueError, match="solves for pressure"):
            pl.Putirka2008Eq31.temperature(table, pressure_kbar=5.0)
        with pytest.raises(ValueError, match="solves for temperature"):
            pl.Putirka2008Eq33.pressure(table, temperature_c=1200.0)
        with pytest.raises(ValueError, match="needs pressure_kbar"):
            pl.Putirka2008Eq33.temperature(table)
        with pytest.raises(ValueError, match="needs temperature_c"):
            pl.Putirka2008Eq31.pressure(table)
        with pytest.raises(ValueError, match="lacks column"):
            pl.Putirka2008Eq33.temperature(
                table.drop(columns=["liq_Na"]), pressure_kbar=5.0
            )
        with pytest.raises(ValueError, match="one row per pair"):
            pl.compositions(pd.DataFrame([_P08_WR, _P08_WR]), pd.DataFrame([_P08_CPX]))
        assert not bool(
            pl.Putirka2008Eq33.temperature(table, pressure_kbar=80.0)["in_range"].iloc[
                0
            ]
        )

    def test_h2o_enters_eq_31_and_33(self, table: pd.DataFrame) -> None:
        dry = pl.Putirka2008Eq31.pressure(table, temperature_c=1214.0)["P_kbar"].iloc[0]
        wet = pl.Putirka2008Eq31.pressure(table, temperature_c=1214.0, h2o=2.0)[
            "P_kbar"
        ].iloc[0]
        assert wet - dry == pytest.approx(0.3962 * 2.0)

    def test_registered(self) -> None:
        assert registry.default("Cpx-Liq") is pl.Putirka2008Eq33
        assert registry.default("Cpx-Liq-P") is pl.Putirka2008Eq31
        assert len(registry.by_method("Cpx-Liq")) == 3
        assert len(registry.by_method("Cpx-Liq-P")) == 3


class TestFeTiOxides:
    """Spencer and Lindsley 1981, eqs. 17-19 (T and log fO2); no printed composition-to-T value exists."""

    # Table A-1 run 22 (Co-CoO, 980 C experiment): X_Usp 0.704, X_Ilm 0.930; recomputed with the
    # independent vault script spencer_lindsley_1981_checks.py (T 966 C, log fO2 -12.11)
    _RUN22 = pd.DataFrame({"mt_Xusp": [0.704], "ilm_Xilm": [0.930]})

    def test_run22_recomputed(self) -> None:
        r = fto.SpencerLindsley1981.temperature(self._RUN22)
        assert r["T_C"].iloc[0] == pytest.approx(966, abs=1.0)
        assert r["log_fO2"].iloc[0] == pytest.approx(-12.11, abs=0.01)
        assert bool(r["in_range"].iloc[0])

    def test_low_temperature_branch(self) -> None:
        # run 3 (650 C experiment) stays below 800 C: the Mt_ss Margules terms are kept
        d = pd.DataFrame({"mt_Xusp": [0.385], "ilm_Xilm": [0.953]})
        r = fto.SpencerLindsley1981.temperature(d)
        assert r["T_C"].iloc[0] < 800
        assert r["T_C"].iloc[0] == pytest.approx(
            672.47, abs=0.5
        )  # recomputed, vault script

    def test_out_of_range_flags(self) -> None:
        d = pd.DataFrame({"mt_Xusp": [0.704, 1.0], "ilm_Xilm": [0.930, 0.9]})
        r = fto.SpencerLindsley1981.temperature(d)
        assert bool(r["in_range"].iloc[0]) and not bool(r["in_range"].iloc[1])

    def test_compositions_projection(self) -> None:
        # Fe2TiO4 and FeTiO3 in wt% (FeO 143.69 + TiO2 79.87; FeO 71.85 + TiO2 79.87) -> both end-members
        mt = pd.DataFrame({"FeO": [143.69], "TiO2": [79.87]})
        ilm = pd.DataFrame({"FeO": [71.85], "TiO2": [79.87]})
        c = fto.compositions(mt, ilm)
        assert c["mt_Xusp"].iloc[0] == pytest.approx(1.0, abs=1e-3)
        assert c["ilm_Xilm"].iloc[0] == pytest.approx(1.0, abs=1e-3)
        # magnetite with no Ti is X_Usp = 0
        z = fto.compositions(pd.DataFrame({"FeO": [93.0], "TiO2": [0.0]}), ilm)
        assert z["mt_Xusp"].iloc[0] == pytest.approx(0.0, abs=1e-9)

    def test_length_mismatch_and_missing_columns(self) -> None:
        with pytest.raises(ValueError, match="one row per pair"):
            fto.compositions(
                pd.DataFrame({"FeO": [1.0, 2.0]}), pd.DataFrame({"FeO": [1.0]})
            )
        with pytest.raises(ValueError, match="lacks column"):
            fto.SpencerLindsley1981.temperature(pd.DataFrame({"mt_Xusp": [0.5]}))

    def test_andersen_lindsley_recomputed(self) -> None:
        # Table 2 runs 1, 8 and 13 (final compositions) by the independent vault script: 1011.9, 837.9, 978.4 C
        d = pd.DataFrame(
            {"mt_Xusp": [0.805, 0.21, 0.915], "ilm_Xilm": [0.96, 0.765, 0.985]}
        )
        r = fto.AndersenLindsley1988.temperature(d)
        assert r["T_C"].to_numpy() == pytest.approx([1011.94, 837.93, 978.35], abs=0.5)
        assert r["log_fO2"].isna().all()

    def test_no_pressure_term(self) -> None:
        with pytest.raises(ValueError, match="no pressure term"):
            fto.SpencerLindsley1981.temperature(self._RUN22, pressure_kbar=2.0)
        with pytest.raises(ValueError, match="no pressure term"):
            fto.SpencerLindsley1981.pressure(self._RUN22)

    def test_registered(self) -> None:
        assert registry.get("Mt-Ilm", "SpencerLindsley1981") is fto.SpencerLindsley1981
        assert registry.default("Mt-Ilm") is fto.SpencerLindsley1981
        assert (
            registry.get("Mt-Ilm", "AndersenLindsley1988") is fto.AndersenLindsley1988
        )


class TestRegistry:
    def test_all_calibrations_present(self) -> None:
        n = sum(
            len(m.CALIBRATIONS)
            for m in (
                zircon,
                quartz,
                rutile,
                gb,
                gc,
                ap,
                px,
                ab,
                fto,
                pl,
                tp,
                ol,
                fl,
                titanite,
                saturation,
                biotite,
                beattie,
                plagioclase_liquid,
                amphibole_liquid,
                solution_models,
                feldspar_ternary,
                go,
                gh_,
                gcrd,
                gbb,
                gms,
                wm,
                chm,
            )
        )
        assert len(registry) == n
        assert registry.methods == [
            "Ti-in-zircon",
            "Ti-in-quartz",
            "Zr-in-rutile",
            "Grt-Bt",
            "Grt-Cpx",
            "Amp-Pl",
            "Mt-Ilm",
            "Cpx-Liq-P",
            "Cpx-Liq",
            "Opx-Cpx",
            "Ca-in-Opx",
            "Na-Opx-Cpx",
            "Al-in-Opx",
            "Opx-Cpx-P",
            "Ol-Liq",
            "Opx-Liq",
            "Pl-Liq",
            "Pl-Liq-P",
            "Amp-T",
            "Amp-Liq",
            "Amp-Liq-P",
            "Grt-Hbl",
            "Ol-Sp",
            "Cc-Dol",
            "Sd-Ank",
            "Two-Feldspar",
            "GASP",
            "Afs-Liq",
            "Al-in-Hbl",
            "Zr-in-titanite",
            "Zrn-saturation",
            "Ap-saturation",
            "Ti-in-biotite",
            "Grt-Opx",
            "Grt-Opx-Pl-Qz",
            "Grt-Hbl-Pl-Qz",
            "Grt-Crd",
            "Grt-Bt-Pl-Qz",
            "Grt-Ms",
            "Grt-Ms-Pl-Qz",
            "Grt-Phe",
            "Si-in-Phe",
            "Grt-Ky-Phe-Qz",
            "Chl-Qz",
        ]

    def test_by_method_returns_every_calibration(self) -> None:
        assert [c.name for c in registry.by_method("ti-in-zircon")] == [
            "WatsonHarrison2005",
            "WatsonEtAl2006",
            "FerryWatson2007",
        ]
        assert len(registry.by_method("Zr-in-rutile")) == 7

    def test_get_and_errors(self) -> None:
        assert registry.get("Ti-in-quartz", "thomasetal2010") is quartz.ThomasEtAl2010
        with pytest.raises(ValueError, match="unknown method"):
            registry.by_method("Grt-Ol")
        with pytest.raises(ValueError, match="no calibration"):
            registry.get("Ti-in-zircon", "Nobody2000")

    def test_table(self) -> None:
        tab = registry.table()
        assert len(tab) == len(registry)
        assert {"method", "name", "t_range_c", "reference"} <= set(tab.columns)

    def test_every_method_has_a_documented_category(self) -> None:
        from petropandas.thermobaro._registry import CATEGORIES, CATEGORY_ORDER

        assert set(CATEGORIES) == set(registry.methods)
        assert set(CATEGORIES.values()) == set(CATEGORY_ORDER)
        assert registry.table()["category"].notna().all()

    def test_one_default_per_method(self) -> None:
        tab = registry.table()
        assert tab.groupby("method")["default"].sum().eq(1).all()
        assert registry.default("Ti-in-zircon") is zircon.FerryWatson2007
        assert registry.default("ti-in-quartz") is quartz.WarkWatson2006
        assert registry.default("Zr-in-rutile") is rutile.FerryWatson2007
        assert registry.default("Grt-Bt") is gb.FerrySpear1978
        assert registry.default("Grt-Cpx") is gc.EllisGreen1979
        assert registry.default("Amp-Pl") is ap.HollandBlundy1994A
        assert registry.default("Opx-Cpx") is px.BreyKohler1990
        assert registry.default("Al-in-Opx") is px.BreyKohler1990AlInOpx
        assert registry.default("Al-in-Hbl") is ab.Schmidt1992
        for m in registry.methods:
            assert registry.default(m) in registry.by_method(m)

    def test_same_name_in_two_methods_is_allowed(self) -> None:
        assert zircon.FerryWatson2007 is not rutile.FerryWatson2007
        assert registry.get("Ti-in-zircon", "FerryWatson2007").method == "Ti-in-zircon"
        assert registry.get("Zr-in-rutile", "FerryWatson2007").method == "Zr-in-rutile"


# ---------------------------------------------------------------------------
# Benchmark datasets
# ---------------------------------------------------------------------------


class TestBenchmarks:
    @pytest.fixture(scope="class")
    @staticmethod
    def result() -> pd.DataFrame:
        return tb.benchmark()

    def test_every_case_passes(self, result: pd.DataFrame) -> None:
        bad = result.loc[
            ~result["passed"], ["case_id", "calibration", "expected_T_C", "T_C"]
        ]
        assert bad.empty, bad.to_string()

    def test_every_calibration_is_covered(self, result: pd.DataFrame) -> None:
        covered = set(zip(result["method"], result["calibration"], strict=True))
        wanted = {(c.method, c.name) for c in registry}
        assert wanted <= covered, sorted(wanted - covered)

    def test_dataset_integrity(self) -> None:
        d = data.thermobaro_benchmarks
        assert d["case_id"].is_unique
        assert set(d["kind"]) == {"printed", "secondary", "recomputed"}
        is_p = d["expected_P_kbar"].notna()
        assert (d["expected_T_C"].notna() != is_p).all()  # one expected value per case
        assert (d.loc[~is_p, "tol_C"] > 0).all()
        assert (d.loc[is_p, "tol_kbar"] > 0).all()
        assert d["source"].notna().all()
        assert set(d["method"]) <= set(registry.methods)
        grt_bt = d[d["method"] == "Grt-Bt"]
        assert grt_bt[[*gb.GRT_COLUMNS, *gb.BT_COLUMNS]].notna().all().all()
        assert grt_bt["pressure_kbar"].notna().all()
        grt_cpx = d[d["method"] == "Grt-Cpx"]
        assert grt_cpx[[*gc.GRT_COLUMNS, *gc.CPX_COLUMNS]].notna().all().all()
        assert grt_cpx["pressure_kbar"].notna().all()
        amp_pl = d[d["method"] == "Amp-Pl"]
        assert amp_pl[[*ap.AMP_COLUMNS, *ap.PLAG_COLUMNS]].notna().all().all()

    def test_selection_and_own_cases(self) -> None:
        z = tb.benchmark(method="Ti-in-zircon", kind="printed")
        assert set(z["method"]) == {"Ti-in-zircon"}
        assert set(z["kind"]) == {"printed"}
        mine = data.thermobaro_benchmarks.iloc[:2].copy()
        mine["expected_T_C"] += 100.0
        assert not tb.benchmark(cases=mine)["passed"].any()

    def test_source_tables(self) -> None:
        hs = data.hodges_spear1982
        assert list(hs["sample"]) == [
            "78B",
            "80D",
            "90A",
            "92D",
            "145E",
            "146B",
            "146D",
        ]
        assert hs.loc[0, "T_W0"] == 477
        fs = data.ferry_spear1978
        assert len(fs) == 12
        assert fs["T_exp_C"].min() == 550
        # Table 2A reproduces the printed eq. 1 line within the scatter of the experiments
        t_line = 2109.0 / (0.782 - fs["ln_K"]) - 273.15
        assert (t_line - fs["T_exp_C"]).abs().max() < 40.0


# ---------------------------------------------------------------------------
# Wood and Banno (1973) and Wells (1977): enstatite activity, two-pyroxene thermometers, Grt-Opx barometer
# ---------------------------------------------------------------------------


class TestWoodBannoWells:
    """Activities and X_Fe printed in the tables; the analyses behind them are not printed."""

    @staticmethod
    def _act(a_cpx: float, a_opx: float, x_fe: float) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "opx_Fe": [x_fe],
                "opx_Mg": [1.0 - x_fe],
                "opx_aEn": [a_opx],
                "cpx_aEn": [a_cpx],
            }
        )

    def test_wood_banno_table_3_and_4(self) -> None:
        # Table 3 (p. 120): X_Fe 0.147, a_cpx 0.265, a_opx 0.547 -> 1330; Table 4 (p. 121) 0.098, 0.04, 0.698 -> 975
        for args, printed in (
            ((0.265, 0.547, 0.147), 1330.0),
            ((0.04, 0.698, 0.098), 975.0),
        ):
            t = px.WoodBanno1973.temperature(self._act(*args))["T_C"].iloc[0]
            assert t == pytest.approx(printed, abs=1.0)

    def test_wells_table_1_and_2(self) -> None:
        # Table 1 (p. 132): 0.0434, 0.0929, 0.68 -> 998; Table 2 (p. 136) uses the same eq. 5
        t = px.Wells1977.temperature(self._act(0.0434, 0.0929, 0.68))["T_C"].iloc[0]
        assert t == pytest.approx(998.0, abs=2.0)

    def test_no_pressure_term_and_missing_column(self) -> None:
        d = self._act(0.265, 0.547, 0.147)
        with pytest.raises(ValueError, match="no pressure term"):
            px.WoodBanno1973.temperature(d, pressure_kbar=10.0)
        with pytest.raises(TypeError, match="no option"):
            px.Wells1977.temperature(d, foo=1)
        with pytest.raises(ValueError, match="by role"):
            px.Wells1977.temperature(d.drop(columns="cpx_aEn"))

    def test_range_flag(self) -> None:
        hot = self._act(0.5, 0.2, 0.1)  # ln K large and positive
        with pytest.warns(UserWarning, match="outside the calibrated range"):
            r = px.WoodBanno1973.temperature(hot)
        assert not r["in_range"].iloc[0]

    def test_enstatite_activity_from_oxides(self) -> None:
        # pure enstatite Mg2Si2O6: both sites full of Mg, activity 1; Fe-bearing: (Mg#)^2
        en = {"SiO2": 59.85, "MgO": 40.15}
        fs = {"SiO2": 59.85, "MgO": 20.0, "FeO": 20.15}
        c = px.compositions(pd.DataFrame([en, fs]), pd.DataFrame([en, fs]))
        assert c["opx_aEn"].iloc[0] == pytest.approx(1.0, abs=2e-3)
        mg_number = c["opx_Mg"].iloc[1] / (c["opx_Mg"].iloc[1] + c["opx_Fe"].iloc[1])
        assert c["opx_aEn"].iloc[1] == pytest.approx(mg_number**2, rel=1e-6)

    def test_activity_removes_blocking_cations(self) -> None:
        c = px.compositions(pd.DataFrame([_BK_OPX]), pd.DataFrame([_BK_CPX]))
        o, k = c.iloc[0], c.iloc[0]
        al_vi = o["opx_Al"] - o["opx_AlIV"]
        m = o["opx_Mg"] / (o["opx_Mg"] + o["opx_Fe"])
        expect = (
            (1 - al_vi - o["opx_Cr"] - o["opx_Ti"])
            * (1 - o["opx_Ca"] - o["opx_Na"] - o["opx_Mn"])
            * m**2
        )
        assert o["opx_aEn"] == pytest.approx(expect, rel=1e-9)
        assert (
            0.0 < k["cpx_aEn"] < o["opx_aEn"]
        )  # diopside-rich cpx has far less enstatite

    @staticmethod
    def _table2() -> pd.DataFrame:
        # Table 2 (p. 116) rows rebuilt as formula units: X_Mg(opx) printed as Mg/2, no Ca, Na, Mn, Cr, Ti, Fe3+
        rows = [(1300, 0.73, 0.84, 0.055), (1350, 0.67, 0.8, 0.115), (1400, 0.687, 0.83, 0.115), (1300, 0.687, 0.84, 0.046), (1200, 0.84, 0.93, 0.09), (1200, 0.85, 0.93, 0.073)]  # fmt: skip
        recs = [
            {
                "opx_Ca": 0.0, "opx_Na": 0.0, "opx_Mn": 0.0, "opx_Cr": 0.0, "opx_Ti": 0.0, "opx_Fe3": 0.0,
                "opx_Mg": 2 * xo, "opx_Fe": (1 - xal) + 1 - 2 * xo, "opx_Al": 2 * xal, "opx_AlIV": xal,
                "grt_Ca": 0.0, "grt_Fe": 1 - xg, "grt_Mg": xg, "grt_Mn": 0.0, "T": t,
            }
            for t, xg, xo, xal in rows
        ]  # fmt: skip
        return pd.DataFrame(recs)

    def test_grt_opx_barometer(self) -> None:
        # Pm computed with the paper's own Fe-Mg exchange model (dG = 7000 - 2.4 T) by an independent root finder
        # in the vault script wood_banno_1973_checks.py; the printed Pm (41.2, 27.8, 28.7, 41.3, 29.6, 33.6)
        # use site fractions read from Fig. 2 and lie 0.1 to 1.0 kb higher
        d = self._table2()
        p = px.WoodBanno1973GrtOpx.pressure(d, temperature_c="T")["P_kbar"]
        assert p.round(1).tolist() == pytest.approx(
            [40.9, 27.1, 27.7, 41.2, 29.4, 33.6], abs=0.06
        )
        printed = [41.2, 27.8, 28.7, 41.3, 29.6, 33.6]
        assert (p - printed).abs().max() < 1.1
        oct_ = px.WoodBanno1973GrtOpx.pressure(
            d, temperature_c="T", al_m1="octahedral"
        )["P_kbar"]
        assert oct_.to_numpy() == pytest.approx(
            p.to_numpy()
        )  # Al(VI) = Al(IV) in these rows

    def test_grt_opx_barometer_errors(self) -> None:
        d = self._table2()
        with pytest.raises(ValueError, match="solves for pressure"):
            px.WoodBanno1973GrtOpx.temperature(d)
        with pytest.raises(ValueError, match="needs temperature_c"):
            px.WoodBanno1973GrtOpx.pressure(d)
        with pytest.raises(ValueError, match="al_m1"):
            px.WoodBanno1973GrtOpx.pressure(d, temperature_c=1300.0, al_m1="total")
        with pytest.raises(ValueError, match="by role"):
            px.WoodBanno1973GrtOpx.pressure(
                d.drop(columns="opx_AlIV"), temperature_c=1300.0
            )

    def test_registered_without_a_new_default(self) -> None:
        names = {c.name for c in registry.by_method("Opx-Cpx")}
        assert {"WoodBanno1973", "Wells1977", "BreyKohler1990"} <= names
        assert "WoodBanno1973GrtOpx" in {
            c.name for c in registry.by_method("Al-in-Opx")
        }
        assert registry.default("Opx-Cpx") is px.BreyKohler1990
        assert registry.default("Al-in-Opx") is px.BreyKohler1990AlInOpx


class TestTwoPyroxene:
    """Putirka (2008) eqs. 36-39 on the Table 5 pair (Fodor and Galar 1997, sample C2, p. 102)."""

    OXIDES = (
        "SiO2",
        "TiO2",
        "Al2O3",
        "FeO",
        "MnO",
        "MgO",
        "CaO",
        "Na2O",
        "K2O",
        "Cr2O3",
    )
    CPX = (52.3, 0.7, 3, 5.1, 0.11, 16.6, 21.5, 0.33, 0, 0.58)
    OPX = (55, 0.34, 1.5, 11.3, 0.24, 30.7, 0.9, 0.01, 0, 0.19)

    @classmethod
    def table(cls) -> pd.DataFrame:
        return tp.compositions(
            pd.DataFrame([cls.OPX], columns=cls.OXIDES),
            pd.DataFrame([cls.CPX], columns=cls.OXIDES),
        )

    def test_components_of_tables_2_and_3(self) -> None:
        t = tp._terms(self.table())
        # printed in Table 5 (clinopyroxene: EnFs, DiHd; orthopyroxene: Fm2Si2O6, X_En, a_En; a_Di)
        assert t["ensfs"][0] == pytest.approx(0.1399, abs=1.5e-4)
        assert t["dihd"][0] == pytest.approx(0.7809, abs=1.5e-4)
        assert t["fm2si2o6"][0] == pytest.approx(0.9576, abs=1e-4)
        assert t["x_en"][0] == pytest.approx(0.7908, abs=1e-4)
        assert t["x_di"][0] == pytest.approx(0.0281, abs=1e-4)
        assert t["a_en"][0] == pytest.approx(0.6451, abs=1e-4)
        assert t["a_di"][0] == pytest.approx(0.6050, abs=1e-4)

    def test_eq38_and_eq37_at_that_pressure(self) -> None:
        d = self.table()
        p = tp.Putirka2008Eq38.pressure(d)["P_kbar"].iloc[0]
        assert p == pytest.approx(2.2, abs=0.05)  # printed 2.2 kbar
        t = tp.Putirka2008Eq37.temperature(d, pressure_kbar=p)["T_C"].iloc[0]
        assert t == pytest.approx(964, abs=1)  # printed 964

    def test_eq39_with_eq36_solved_together(self) -> None:
        r = tp.putirka_two_px_pt(self.table())
        assert bool(r["converged"].iloc[0])
        assert r["P_kbar"].iloc[0] == pytest.approx(3.4, abs=0.05)  # printed 3.4 kbar
        assert r["T_C"].iloc[0] == pytest.approx(985, abs=1)  # printed 985
        at = tp.Putirka2008Eq36.temperature(self.table(), pressure_kbar=3.4)["T_C"]
        assert at.iloc[0] == pytest.approx(985, abs=1)

    def test_errors(self) -> None:
        d = self.table()
        with pytest.raises(ValueError, match="needs pressure_kbar"):
            tp.Putirka2008Eq36.temperature(d)
        with pytest.raises(ValueError, match="solves for pressure"):
            tp.Putirka2008Eq39.temperature(d, pressure_kbar=1.0)
        with pytest.raises(ValueError, match="solves for temperature"):
            tp.Putirka2008Eq36.pressure(d, temperature_c=900.0)
        with pytest.raises(ValueError, match="needs temperature_c"):
            tp.Putirka2008Eq39.pressure(d)
        with pytest.raises(ValueError, match="does not depend on temperature"):
            tp.Putirka2008Eq38.pressure(d, temperature_c=900.0)
        with pytest.raises(ValueError, match="lacks column"):
            tp.Putirka2008Eq38.pressure(d.drop(columns="opx_Na"))
        with pytest.raises(ValueError, match="one row per pair"):
            tp.compositions(
                pd.DataFrame([self.OPX], columns=self.OXIDES),
                pd.DataFrame([self.CPX, self.CPX], columns=self.OXIDES),
            )

    def test_registry(self) -> None:
        names = {c.name for c in registry.by_method("Opx-Cpx")}
        assert {"Putirka2008Eq36", "Putirka2008Eq37"} <= names
        assert registry.default("Opx-Cpx").name == "BreyKohler1990"  # unchanged
        assert {c.name for c in registry.by_method("Opx-Cpx-P")} == {
            "Putirka2008Eq38",
            "Putirka2008Eq39",
        }
        assert registry.default("Opx-Cpx-P").name == "Putirka2008Eq39"


class TestOlivineAndFeldsparLiquid:
    """Putirka (2008) eqs. 13, 14 (Table 6) and 23, 24a, 24b, 26 (Table 7)."""

    @staticmethod
    def _glasses() -> pd.DataFrame:
        # Table 6 parental liquids, wt% as printed (MORB, Hawaii), H2O 0.11 and 0.65 wt%
        return pd.DataFrame(
            {"MgO": [13.2, 21.4], "FeO": [8.0, 11.6], "Na2O": [2.3, 1.4], "K2O": [0.0, 0.2], "H2O": [0.11, 0.65]}
        )  # fmt: skip

    def test_olivine_liquid_table6(self) -> None:
        g = self._glasses()
        t13 = ol.Putirka2008Eq13.temperature(g)["T_C"]
        t14 = ol.Putirka2008Eq14.temperature(g, h2o="H2O")["T_C"]
        assert t13.round(0).tolist() == [1342.0, 1557.0]  # printed 1342, 1557
        assert t14.round(0).tolist() == [1343.0, 1575.0]  # printed 1343, 1575

    def test_olivine_liquid_errors(self) -> None:
        g = self._glasses()
        with pytest.raises(ValueError, match="no pressure term"):
            ol.Putirka2008Eq13.temperature(g, pressure_kbar=1.0)
        with pytest.raises(ValueError, match="lacks column"):
            ol.Putirka2008Eq14.temperature(g.drop(columns="FeO"))
        with pytest.raises(TypeError, match="unknown option"):
            ol.Putirka2008Eq13.temperature(g, foo=1)

    def test_siderite_ankerite_from_analyses(self):
        from petropandas.thermobaro import solution_models as sm

        sd = pd.DataFrame([{"FeO": 45.0, "MgO": 10.0, "CaO": 1.0}])
        ank = pd.DataFrame([{"FeO": 12.0, "MgO": 12.0, "CaO": 29.0}])
        r = sm.AnovitzEssene1987SdAnk.temperature(sd=sd, ank=ank)
        k_d = (12.0 / 12.0) / (45.0 / 10.0)
        assert r["T_C"].iloc[0] == pytest.approx((k_d + 0.691) / 0.00176 - 273.15)
        table = tb.run({"Siderite": sd, "Ankerite": ank})
        assert table["method"].tolist() == ["Sd-Ank"]

    @pytest.mark.parametrize(
        "change",
        [{"MgO": 45.0}, {"SiO2": 25.0}, {"Na2O": 12.0, "K2O": 5.0}],
    )
    def test_olivine_liquid_range(self, change):
        from petropandas.thermobaro import olivine_liquid as ol

        liq = {"SiO2": 50.0, "MgO": 8.0, "FeO": 9.0, "Na2O": 2.5, "K2O": 0.5}
        assert ol.Putirka2008Eq13.temperature(pd.DataFrame([liq]))["in_range"].all()
        with pytest.warns(UserWarning, match="outside the calibrated range"):
            r = ol.Putirka2008Eq13.temperature(pd.DataFrame([liq | change]))
        assert not r["in_range"].any()

    @staticmethod
    def _toba() -> pd.DataFrame:
        # Table 7, Toba R301: liquid wt% (4.0 wt% H2O added outside the cation fractions), plagioclase and alkali feldspar
        liq = pd.DataFrame(
            [{"SiO2": 73.78, "TiO2": 0.08, "Al2O3": 12.56, "FeO": 1.0, "MnO": 0.04, "MgO": 0.02, "CaO": 0.89, "Na2O": 3.01, "K2O": 4.47}]
        )  # fmt: skip
        d = tb.pyroxene_liquid.liquid_compositions(liq)
        d["pl_An"], d["pl_Ab"], d["afs_Ab"] = 0.372, 0.586, 0.276
        return d

    def test_feldspar_liquid_table7(self) -> None:
        # the paper prints no pressure; 1 kbar reproduces each model (0.8 to 1.4 kbar does): vault script putirka_2008_checks.py
        d = self._toba()
        res = {
            c.name: c.temperature(d, pressure_kbar=1.0, h2o=4.0)["T_C"].iloc[0]
            for c in (fl.Putirka2008Eq23, fl.Putirka2008Eq24a, fl.Putirka2008Eq24b, fl.Putirka2008Eq26)
        }  # fmt: skip
        assert res["Putirka2008Eq23"] == pytest.approx(846, abs=1)  # printed 846
        assert res["Putirka2008Eq24a"] == pytest.approx(815, abs=1)  # printed 815
        assert res["Putirka2008Eq24b"] == pytest.approx(794, abs=1)  # printed 794
        assert res["Putirka2008Eq26"] == pytest.approx(843, abs=1)  # printed 843

    def test_feldspar_liquid_errors_and_range(self) -> None:
        d = self._toba()
        with pytest.raises(ValueError, match="needs pressure_kbar"):
            fl.Putirka2008Eq23.temperature(d)
        with pytest.raises(ValueError, match="lacks column"):
            fl.Putirka2008Eq23.temperature(d.drop(columns="pl_An"), pressure_kbar=1.0)
        # equation 24b is calibrated below 1050 C: a pressure of 100 kbar pushes it out
        with pytest.warns(UserWarning, match="outside the calibrated range"):
            r = fl.Putirka2008Eq24b.temperature(d, pressure_kbar=100.0)
        assert r["T_C"].iloc[0] > 1050.0
        assert not bool(r["in_range"].iloc[0])

    def test_registry(self) -> None:
        assert registry.default("Ol-Liq").name == "Putirka2008Eq14"
        assert {c.name for c in registry.by_method("Pl-Liq")} == {
            "Putirka2008Eq23",
            "Putirka2008Eq24a",
            "Putirka2008Eq26",
            "Putirka2005B",
            "Putirka2005D",
        }
        assert registry.default("Afs-Liq").name == "Putirka2008Eq24b"


class TestPyroxeneSites:
    """M1 and M2 site fractions of Opx and Cpx for the thermobarometers (roadmap R57)."""

    @staticmethod
    def _opx() -> pd.DataFrame:
        return data.minerals.oxides.select("Orthopyroxene", on="Mineral").iloc[:3]

    @staticmethod
    def _cpx() -> pd.DataFrame:
        return data.minerals.oxides.select("Clinopyroxene", on="Mineral").iloc[:3]

    @staticmethod
    def _mgn(s: pd.DataFrame, site: str) -> np.ndarray:
        mg, fe = s[(site, "Mg{2+}")].to_numpy(), s[(site, "Fe{2+}")].to_numpy()
        return mg / (mg + fe)

    def test_random_gives_one_mg_number_and_keeps_totals(self) -> None:
        o = self._opx()
        s = ps.site_fractions(o, "Opx", fe3="none")
        np.testing.assert_allclose(self._mgn(s, "M1"), self._mgn(s, "M2"), rtol=1e-12)
        c = o.cations(n_oxygens=6)
        mg = s[("M1", "Mg{2+}")] + s[("M2", "Mg{2+}")]
        fe = s[("M1", "Fe{2+}")] + s[("M2", "Fe{2+}")]
        # Mg# of the analysis is kept; the sites are filled to the room the other cations leave
        np.testing.assert_allclose(
            mg / (mg + fe),
            c["Mg{2+}"] / (c["Mg{2+}"] + c["Fe{2+}"] + c["Fe{3+}"]),
            rtol=1e-12,
        )
        assert (s[("T", "Si{4+}")] + s[("T", "Al{3+}")]).round(6).tolist() == [2.0] * 3

    def test_enstatite_activity_is_the_wood_banno_two_site_product(self) -> None:
        # eqs. 24-25: Ca, Na, Mn block M2; Al(VI), Cr, Ti block M1 (Fe3+ zero here); Fe2+ and Mg random
        o = self._opx()
        c = o.cations(n_oxygens=6)
        al_iv = 2.0 - c["Si{4+}"]
        pool1 = 1.0 - (c["Al{3+}"] - al_iv) - c["Cr{3+}"] - c["Ti{4+}"]
        pool2 = 1.0 - c["Ca{2+}"] - c["Na{+}"] - c["Mn{2+}"]
        m = c["Mg{2+}"] / (c["Mg{2+}"] + c["Fe{2+}"] + c["Fe{3+}"])
        got = ps.enstatite_activity(ps.site_fractions(o, "Opx", fe3="none"))
        np.testing.assert_allclose(got, pool1 * pool2 * m**2, rtol=1e-12)

    def test_ordered_is_the_priority_filling_of_the_mineral(self) -> None:
        # Mineral.site_allocations (Droop split, site-filtered apfu) puts Mg on M1 first: 0.962 Mg on M1, 0.421 Fe on M2
        s = ps.site_fractions(self._opx(), "Opx", fe3="droop", mg_fe="ordered")
        assert s[("M1", "Mg{2+}")].iloc[0] == pytest.approx(0.962, abs=0.01)
        assert s[("M2", "Fe{2+}")].iloc[0] == pytest.approx(0.421, abs=0.01)

    def test_exchange_equals_random_when_dg_is_zero_and_orders_iron_on_m2(self) -> None:
        o = self._opx()
        t_zero = 7000.0 / 2.4 - 273.15  # dG = 7000 - 2.4 T = 0
        rnd = ps.site_fractions(o, "Opx", mg_fe="random")
        zero = ps.site_fractions(o, "Opx", mg_fe="exchange", temperature_c=t_zero)
        np.testing.assert_allclose(
            zero[("M1", "Mg{2+}")], rnd[("M1", "Mg{2+}")], rtol=1e-9
        )
        low = ps.site_fractions(o, "Opx", mg_fe="exchange", temperature_c=900.0)
        assert (self._mgn(low, "M1") > self._mgn(low, "M2")).all()  # Fe prefers M2
        tot = low[("M1", "Mg{2+}")] + low[("M2", "Mg{2+}")]
        np.testing.assert_allclose(
            tot, rnd[("M1", "Mg{2+}")] + rnd[("M2", "Mg{2+}")], rtol=1e-9
        )
        # a Series of temperatures, one per row
        both = ps.site_fractions(
            o, "Opx", mg_fe="exchange", temperature_c=[900.0, 900.0, 900.0]
        )
        np.testing.assert_allclose(both.to_numpy(), low.to_numpy())

    def test_clinopyroxene_blocks_and_vacancies(self) -> None:
        s = ps.site_fractions(self._cpx(), "Cpx", fe3="droop")
        assert s[("T", "Si{4+}")].iloc[0] == pytest.approx(2.0)
        assert s[("M2", "Ca{2+}")].iloc[0] > 0.5  # Ca and Na fill M2 of the omphacite
        assert abs(s[("M2", "_vacancy")].iloc[0]) < 0.05

    def test_errors(self) -> None:
        o = self._opx()
        with pytest.raises(ValueError, match="needs temperature_c"):
            ps.site_fractions(o, "Opx", mg_fe="exchange")
        with pytest.raises(ValueError, match="not defined for Cpx"):
            ps.site_fractions(self._cpx(), "Cpx", mg_fe="exchange", temperature_c=900.0)
        with pytest.raises(ValueError, match="mg_fe must be"):
            ps.site_fractions(o, "Opx", mg_fe="x")
        with pytest.raises(ValueError, match="fe3 must be"):
            ps.site_fractions(o, "Opx", fe3="x")
        with pytest.raises(ValueError, match="mineral must be"):
            ps.site_fractions(o, "Grt")


@pytest.mark.parametrize(
    "module",
    [gb, gc, ap, fto, px, tp, pl],
)
def test_compositions_is_deprecated(module):
    with (
        pytest.warns(DeprecationWarning, match=r"compositions\(\) is deprecated"),
        pytest.raises(TypeError),
    ):
        module.compositions()
