"""Tests for the CIPW norm (``df.bulk.cipw``) and its helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import petropandas  # noqa: F401 — triggers accessor registration
from petropandas import ima
from petropandas._cipw import (
    MINERALS,
    NON_IMA,
    lemaitre_fe_ratio,
    middlemost_fe_ratio,
    partition_iron,
)
from petropandas.data import (
    cipw_almishwat2015,
    cipw_almishwat2015_fe,
    cipw_pruseth2009,
)

OXIDES = [
    "SiO2",
    "TiO2",
    "Al2O3",
    "Fe2O3",
    "FeO",
    "MnO",
    "MgO",
    "CaO",
    "Na2O",
    "K2O",
    "P2O5",
]
FREE = (
    "Free_CO2",
    "Free_SO3",
    "Free_P2O5",
    "Free_F",
    "Free_Cl",
    "Free_S",
    "Free_Cr2O3",
)


def _norm_cols(df: pd.DataFrame, prefix: str = "norm_") -> pd.DataFrame:
    out = df.filter(like=prefix)
    out.columns = [c[len(prefix) :] for c in out.columns]
    return out


@pytest.fixture(scope="module")
def pruseth() -> pd.DataFrame:
    return cipw_pruseth2009


# ---------------------------------------------------------------------------
# Published results
# ---------------------------------------------------------------------------


class TestPublishedNorms:
    def test_sinclas_comparison(self, pruseth: pd.DataFrame) -> None:
        """Pruseth (2009) section 5: the norm of a basic rock agrees with SINCLAS."""
        row = pruseth.iloc[[2]]
        norm = row[OXIDES].bulk.cipw(fe_adjust="none", group=True)
        ref = _norm_cols(row).iloc[0]
        for mineral, cipw_name in (("Or", "Or"), ("Ab", "Ab"), ("An", "An"), ("Cpx", "Di"),
                                   ("Opx", "Hy"), ("Ol", "Ol"), ("Mag", "Mag"), ("Ilm", "Ilm"),
                                   ("Ap", "Ap")):  # fmt: skip
            assert norm[mineral].iloc[0] == pytest.approx(ref[cipw_name], abs=0.01), (
                mineral
            )

    def test_ferropicrite_iron_as_analysed(self, pruseth: pd.DataFrame) -> None:
        """Pruseth's first example is not recast to 100 and has no F: scale, apart from apatite."""
        row = pruseth.iloc[[0]]
        norm = row[OXIDES].bulk.cipw(fe_adjust="none", normalize=False)
        ref = _norm_cols(row).iloc[0]
        for mineral in ("Crn", "An", "Ilm", "Lrn", "Kls"):
            assert norm[mineral].iloc[0] == pytest.approx(ref[mineral], abs=0.005), (
                mineral
            )
        assert (norm["Fo"] + norm["Fa"]).iloc[0] == pytest.approx(ref["Ol"], abs=0.005)
        # Pruseth always takes 3CaO.P2O5.(1/3)CaF2 (MW 336.2), Verma et al. the CaO form (328.9)
        assert norm["Ap"].iloc[0] == pytest.approx(ref["Ap"] * 328.87 / 336.2, rel=2e-3)

    def test_ferropicrite_le_maitre(self, pruseth: pd.DataFrame) -> None:
        row = pruseth.iloc[[0]]
        norm = row[OXIDES].bulk.cipw(fe_adjust="lemaitre", rock="volcanic", group=True)
        ref = _norm_cols(pruseth.iloc[[1]]).iloc[0]
        for mineral, name in (("Crn", "Crn"), ("Or", "Or"), ("An", "An"), ("Opx", "Hy"),
                              ("Ol", "Ol"), ("Mag", "Mag"), ("Ilm", "Ilm")):  # fmt: skip
            assert norm[mineral].iloc[0] == pytest.approx(ref[name], abs=0.01), mineral

    def test_cipwfull_unadjusted_rows(self) -> None:
        """CIPWFULL norms agree where both iron oxides are measured (it adjusts the others)."""
        df = cipw_almishwat2015
        df = df[(df.Fe_ratio_CIPWFULL == 0) & (df.Sample != "ORENDITE")]
        ref = _norm_cols(df)
        ref = ref[
            (ref.drop(columns="Total") >= 0).all(axis=1)
        ]  # CIPWFULL prints negative norms
        norm = df.loc[ref.index].bulk.cipw(
            fe_adjust="none", normalize=False, group=True
        )
        assert len(ref) > 60
        for mineral in ("Qz", "Or", "Ab", "An", "Nph", "Lct", "Crn", "Wo", "Mag", "Hem",
                        "Ilm", "Flr", "Cal", "Py"):  # fmt: skip
            have = norm.get(mineral, 0.0)
            assert np.abs(have - ref[mineral]).max() < 0.1, mineral
        assert np.abs(norm["Cpx"] - ref["Di"]).max() < 0.1
        assert np.abs(norm["Opx"] - ref["Hy"]).max() < 0.1
        assert np.abs(norm["Ol"] - ref["Ol"]).max() < 0.1

    def test_fe_treatments_keep_total(self) -> None:
        """Measured, all-Fe2O3 and all-FeO recalculations of one analysis are the same rock."""
        df = cipw_almishwat2015_fe
        for sample, g in df.groupby("Sample"):
            row = g.iloc[[0]]
            for fe in ("none", "middlemost", "lemaitre"):
                norm = row[OXIDES].bulk.cipw(fe_adjust=fe, details=True)
                assert abs(norm["Closure"].iloc[0]) < 1e-9, (sample, fe)


# ---------------------------------------------------------------------------
# Mass balance and properties
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fe", ["auto", "none", "middlemost", "lemaitre"])
@pytest.mark.parametrize(
    "data", [cipw_almishwat2015, cipw_pruseth2009], ids=["almishwat", "pruseth"]
)
def test_mass_balance_and_signs(data: pd.DataFrame, fe: str) -> None:
    norm = data.bulk.cipw(fe_adjust=fe, details=True)
    assert len(norm) == len(data)
    assert norm.index.equals(data.index)
    assert norm["Closure"].abs().max() < 1e-8
    minerals = norm[
        [c for c in norm.columns if c in MINERALS or c in ("Cpx", "Opx", "Ol")]
    ]
    assert (minerals >= 0).all().all()
    assert norm["Total"].notna().all()
    free = norm[[c for c in FREE if c in norm]].sum(axis=1)
    assert (norm["Total"] + free + norm["Free_O"] - norm["DefSiO2"]).sub(
        norm["Sum_adj"]
    ).abs().max() < 1e-8


def test_normalised_total_is_100_without_free_components() -> None:
    df = cipw_pruseth2009.iloc[[2]][OXIDES]
    norm = df.bulk.cipw(fe_adjust="none")
    assert norm["Total"].iloc[0] == pytest.approx(100.0, abs=1e-9)


def test_silica_exclusions() -> None:
    norm = cipw_almishwat2015.bulk.cipw(fe_adjust="auto").fillna(0)
    assert not ((norm["Qz"] > 0) & (norm.get("Nph", 0) > 0)).any()
    assert not (
        (norm["Qz"] > 0) & (norm.filter(regex="^(Fo|Fa|Ol)$").sum(axis=1) > 0)
    ).any()
    assert not (
        (norm.get("Nph", 0) > 0) & (norm.filter(regex="^(En|Fs)$").sum(axis=1) > 0)
    ).any()


def test_rows_are_independent(pruseth: pd.DataFrame) -> None:
    df = cipw_almishwat2015.iloc[:40]
    whole = df.bulk.cipw()
    shuffled = df.sample(frac=1, random_state=3).bulk.cipw().loc[df.index]
    pd.testing.assert_frame_equal(whole, shuffled, check_like=True)
    one = df.iloc[[7]].bulk.cipw()
    for c in one.columns:
        assert (
            one[c].iloc[0] == pytest.approx(whole[c].iloc[7], abs=1e-9)
            or c not in whole
        )


def test_input_is_not_modified() -> None:
    df = cipw_almishwat2015.copy()
    before = df.copy(deep=True)
    df.bulk.cipw(fe_adjust="middlemost", details=True)
    pd.testing.assert_frame_equal(df, before)
    assert df.attrs == before.attrs


def test_every_mineral_has_an_ima_symbol() -> None:
    for mineral in (*MINERALS, "Cpx", "Opx", "Ol"):
        if mineral in NON_IMA:
            continue
        assert ima.name(mineral), mineral
    assert set(NON_IMA) == {"Ns", "Ks"}


def test_attrs_and_units(pruseth: pd.DataFrame) -> None:
    norm = pruseth[OXIDES].bulk.cipw()
    assert norm.attrs["petro_units"] == "wt%"
    assert norm.attrs["petro_non_ima"] == ["Ns", "Ks"]


# ---------------------------------------------------------------------------
# Iron
# ---------------------------------------------------------------------------


class TestIron:
    def test_partition_conserves_iron(self) -> None:
        fe2o3, feo = np.array([1.5, 0.0, 3.0]), np.array([8.0, 10.0, 0.0])
        total = fe2o3 + feo * 1.111348
        for ratio in (0.15, 0.5, 1.0):
            new3, new2 = partition_iron(fe2o3, feo, np.full(3, ratio))
            assert (new3 + new2 * 1.111348) == pytest.approx(total, rel=1e-5)
            assert new3 / new2 == pytest.approx(np.full(3, ratio), rel=1e-9)

    def test_nan_ratio_leaves_row_alone(self) -> None:
        new3, new2 = partition_iron(
            np.array([2.0]), np.array([5.0]), np.array([np.nan])
        )
        assert (new3[0], new2[0]) == (2.0, 5.0)

    @pytest.mark.parametrize(
        ("sio2", "alk", "ratio"),
        [
            (49.0, 2.5, 0.2),  # basalt
            (70.0, 8.0, 0.5),  # rhyolite
            (60.0, 4.0, 0.35),  # andesite
            (65.0, 5.0, 0.4),  # dacite
            (43.0, 1.0, 0.15),  # picrobasalt
            (
                45.0,
                5.0,
                0.2,
            ),  # vertex of several fields: the last of the R code (basalt) wins
            (52.0, 5.0, 0.2),  # likewise
            (35.0, 20.0, 0.4),  # foidite
        ],
    )
    def test_middlemost_fields(self, sio2: float, alk: float, ratio: float) -> None:
        assert middlemost_fe_ratio(np.array([sio2]), np.array([alk]))[0] == ratio

    def test_middlemost_outside_is_nan(self) -> None:
        assert np.isnan(middlemost_fe_ratio(np.array([101.0]), np.array([1.0]))[0])

    def test_le_maitre(self) -> None:
        # Pruseth (2009): FeO/(FeO+Fe2O3) of the partitioned pair is 0.93 - 0.0042 SiO2 - 0.022 alk
        r = lemaitre_fe_ratio(np.array([50.0]), np.array([5.0]), True)[0]
        share = 0.93 - 0.0042 * 50 - 0.022 * 5
        assert r == pytest.approx((1 - share) / share)
        r = lemaitre_fe_ratio(np.array([50.0]), np.array([5.0]), False)[0]
        share = 0.88 - 0.0016 * 50 - 0.027 * 5
        assert r == pytest.approx((1 - share) / share)

    def test_auto_keeps_measured_iron(self, basalt_bulk: pd.DataFrame) -> None:
        pd.testing.assert_frame_equal(
            basalt_bulk.bulk.cipw(fe_adjust="auto"),
            basalt_bulk.bulk.cipw(fe_adjust="none"),
        )

    def test_auto_partitions_total_iron(self, basalt_bulk: pd.DataFrame) -> None:
        total = basalt_bulk.copy()
        total["FeO"] = total["Fe2O3"] * 0.8998 + total["FeO"]
        total["Fe2O3"] = 0.0
        auto = total.bulk.cipw(fe_adjust="auto", details=True)
        mid = total.bulk.cipw(fe_adjust="middlemost", details=True)
        pd.testing.assert_frame_equal(auto, mid)
        assert auto["Fe_ratio"].iloc[0] == pytest.approx(0.2)  # basalt
        assert auto["Mag"].iloc[0] > 0

    def test_fixed_ratio(self, basalt_bulk: pd.DataFrame) -> None:
        norm = basalt_bulk.bulk.cipw(fe_adjust="ratio", fe_ratio=0.3, details=True)
        assert norm["Fe_ratio"].iloc[0] == pytest.approx(0.3)
        with pytest.raises(ValueError, match="fe_ratio"):
            basalt_bulk.bulk.cipw(fe_adjust="ratio")

    def test_total_iron_as_feot_header(self, basalt_bulk: pd.DataFrame) -> None:
        df = basalt_bulk.drop(columns="Fe2O3").rename(columns={"FeO": "FeOT"})
        assert df.bulk.cipw(details=True)["Fe_ratio"].iloc[0] == pytest.approx(0.2)

    def test_outside_tas_falls_back_with_warning(self) -> None:
        df = pd.DataFrame(
            {"SiO2": [50.0], "Al2O3": [23.0], "FeO": [5.0], "Na2O": [22.0]}
        )
        with pytest.warns(UserWarning, match="outside the TAS"):
            norm = df.bulk.cipw(fe_adjust="middlemost", details=True)
        assert np.isfinite(norm["Fe_ratio"].iloc[0])

    def test_unknown_options_raise(self, basalt_bulk: pd.DataFrame) -> None:
        with pytest.raises(ValueError, match="fe_adjust"):
            basalt_bulk.bulk.cipw(fe_adjust="magic")
        with pytest.raises(ValueError, match="rock"):
            basalt_bulk.bulk.cipw(rock="metamorphic")
        with pytest.raises(ValueError, match="carbonate"):
            basalt_bulk.bulk.cipw(carbonate="dolomite")


# ---------------------------------------------------------------------------
# Allocation steps
# ---------------------------------------------------------------------------


def _row(**oxides: float) -> pd.DataFrame:
    base = dict.fromkeys(OXIDES, 0.0)
    base.update(oxides)
    return pd.DataFrame([base])


class TestAllocation:
    def test_quartz_orthoclase_corundum(self) -> None:
        norm = _row(SiO2=75, Al2O3=14, K2O=5, Na2O=3, CaO=1, FeO=2).bulk.cipw(
            fe_adjust="none"
        )
        assert norm["Qz"].iloc[0] > 25
        assert norm["Crn"].iloc[0] > 0  # peraluminous
        assert "Nph" not in norm

    def test_peralkaline_aegirine_and_metasilicate(self) -> None:
        norm = _row(SiO2=70, Al2O3=8, Fe2O3=3, FeO=1, Na2O=9, K2O=3).bulk.cipw(
            fe_adjust="none"
        )
        assert norm["Aeg"].iloc[0] > 0
        assert norm["Ns"].iloc[0] > 0
        assert "Crn" not in norm

    def test_potassium_metasilicate(self) -> None:
        norm = _row(SiO2=60, Al2O3=4, K2O=10, MgO=5, CaO=5, Na2O=2).bulk.cipw(
            fe_adjust="none"
        )
        assert norm["Ks"].iloc[0] > 0

    def test_nepheline_normative(self) -> None:
        norm = _row(
            SiO2=42, Al2O3=14, FeO=10, MgO=10, CaO=12, Na2O=6, K2O=1, TiO2=2
        ).bulk.cipw(fe_adjust="none")
        assert norm["Nph"].iloc[0] > 0
        assert "Qz" not in norm

    def test_extreme_deficiency_reaches_larnite_and_kaliophilite(self) -> None:
        norm = _row(
            SiO2=28, TiO2=1, Al2O3=8, FeO=57, MgO=0.5, CaO=4.3, K2O=0.5, P2O5=0.4
        ).bulk.cipw(fe_adjust="none", details=True)
        assert norm["Lrn"].iloc[0] > 0
        assert norm["Kls"].iloc[0] > 0
        assert norm["DefSiO2"].iloc[0] == pytest.approx(0.0, abs=1e-12)

    def test_unresolvable_deficiency_is_reported(self) -> None:
        # silica far too low for the metasilicate and zircon it must still form
        df = _row(SiO2=1.0, Na2O=30, K2O=30, Fe2O3=0.5)
        df["ZrO2"] = 5.0
        norm = df.bulk.cipw(fe_adjust="none", details=True)
        assert norm["DefSiO2"].iloc[0] > 0
        assert abs(norm["Closure"].iloc[0]) < 1e-9
        assert norm["Qz"].iloc[0] == 0 if "Qz" in norm else True

    def test_fluorapatite_and_fluorite(self) -> None:
        df = _row(SiO2=50, Al2O3=15, FeO=8, MgO=6, CaO=10, Na2O=3, K2O=1, P2O5=1.0)
        df["F"] = 0.5
        norm = df.bulk.cipw(fe_adjust="none", details=True)
        # 1 wt% P2O5 binds 2/3 mol F per mol P2O5 = 0.0094 * 2/3 ... leaving F for fluorite
        assert norm["Ap"].iloc[0] > 2.3
        assert norm["Flr"].iloc[0] > 0
        assert norm["Free_O"].iloc[0] > 0
        assert abs(norm["Closure"].iloc[0]) < 1e-9

    def test_f_only_in_apatite_when_short(self) -> None:
        df = _row(SiO2=50, Al2O3=15, FeO=8, MgO=6, CaO=10, Na2O=3, K2O=1, P2O5=2.0)
        df["F"] = 0.1
        norm = df.bulk.cipw(fe_adjust="none", details=True)
        assert "Flr" not in norm
        assert "Free_F" not in norm

    def test_halite_thenardite_pyrite(self) -> None:
        df = _row(SiO2=55, Al2O3=15, FeO=8, MgO=4, CaO=8, Na2O=4, K2O=1)
        df["Cl"], df["SO3"], df["S"] = 0.3, 0.4, 0.5
        norm = df.bulk.cipw(fe_adjust="none", details=True)
        assert norm["Hl"].iloc[0] > 0
        assert norm["Thn"].iloc[0] > 0
        assert norm["Py"].iloc[0] > 0
        assert abs(norm["Closure"].iloc[0]) < 1e-9

    def test_chromite_from_trace_chromium(self) -> None:
        df = _row(SiO2=45, Al2O3=3, FeO=9, MgO=38, CaO=2)
        df["Cr"] = 2500.0  # ppm
        norm = df.bulk.cipw(fe_adjust="none", details=True)
        assert norm["Chr"].iloc[0] > 0
        assert abs(norm["Closure"].iloc[0]) < 1e-9

    def test_zircon_from_zr_ppm(self) -> None:
        df = _row(SiO2=70, Al2O3=14, FeO=2, MgO=1, CaO=2, Na2O=4, K2O=4)
        df["Zr"] = 300.0
        norm = df.bulk.cipw(fe_adjust="none")
        zrn = 300e-4 * 183.3 / 91.224  # wt% ZrSiO4 of 300 ppm Zr
        assert norm["Zrn"].iloc[0] == pytest.approx(
            zrn, rel=0.05
        )  # the 100 % recalculation

    def test_trace_units_from_header_and_set_units(self) -> None:
        base = _row(SiO2=70, Al2O3=14, FeO=2, MgO=1, CaO=2, Na2O=4, K2O=4)
        a = base.assign(Zr=300.0).bulk.cipw(fe_adjust="none")
        b = base.assign(Zr_ppm=300.0).bulk.cipw(fe_adjust="none")
        c = (
            base.assign(Zr=0.03)
            .bulk.set_units({"Zr": "wt%"})
            .bulk.cipw(fe_adjust="none")
        )
        pd.testing.assert_frame_equal(a, b)
        pd.testing.assert_frame_equal(a, c)

    def test_f_cl_s_are_wt_percent_by_default(self) -> None:
        base = _row(SiO2=55, Al2O3=15, FeO=8, MgO=4, CaO=8, Na2O=4, K2O=1)
        pct = base.assign(Cl=0.3).bulk.cipw(fe_adjust="none", details=True)
        ppm = (
            base.assign(Cl=3000.0)
            .bulk.set_units({"Cl": "ppm"})
            .bulk.cipw(fe_adjust="none", details=True)
        )
        assert pct["Hl"].iloc[0] > 0.4
        pd.testing.assert_frame_equal(pct, ppm)

    def test_minor_false_ignores_minor_components(self) -> None:
        df = _row(SiO2=55, Al2O3=15, FeO=8, MgO=4, CaO=8, Na2O=4, K2O=1)
        df["Cl"], df["CO2"] = 0.3, 1.0
        norm = df.bulk.cipw(fe_adjust="none", minor=False)
        assert "Hl" not in norm
        assert "Cal" not in norm

    def test_mn_ni_co_ba_merge_into_partner_oxides(self) -> None:
        plain = _row(SiO2=50, Al2O3=15, FeO=9, MgO=7, CaO=10, Na2O=3, K2O=1)
        merged = plain.assign(MnO=0.5)
        a = plain.bulk.cipw(fe_adjust="none", details=True)
        b = merged.bulk.cipw(fe_adjust="none", details=True)
        assert abs(b["Closure"].iloc[0]) < 1e-9
        # MnO takes FeO's place with its own mass in the mole-weighted FeO weight
        assert b["Total"].iloc[0] == pytest.approx(a["Total"].iloc[0])

    @pytest.mark.parametrize(
        ("mode", "present"),
        [("calcite", {"Cal"}), ("natrite", {"Nat", "Cal"}), ("free", set())],
    )
    def test_carbonate_modes(self, mode: str, present: set[str]) -> None:
        df = _row(SiO2=50, Al2O3=15, FeO=9, MgO=6, CaO=10, Na2O=3, K2O=1)
        df["CO2"] = 4.0
        norm = df.bulk.cipw(fe_adjust="none", carbonate=mode, details=True)
        assert {m for m in ("Cal", "Nat") if m in norm} == present
        assert abs(norm["Closure"].iloc[0]) < 1e-9
        assert ("Free_CO2" in norm) == (mode == "free")

    def test_carbonate_per_row_column(self) -> None:
        df = pd.concat(
            [_row(SiO2=50, Al2O3=15, FeO=9, MgO=6, CaO=10, Na2O=3, K2O=1)] * 2
        )
        df = df.reset_index(drop=True)
        df["CO2"] = 4.0
        df["carb"] = ["calcite", "free"]
        norm = df.bulk.cipw(fe_adjust="none", carbonate="carb").fillna(0)
        assert norm["Cal"].iloc[0] > 0
        assert norm["Cal"].iloc[1] == 0

    def test_rock_per_row_column(self) -> None:
        df = pd.concat(
            [_row(SiO2=60, Al2O3=15, FeO=6, MgO=3, CaO=5, Na2O=3, K2O=2)] * 2
        )
        df = df.reset_index(drop=True)
        df["kind"] = ["volcanic", "plutonic"]
        norm = df.bulk.cipw(fe_adjust="lemaitre", rock="kind", details=True)
        assert norm["Fe_ratio"].iloc[0] != norm["Fe_ratio"].iloc[1]

    def test_volatiles_are_dropped(self, basalt_bulk: pd.DataFrame) -> None:
        wet = basalt_bulk.assign(LOI=5.0, H2O=3.0)
        pd.testing.assert_frame_equal(
            wet.bulk.cipw(fe_adjust="none"), basalt_bulk.bulk.cipw(fe_adjust="none")
        )


# ---------------------------------------------------------------------------
# Robustness and output
# ---------------------------------------------------------------------------


class TestOutput:
    def test_bad_rows_are_nan_not_dropped(self, basalt_bulk: pd.DataFrame) -> None:
        df = pd.concat([basalt_bulk, basalt_bulk, basalt_bulk], ignore_index=True)
        df.loc[1, OXIDES] = 0.0
        with pytest.warns(UserWarning, match="no SiO2"):
            norm = df.bulk.cipw()
        assert len(norm) == 3
        assert norm.iloc[1].isna().all()
        assert norm.iloc[0].notna().all()
        assert norm.iloc[0].equals(norm.iloc[2])

    def test_nan_oxides_are_zero(self, basalt_bulk: pd.DataFrame) -> None:
        df = basalt_bulk.copy()
        df["MnO"] = np.nan
        assert df.bulk.cipw(fe_adjust="none")["Total"].iloc[0] == pytest.approx(100.0)

    def test_group_collapses_solid_solutions(self, basalt_bulk: pd.DataFrame) -> None:
        full = basalt_bulk.bulk.cipw(fe_adjust="none")
        grouped = basalt_bulk.bulk.cipw(fe_adjust="none", group=True)
        assert {"Cpx", "Opx"} <= set(grouped.columns) | {"Ol"}
        assert grouped["Cpx"].iloc[0] == pytest.approx(
            full["Di"].iloc[0] + full["Hd"].iloc[0]
        )
        assert not {"Di", "Hd", "En", "Fs"} & set(grouped.columns)

    def test_details_columns(self, basalt_bulk: pd.DataFrame) -> None:
        norm = basalt_bulk.bulk.cipw(details=True)
        assert {"Fe_ratio", "Free_O", "DefSiO2", "Sum_adj", "Closure"} <= set(
            norm.columns
        )

    def test_default_columns_are_minerals_and_total(
        self, basalt_bulk: pd.DataFrame
    ) -> None:
        norm = basalt_bulk.bulk.cipw()
        assert set(norm.columns) <= {*MINERALS, "Total"}
        assert (norm.drop(columns="Total") != 0).any().all()

    def test_normalize_false_keeps_the_sum(self, basalt_bulk: pd.DataFrame) -> None:
        small = basalt_bulk * 0.9
        a = small.bulk.cipw(fe_adjust="none", normalize=False)
        b = small.bulk.cipw(fe_adjust="none")
        assert b["Total"].iloc[0] == pytest.approx(100.0)
        assert a["Total"].iloc[0] == pytest.approx(small.sum(axis=1).iloc[0])

    def test_old_methods_are_gone(self, basalt_bulk: pd.DataFrame) -> None:
        assert not hasattr(basalt_bulk.bulk, "cipw_simple")
        assert not hasattr(basalt_bulk.bulk, "cipwhb")

    def test_ppm_oxides_scale(self, basalt_bulk: pd.DataFrame) -> None:
        df = basalt_bulk.copy()
        df["P2O5"] = df["P2O5"] * 1e4
        norm = df.bulk.set_units({"P2O5": "ppm"}).bulk.cipw(fe_adjust="none")
        pd.testing.assert_frame_equal(norm, basalt_bulk.bulk.cipw(fe_adjust="none"))
