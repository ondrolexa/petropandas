"""petropandas.mageminapi. Tests of computed results need magemin and its library."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from petropandas import Grt
from petropandas import mageminapi as mm
from petropandas._core import MW
from petropandas.data import avgpelite
from petropandas.mageminapi import _frames

OXIDES = ("SiO2", "Al2O3", "FeO", "O")


def make_result(status=0, buffer="none"):
    """A stand-in for magemin.EquilibriumResult: a garnet, two ilmenites and quartz."""

    def phase(wt):
        return SimpleNamespace(
            comp_wt=wt,
            rho=3000.0,
            v=20.0,
            v_fu=40.0,
            vp=7.0,
            vs=4.0,
            em_names=("py", "alm"),
            em_frac=(0.25, 0.75),
            site_fraction_names=("xMgX",),
            site_fractions=(0.25,),
            comp_variable_names=("x",),
            comp_variables=(0.75,),
            comp_apfu=(3.0, 2.0, 2.4, 12.0),
        )

    return SimpleNamespace(
        status=status,
        buffer=buffer,
        oxides=OXIDES,
        elements=("Si", "Al", "Fe", "Mg"),
        ph=("g", "ilm", "ilm", "q"),
        ph_type=(1, 1, 1, 0),
        ph_id=(0, 1, 2, 0),
        ph_frac=(0.1, 0.02, 0.08, 0.8),
        ph_frac_wt=(0.2, 0.05, 0.05, 0.7),
        ph_frac_vol=(0.15, 0.01, 0.04, 0.8),
        solution_phases=[
            phase((0.4, 0.2, 0.38, 0.02)),
            phase((0.0, 0.0, 1.0, 0.0)),
            phase((0.0, 0.0, 1.0, 0.0)),
        ],
        pure_phases=[phase((1.0, 0.0, 0.0, 0.0))],
        rho=2700.0,
        vp=6.0,
    )


class TestWhere:
    def test_point(self):
        p = mm.Point(8, 650)
        assert p.points == (p,)

    def test_path_broadcasts(self):
        path = mm.Path(P=8, T=[500, 600])
        assert path.P == (8.0, 8.0)
        assert [p.T for p in path.points] == [500.0, 600.0]
        assert len(path) == 2

    def test_path_lengths(self):
        with pytest.raises(ValueError, match="equal length"):
            mm.Path(P=[1, 2], T=[1, 2, 3])
        with pytest.raises(ValueError, match="sequence"):
            mm.Path(P=1, T=2)

    def test_linear(self):
        path = mm.Path.linear((4, 500, 0), (8, 700, 1), n=3, label="p")
        assert path.P == (4.0, 6.0, 8.0)
        assert path.T == (500.0, 600.0, 700.0)
        assert path.X == (0.0, 0.5, 1.0)
        assert path.label == "p"

    def test_linear_mismatch(self):
        with pytest.raises(ValueError, match="same coordinates"):
            mm.Path.linear((4, 500), (8, 700, 1))
        with pytest.raises(ValueError, match="only one end"):
            mm.Path.linear((4, None), (8, 700))

    def test_from_frame(self):
        df = pd.DataFrame({"p": [1.0, 2.0], "t": [500.0, 600.0]})
        path = mm.Path.from_frame(df, P="p", T="t")
        pd.testing.assert_frame_equal(
            path.to_frame(), df.rename(columns={"p": "P", "t": "T"})
        )


class TestFrames:
    def test_recast_keeps_mass(self):
        out = _frames.recast_iron({"SiO2": 60.0, "FeO": 39.0, "O": 1.0})
        assert "O" not in out
        assert sum(out.values()) == pytest.approx(100.0)
        assert out["Fe2O3"] == pytest.approx(MW("Fe2O3") / MW("O"))

    def test_recast_without_oxygen(self):
        out = _frames.recast_iron({"FeO": 10.0, "O": 0.0})
        assert out == pytest.approx({"FeO": 10.0, "Fe2O3": 0.0})

    def test_recast_excess_oxygen(self):
        out = _frames.recast_iron({"O": 100.0})
        assert out == pytest.approx({"O": 100.0})

    def test_recast_metal_basis(self):
        # sb24: all oxygen of the iron is in O
        fe, o = MW("Fe"), MW("O")
        out = _frames.recast_iron({"Fe": 2 * fe, "O": 3 * o})
        assert out["Fe2O3"] == pytest.approx(MW("Fe2O3"))
        assert out["FeO"] == pytest.approx(0.0)
        assert "Fe" not in out

    def test_phase_keys_numbered_by_abundance(self):
        assert _frames.phase_keys(make_result()) == {
            "g": 0,
            "ilm#2": 1,
            "ilm": 2,
            "q": 3,
        }

    def test_buffer_is_left_out(self):
        assert "q" not in _frames.phase_keys(make_result(buffer="q"))

    def test_phase_record(self):
        record = _frames.phase_record(make_result(), 0, ("em", "sf", "apfu"))
        assert record["mode_vol"] == pytest.approx(15.0)
        assert record["mode_mol"] == pytest.approx(10.0)
        assert record["em:alm"] == 0.75
        assert record["sf:xMgX"] == 0.25
        assert record["var:x"] == 0.75
        assert record["mg#"] == pytest.approx(12.0 / 14.4)

    def test_phase_table_order_and_pure_phase(self):
        r = make_result()
        records = [_frames.phase_record(r, i, ("em",)) for i in (0, 3)]
        table = _frames.phase_table(records, pd.Index(["g", "q"]))
        assert list(table.columns) == [
            "mode_vol",
            "mode_wt",
            "mode_mol",
            "SiO2",
            "Al2O3",
            "FeO",
            "Fe2O3",
            "rho",
            "volume",
            "volume_fu",
            "Vp",
            "Vs",
            "em:py",
            "em:alm",
        ]
        assert table.loc["q", "FeO"] == 0.0
        assert np.isnan(table.loc["q", "em:py"])

    def test_phase_table_absent_row_is_nan(self):
        record = _frames.phase_of_name(make_result(), "g", "vol", ())
        table = _frames.phase_table([record, {}], pd.RangeIndex(2))
        assert table.iloc[1].isna().all()

    def test_phase_of_name_adds_modes(self):
        record = _frames.phase_of_name(make_result(), "ilm", "vol", ())
        assert record["mode_vol"] == pytest.approx(5.0)
        assert "mode_wt" not in record

    def test_mode_table(self):
        results = [make_result(), make_result(status=-1)]
        table = _frames.mode_table(results, "wt", pd.RangeIndex(2))
        assert table.loc[0, "ilm"] == pytest.approx(10.0)
        assert table.loc[0].sum() == pytest.approx(100.0)
        assert table.loc[1].isna().all()

    def test_phases_are_in_alphabetical_order(self):
        keys = list(_frames.phase_keys(make_result()))
        assert keys == sorted(keys, key=str.lower)
        table = _frames.mode_table([make_result()], "vol", pd.RangeIndex(1))
        assert list(table.columns) == sorted(table.columns, key=str.lower)

    def test_failed_results(self):
        with pytest.warns(UserWarning, match=r"point\(s\) \[0\]"):
            _frames.warn_failed([make_result(status=5)])
        record = _frames.system_record(make_result(status=-1), ["rho"])
        assert np.isnan(record["rho"])

    def test_system_record(self):
        r = make_result()
        assert _frames.system_record(r, "vp") == {"vp": 6.0}
        assert _frames.system_record(r, "all") == {"rho": 2700.0, "vp": 6.0}
        with pytest.raises(ValueError, match="not a numeric property"):
            _frames.system_record(r, ["ph"])

    def test_invalid_options(self):
        with pytest.raises(ValueError, match="unit"):
            _frames.check_unit("cm3")
        with pytest.raises(ValueError, match="details"):
            _frames.check_details("xeos")


# -- computed with MAGEMin ----------------------------------------------------


@pytest.fixture(scope="module")
def system(require_magemin):
    return mm.System("mp", avgpelite, bulk_b=avgpelite.assign(Al2O3=25.0))


@pytest.fixture(scope="module")
def path():
    return mm.Path.linear((4, 500), (8, 650), n=4, label="path")


class TestSystem:
    def test_bulk_order_and_direct_compute(self, system, require_magemin):
        magemin = require_magemin
        bulk = system.bulk_at()
        assert tuple(bulk.index) == system.oxide_names
        assert bulk.sum() == pytest.approx(100.0)
        with magemin.MAGEMin("mp") as handle:
            direct = handle.compute(8, 650, list(bulk), "mol")
        result = system.calculate(mm.Point(8, 650))
        assert result.loc[0, "rho"] == pytest.approx(direct.rho)
        assert result.loc[0, "T_C"] == 650

    def test_bulk_units_and_trace_elements(self, require_magemin):
        reference = mm.System("mp", avgpelite).bulk_at()
        moles = avgpelite.moles()
        for bulk in (avgpelite.iloc[0], moles, moles.iloc[0], avgpelite.assign(Zr=200)):
            pd.testing.assert_series_equal(mm.System("mp", bulk).bulk_at(), reference)

    def test_invalid_bulk(self, require_magemin):
        with pytest.raises(ValueError, match="one row"):
            mm.System("mp", pd.concat([avgpelite, avgpelite]))
        with pytest.raises(ValueError, match="bulk_b"):
            mm.System("mp", avgpelite).bulk_at(0.5)

    def test_composition_axis(self, system):
        other = mm.System("mp", avgpelite.assign(Al2O3=25.0))
        end = system.mode(mm.Point(8, 650, X=1))
        expected = other.mode(mm.Point(8, 650))
        np.testing.assert_allclose(end[expected.columns], expected)

    @pytest.mark.parametrize("unit", ["vol", "wt", "mol"])
    def test_mode(self, system, path, unit):
        modes = system.mode(path, unit=unit)
        assert modes.index.names == ["P_kbar", "T_C", "X"]
        assert len(modes) == len(path)
        np.testing.assert_allclose(modes.sum(axis=1), 100.0)

    def test_assemblage(self, system, path):
        asm = system.assemblage(mm.Point(8, 650))
        assert asm["mode_vol"].sum() == pytest.approx(100.0)
        oxides = asm.columns[3 : asm.columns.get_loc("rho")]
        np.testing.assert_allclose(asm[oxides].sum(axis=1), 100.0)
        assert "O" not in asm
        apfu = asm.loc[["g"]].mineral.apfu(Grt)
        assert apfu["Si{4+}"].iloc[0] == pytest.approx(3.0, abs=0.01)
        along = system.assemblage(path)
        assert along.index.names == ["point", "phase"]

    def test_calculate_phase(self, system, path):
        table = system.calculate(path, phase=["g", "sill"], unit="wt")
        assert list(table["system"].columns[:4]) == ["P_kbar", "T_C", "X", "status"]
        assert np.isnan(table["g"].iloc[0]).all()  # no garnet at 4 kbar, 500 C
        modes = system.mode(path, unit="wt")
        np.testing.assert_allclose(table["g"]["mode_wt"].fillna(0), modes["g"])
        assert table["sill"]["mode_wt"].isna().all()

    def test_details(self, system):
        asm = system.assemblage(mm.Point(8, 650), details=["em", "sf", "apfu"])
        em = asm.loc["g"].filter(like="em:")
        assert em.sum() == pytest.approx(1.0)
        assert asm.loc["g", "apfu:Si"] == pytest.approx(3.0, abs=1e-3)
        assert asm.loc["g", "sf:xMgX"] > 0

    @pytest.mark.parametrize(
        ("phase", "mineral"), [("g", "TC_g"), ("mu", "TC_mu"), ("bi", "Ms")]
    )
    def test_apfu_agrees_with_magemin(self, system, phase, mineral):
        from petropandas import Ms
        from petropandas.hpxeos.metapelite import TC_g, TC_mu

        model = {"TC_g": TC_g, "TC_mu": TC_mu, "Ms": Ms}[mineral]
        asm = system.assemblage(mm.Point(8, 650), details="apfu")
        ions = model.formula(asm.loc[[phase]]).ions.loc[phase]
        for ion in ("Si{4+}", "Al{3+}", "Mg{2+}"):
            element = ion.split("{")[0]
            assert ions[ion] == pytest.approx(
                asm.loc[phase, f"apfu:{element}"], abs=1e-3
            )


@pytest.fixture(scope="module")
def section(system):
    return system.pt(P=(4, 9), T=(550, 650), quality="draft")


class TestSection:
    def test_fields(self, section):
        assert section.kind == "PT"
        assert len(section.fields) > 0
        assert {"assemblage", "T", "P"} <= set(section.fields.columns)

    def test_same_as_system(self, section, system):
        point = mm.Point(8, 640)
        pd.testing.assert_frame_equal(section.calculate(point), system.calculate(point))

    def test_paths(self, section, path, tmp_path):
        import matplotlib.pyplot as plt

        figure = section.plot([path, mm.Point(6, 600)])
        lines = figure.axes[0].get_lines()
        np.testing.assert_allclose(lines[-2].get_xdata(), path.T)
        np.testing.assert_allclose(lines[-2].get_ydata(), path.P)
        plt.close(figure)
        section.save(tmp_path / "s.png", paths=path)
        assert (tmp_path / "s.png").stat().st_size > 0
        assert len(section.to_plotly(path).data) > 0
        with pytest.raises(ValueError, match="write_html"):
            section.save(tmp_path / "s.html", paths=path)

    @pytest.mark.filterwarnings("ignore:FigureCanvasAgg")
    def test_isopleths(self, section, path, tmp_path):
        import matplotlib.pyplot as plt

        iso = mm.Isopleth("g", "mode_vol", n=3)
        plain = section.plot(path)
        figure = section.plot(path, isopleths=iso)
        assert len(figure.axes[0].get_children()) > len(plain.axes[0].get_children())
        np.testing.assert_allclose(figure.axes[0].get_lines()[-1].get_xdata(), path.T)
        plt.close(plain)
        plt.close(figure)
        assert len(section.to_plotly(isopleths=iso).data) > len(
            section.to_plotly().data
        )
        section.save(tmp_path / "s.html", isopleths=iso)
        assert (tmp_path / "s.html").stat().st_size > 0
        with pytest.raises(ValueError, match="write_html"):
            section.save(tmp_path / "s.html", paths=path, isopleths=iso)
        section.show(path, isopleths=iso)
        plt.close("all")

    def test_px(self, system):
        import matplotlib.pyplot as plt

        section = system.px(P=(5, 8), T=600, quality="draft")
        with pytest.raises(ValueError, match="needs X"):
            section.plot(mm.Path(P=[6, 7]))
        with pytest.raises(ValueError, match="T = 600"):
            section.mode(mm.Point(6, 650))
        figure = section.plot(mm.Path(P=[6, 7], X=[0.2, 0.8]))
        np.testing.assert_allclose(
            figure.axes[0].get_lines()[-1].get_xdata(), [0.2, 0.8]
        )
        plt.close(figure)
        assert section.mode(mm.Point(P=6, X=0.5)).index[0] == (6.0, 600.0, 0.5)

    def test_compositional_section_needs_bulk_b(self, require_magemin):
        with pytest.raises(ValueError, match="bulk_b"):
            mm.System("mp", avgpelite).tx(P=8, T=(500, 600))


# MAGEMin 2.1.1 gives some results wrong names (reported upstream). These tests
# describe the right ones: once a MAGEMin release fixes a name, its test passes,
# which `strict` turns into a failure. Then drop the mark and the matching
# sentence of the note in docs/tutorials/magemin.md.
MISLABELLED = pytest.mark.xfail(
    reason="wrong name table in MAGEMin", raises=AssertionError, strict=True
)

MORB = {
    "SiO2": 50.0,
    "TiO2": 1.4,
    "Al2O3": 15.0,
    "FeO": 10.5,
    "MnO": 0.2,
    "MgO": 8.0,
    "CaO": 11.0,
    "Na2O": 2.6,
    "K2O": 0.2,
}


def _phase(db, bulk, point, phase):
    """Row of *phase* at *point*; a missing phase is an error, not an expected failure."""
    table = mm.System(db, bulk).assemblage(mm.Point(*point), details="sf")
    return table.loc[phase].dropna()


@MISLABELLED
def test_magemin_names_chlorite_site_fractions(require_magemin):
    chl = _phase("mp", avgpelite, (5, 450), "chl")
    assert "sf:xMnM23" in chl.index


@MISLABELLED
def test_magemin_names_opx_tetrahedral_sites(require_magemin):
    opx = _phase("mp", avgpelite, (3, 850), "opx")
    assert opx["sf:xSiT"] > opx["sf:xAlT"]


@MISLABELLED
def test_magemin_names_omphacite_order_parameter(require_magemin):
    dio = _phase("mb", pd.DataFrame([MORB]), (12, 700), "dio")
    assert "var:Q" in dio.index
