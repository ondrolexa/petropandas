"""`System`: a database, a bulk composition and the options of the minimisation."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Literal

import pandas as pd

from petropandas.mageminapi import _bulk, _frames
from petropandas.mageminapi._where import Path, Point

if TYPE_CHECKING:
    from types import ModuleType

    from petropandas.mageminapi._section import Pseudosection

Where = Point | Path
Unit = Literal["vol", "wt", "mol"]


def require_magemin() -> ModuleType:
    """Import magemin, or explain how to get it."""
    try:
        import magemin
    except ImportError as err:
        msg = "petropandas.mageminapi needs magemin: pip install petropandas[magemin]"
        raise ImportError(msg) from err
    return magemin


class System:
    """A MAGEMin database with a bulk composition, ready to compute.

    Needs the ``magemin`` extra and the MAGEMin library (``magemin-install``).

    Args:
        db: MAGEMin database, e.g. ``"mp"``, ``"mb"`` or ``"ig"``.
        bulk: One bulk-rock analysis, a Series or a one-row DataFrame, converted
            like ``df.bulk.MAGEMin``: Fe₂O₃ becomes FeO and O, CaO is corrected
            for apatite and H₂O fills the total up to 100 wt%.
        bulk_b: A second analysis, the end ``X=1`` of compositional sections and paths.
        oxygen: Moles of excess oxygen, as for ``df.bulk.MAGEMin``.
        H2O: Water in wt%, as for ``df.bulk.MAGEMin``.
        buffer: Oxygen buffer or fixed activity, as for ``magemin.MAGEMin.compute``.
        buffer_value: Offset or activity of *buffer*.
        suppress_phases: Phases left out of the minimisation.
        solver: As for ``magemin.MAGEMin``.
        optimizer: As for ``magemin.MAGEMin``.
        final_newton_step: As for ``magemin.MAGEMin``.
        model_variants: As for ``magemin.MAGEMin``.
        max_workers: Threads used for paths and sections.

    Raises:
        ImportError: If magemin is not installed.

    Examples:
        >>> from petropandas import mageminapi as mm
        >>> from petropandas.data import avgpelite
        >>> s = mm.System("mp", avgpelite)
        >>> s.mode(mm.Path.linear((4, 500), (8, 650), n=5))  # doctest: +SKIP
    """

    def __init__(
        self,
        db: str,
        bulk: pd.Series | pd.DataFrame,
        bulk_b: pd.Series | pd.DataFrame | None = None,
        *,
        oxygen: float | None = None,
        H2O: float | None = None,
        buffer: str | None = None,
        buffer_value: float | None = None,
        suppress_phases: Sequence[str] | None = None,
        solver: int = 2,
        optimizer: int = 0,
        final_newton_step: bool = True,
        model_variants: int | dict[str, int] | None = None,
        max_workers: int | None = None,
    ) -> None:
        magemin = require_magemin()
        with magemin.MAGEMin(db) as handle:
            self.oxide_names: tuple[str, ...] = handle.oxide_names
        self.db = db
        self.bulk = _bulk.mole_vector(
            bulk, db, self.oxide_names, oxygen=oxygen, H2O=H2O
        )
        self.bulk_b = (
            None
            if bulk_b is None
            else _bulk.mole_vector(bulk_b, db, self.oxide_names, oxygen=oxygen, H2O=H2O)
        )
        self.buffer = buffer
        self.buffer_value = buffer_value
        self.suppress_phases = (
            None if suppress_phases is None else tuple(suppress_phases)
        )
        self.options: dict = {
            "solver": solver,
            "optimizer": optimizer,
            "final_newton_step": final_newton_step,
            "model_variants": model_variants,
        }
        self.max_workers = max_workers

    def __repr__(self) -> str:
        second = "" if self.bulk_b is None else ", two bulks"
        return f"<System {self.db!r}{second}>"

    def bulk_at(self, X: float = 0.0) -> pd.Series:
        """Molar bulk composition given to MAGEMin at *X*.

        Args:
            X: Position between ``bulk`` and ``bulk_b``.

        Returns:
            Series indexed by the oxides of the database.

        Raises:
            ValueError: If *X* is not 0 and there is no ``bulk_b``.
        """
        return pd.Series(self._vector(X), index=list(self.oxide_names))

    def _vector(self, X: float) -> tuple[float, ...]:
        if self.bulk_b is None:
            if X:
                msg = "X needs a second composition: System(..., bulk_b=...)"
                raise ValueError(msg)
            return self.bulk
        return _bulk.mix(self.bulk, self.bulk_b, X)

    def _compute(self, points: Sequence[Point], *, light: bool) -> list:
        magemin = require_magemin()
        missing = [p for p in points if p.P is None or p.T is None]
        if missing:
            msg = f"both P and T are needed, got {missing[0]}"
            raise ValueError(msg)
        requests = [
            magemin.Point(
                p.P,
                p.T,
                self._vector(p.X),
                "mol",
                buffer=self.buffer,
                buffer_value=self.buffer_value,
                suppress_phases=self.suppress_phases,
                light=light,
            )
            for p in points
        ]
        results = magemin.multi_point_minimization(
            self.db, requests, max_workers=self.max_workers, **self.options
        )
        _frames.warn_failed(results)
        return results

    def calculate(
        self,
        where: Where,
        props: Sequence[str] | str | None = None,
        phase: str | Sequence[str] | None = None,
        unit: Unit = "vol",
        details: Sequence[str] | str = (),
    ) -> pd.DataFrame:
        """System properties, and those of chosen phases, one row per point.

        Args:
            where: A `Point` or a `Path`.
            props: Numeric attributes of ``magemin.EquilibriumResult``, ``"all"``
                for every one, or None for ``rho``, ``vp``, ``vs``, the melt,
                solid and fluid volume fractions, ``a_h2o`` and ``d_qfm``.
            phase: Phase name(s) as in assemblages (``"g"``, ``"pl"``) to add.
                The columns then have two levels, ``("system", ...)`` and
                ``(phase, ...)``, so that ``result["g"]`` is a table of the phase.
            unit: Unit of the mode of *phase*: ``"vol"``, ``"wt"`` or ``"mol"`` %.
            details: Further phase variables, see `assemblage`.

        Returns:
            DataFrame with ``P_kbar``, ``T_C``, ``X`` (with ``bulk_b``), ``status``
            and the properties. Failed points and absent phases are NaN.

        Raises:
            ValueError: If a property, unit or detail is unknown.
        """
        _frames.check_unit(unit)
        details = _frames.check_details(details)
        phases = [phase] if isinstance(phase, str) else list(phase or ())
        points = where.points
        results = self._compute(points, light=not phases)
        index = pd.RangeIndex(len(points), name="point")
        rows = []
        for point, result in zip(points, results, strict=True):
            row: dict[str, float] = {"P_kbar": point.P, "T_C": point.T}  # type: ignore[dict-item]
            if self.bulk_b is not None:
                row["X"] = point.X
            row["status"] = result.status
            row.update(_frames.system_record(result, props))
            rows.append(row)
        system = pd.DataFrame(rows, index=index)
        if not phases:
            return system
        tables = {"system": system}
        for name in phases:
            records = [_frames.phase_of_name(r, name, unit, details) for r in results]
            table = _frames.phase_table(records, index)
            if f"mode_{unit}" not in table:  # absent at every point
                table.insert(0, f"mode_{unit}", float("nan"))
            tables[name] = table
        return pd.concat(tables, axis=1)

    def assemblage(
        self, where: Where, details: Sequence[str] | str = ()
    ) -> pd.DataFrame:
        """The stable phases with their modes, compositions and variables.

        Args:
            where: A `Point` or a `Path`.
            details: Further variables: ``"em"`` end-member fractions, ``"sf"``
                site fractions and compositional variables, ``"apfu"`` atoms per
                formula unit of every element and Mg#.

        Returns:
            DataFrame indexed by phase (for a `Path` by point and phase) with
            ``mode_vol``, ``mode_wt``, ``mode_mol`` in %, oxides in wt% with the
            iron as ``FeO`` and ``Fe2O3``, ``rho`` (kg/m³), ``volume`` (cm³ per mole
            of oxides), ``volume_fu`` (per formula unit), ``Vp``, ``Vs`` and the
            *details*. Coexisting compositions of one name are ``ilm``, ``ilm#2``.
            The oxide columns work with ``df.mineral``.

        Raises:
            ValueError: If a detail is unknown.
        """
        details = _frames.check_details(details)
        points = where.points
        results = self._compute(points, light=False)
        records, keys = [], []
        for number, result in enumerate(results):
            for key, i in _frames.phase_keys(result).items():
                records.append(_frames.phase_record(result, i, details))
                keys.append((number, key))
        if isinstance(where, Point):
            index: pd.Index = pd.Index([k for _, k in keys], name="phase")
        else:
            index = pd.MultiIndex.from_tuples(keys, names=["point", "phase"])
        return _frames.phase_table(records, index)

    def mode(self, where: Where, unit: Unit = "vol") -> pd.DataFrame:
        """Modes of the phases, a column per phase and a row per point.

        Args:
            where: A `Point` or a `Path`.
            unit: ``"vol"``, ``"wt"`` or ``"mol"``.

        Returns:
            DataFrame in % indexed by ``P_kbar``, ``T_C`` (and ``X`` with
            ``bulk_b``). Absent phases are 0, failed points NaN.

        Raises:
            ValueError: If *unit* is unknown.
        """
        _frames.check_unit(unit)
        points = where.points
        results = self._compute(points, light=True)
        names = ["P_kbar", "T_C"]
        values = [[p.P for p in points], [p.T for p in points]]
        if self.bulk_b is not None:
            names.append("X")
            values.append([p.X for p in points])
        index = pd.MultiIndex.from_arrays(values, names=names)
        return _frames.mode_table(results, unit, index)

    # -- pseudosections -------------------------------------------------------

    def _section_options(self) -> dict:
        return {
            "buffer": self.buffer,
            "buffer_value": self.buffer_value,
            "suppress_phases": self.suppress_phases,
            "max_workers": self.max_workers,
            **self.options,
        }

    def _second_bulk(self) -> tuple[float, ...]:
        if self.bulk_b is None:
            msg = "a compositional section needs System(..., bulk_b=...)"
            raise ValueError(msg)
        return self.bulk_b

    def _wrap(self, section: object) -> Pseudosection:
        from petropandas.mageminapi._section import Pseudosection

        return Pseudosection(section, self)

    def pt(
        self, P: tuple[float, float], T: tuple[float, float], **kwargs: object
    ) -> Pseudosection:
        """A pressure-temperature pseudosection of ``bulk``.

        Args:
            P: Pressure range in kbar.
            T: Temperature range in °C.
            **kwargs: ``quality``, ``merge``, ``check_solvus`` and ``verbose`` of
                ``magemin.Pseudosection.pt``.

        Returns:
            The section.
        """
        magemin = require_magemin()
        return self._wrap(
            magemin.Pseudosection.pt(
                self.db,
                P,
                T,
                self.bulk,
                "mol",
                **self._section_options(),
                **kwargs,
            )
        )

    def px(self, P: tuple[float, float], T: float, **kwargs: object) -> Pseudosection:
        """A pressure-composition section from ``bulk`` (X=0) to ``bulk_b`` (X=1).

        Args:
            P: Pressure range in kbar.
            T: Temperature in °C.
            **kwargs: As for `pt`.

        Returns:
            The section.

        Raises:
            ValueError: Without ``bulk_b``.
        """
        magemin = require_magemin()
        return self._wrap(
            magemin.Pseudosection.px(
                self.db,
                P,
                T,
                self.bulk,
                self._second_bulk(),
                "mol",
                **self._section_options(),
                **kwargs,
            )
        )

    def tx(self, P: float, T: tuple[float, float], **kwargs: object) -> Pseudosection:
        """A temperature-composition section from ``bulk`` (X=0) to ``bulk_b`` (X=1).

        Args:
            P: Pressure in kbar.
            T: Temperature range in °C.
            **kwargs: As for `pt`.

        Returns:
            The section.

        Raises:
            ValueError: Without ``bulk_b``.
        """
        magemin = require_magemin()
        return self._wrap(
            magemin.Pseudosection.tx(
                self.db,
                P,
                T,
                self.bulk,
                self._second_bulk(),
                "mol",
                **self._section_options(),
                **kwargs,
            )
        )
