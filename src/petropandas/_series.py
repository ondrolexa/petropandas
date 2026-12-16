"""Series accessor for individual oxide columns."""

from __future__ import annotations

import pandas as pd

from petropandas._core import MW, _element_of, _is_oxide


@pd.api.extensions.register_series_accessor("mineral")
class MineralSeriesAccessor:
    """Per-column accessor for oxide Series (``series.oxide``, also ``series.mineral``).

    Works on one column whose *name* is an oxide formula (``"FeO"``, ``"Al2O3"``). Use it
    when you have a Series instead of a table; for tables use ``df.oxides`` and friends.

    Examples:
        >>> df["FeO"].oxide.molecular_weight
        71.844
        >>> df["FeO"].oxide.to_mole().head()
    """

    def __init__(self, obj: pd.Series) -> None:
        self._obj = obj

    @property
    def is_oxide(self) -> bool:
        """True if this Series represents a recognised oxide column."""
        return _is_oxide(str(self._obj.name))

    @property
    def element(self) -> str | None:
        """Element symbol for this oxide, or None if not recognised."""
        try:
            return _element_of(str(self._obj.name))
        except Exception:  # noqa: BLE001 — see `_core._safe_formula`
            return None

    @property
    def molecular_weight(self) -> float | None:
        """Molecular weight from periodictable, or None if not recognised."""
        try:
            return MW(str(self._obj.name))
        except Exception:  # noqa: BLE001 — see `_core._safe_formula`
            return None

    def to_mole(self) -> pd.Series:
        """Convert oxide wt% to moles (divide by the molecular weight).

        Returns:
            Series of moles of the oxide per 100 g, same index.
        """
        return self._obj / MW(str(self._obj.name))

    def to_cation(self, n_oxygens: float, total_oxygens: float) -> pd.Series:
        """Convert oxide wt% to APFU for this column.

        Args:
            n_oxygens: Target oxygens per formula unit for the mineral.
            total_oxygens: Sum of oxygen moles for all oxides in the analysis.

        Returns:
            Series of APFU values.
        """
        from petropandas._core import _cations_per

        name = str(self._obj.name)
        return (self._obj / MW(name)) * _cations_per(name) * (n_oxygens / total_oxygens)


# ``series.oxide`` names what the accessor describes; ``series.mineral`` stays as the old alias.
pd.api.extensions.register_series_accessor("oxide")(MineralSeriesAccessor)
