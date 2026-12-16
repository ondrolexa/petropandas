"""IMA-CNMNC mineral symbols (Warr 2021).

Turns a mineral name or abbreviation into one symbol, and a symbol back into
a name::

    >>> symbol("garnet"), symbol("sphene"), symbol("bi")
    ('Grt', 'Ttn', 'Bt')
    >>> name("Grt")
    'Garnet'

A text is read in this order:

1. an official symbol in its exact case (``Sp`` is sphalerite);
2. a THERMOCALC or MAGEMin phase code, any case (``sp`` is spinel);
3. an official symbol, any case;
4. a mineral name or synonym, ignoring case, accents, spaces and hyphens;
5. a symbol of an older list (Kretz 1983, Whitney & Evans 2010, The Canadian
   Mineralogist), where no step above claims it;
6. with ``fuzzy=True``, a misspelled name, if only one mineral is that close.

Names Warr does not list, such as allanite, phengite or glass, are included.

This package uses only the standard library, so that other projects can copy it.
"""

from ._core import (
    Match,
    UnknownMineralError,
    is_symbol,
    key,
    name,
    resolve,
    suggest,
    symbol,
)

__all__ = [
    "Match",
    "UnknownMineralError",
    "is_symbol",
    "key",
    "name",
    "resolve",
    "suggest",
    "symbol",
]
