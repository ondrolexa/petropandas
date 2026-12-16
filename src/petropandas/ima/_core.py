"""Lookup of mineral names and symbols. See the package docstring."""

import csv
import difflib
import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from importlib.resources import files

# shortest name that is corrected, and the longest one corrected by one edit only
_FUZZY_MIN = 4
_FUZZY_SHORT = 6
# "g_W24", "bi_G25": MAGEMin names of competing models of a phase
_MODEL_SUFFIX = re.compile(r"(.+)_[a-z]{1,2}\d\d[a-z]?")


@dataclass(frozen=True)
class Match:
    """What a text was read as.

    Attributes:
        symbol: Mineral symbol.
        name: Mineral name.
        how: ``"symbol"``, ``"code"``, ``"name"``, ``"legacy"`` or ``"typo"``.
        mineral: False for liquid, fluid, glass and opaque matter.
    """

    symbol: str
    name: str
    how: str
    mineral: bool


class UnknownMineralError(ValueError):
    """A text that is not a known mineral name or symbol.

    Attributes:
        text: The text.
        suggestions: Names of similar minerals, closest first.
    """

    def __init__(self, text: str, suggestions: list[str]):
        self.text = text
        self.suggestions = suggestions
        message = f"Unknown mineral {text!r}"
        if suggestions:
            message += f". Did you mean {', '.join(suggestions)}?"
        super().__init__(message)


def key(name: str) -> str:
    """A name without case, accents, spaces, hyphens and apostrophes."""
    text = unicodedata.normalize("NFKD", name.casefold())
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = text.replace("ø", "o").replace("ł", "l")
    return re.sub(r"[\s\-'’.]", "", text)


def _element_suffix(name: str) -> str:
    """The "(Ce)" of "Monazite-(Ce)", which typo correction must not change."""
    match = re.search(r"\(([^()]*)\)\s*$", name)
    return match[1].casefold() if match else ""


def _read(filename: str) -> list[dict[str, str]]:
    path = files(__package__).joinpath(filename)
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


class _Tables:
    def __init__(self):
        self.symbols: dict[str, tuple[str, bool]] = {}  # symbol -> name, mineral
        self.folded: dict[str, str] = {}
        self.names: dict[str, str] = {}  # key of a name -> symbol
        self.codes: dict[str, str] = {}
        self.legacy: dict[str, str] = {}
        for row in _read("symbols.csv"):
            symbol = row["symbol"]
            self.symbols[symbol] = (row["name"], row["mineral"] == "1")
            self.folded[symbol.casefold()] = symbol
            self.names[key(row["name"])] = symbol
        for row in _read("aliases.csv"):
            alias, symbol, source = row["alias"], row["symbol"], row["source"]
            if source == "code":
                self.codes[alias.casefold()] = symbol
            elif source == "synonym":
                self.names[key(alias)] = symbol
            else:
                self.legacy[alias.casefold()] = symbol


@lru_cache(maxsize=1)
def _tables() -> _Tables:
    return _Tables()


def _distance(a: str, b: str, limit: int) -> int:
    """Edits between two strings, a swap of neighbours counting as one.

    Returns ``limit + 1`` for anything further apart than `limit`.
    """
    if abs(len(a) - len(b)) > limit:
        return limit + 1
    before: list[int] = []
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            cost = min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (x != y))
            if i > 1 and j > 1 and x == b[j - 2] and a[i - 2] == y:
                cost = min(cost, before[j - 2] + 1)
            current.append(cost)
        if min(current) > limit and min(previous) > limit:
            return limit + 1
        before, previous = previous, current
    return min(previous[-1], limit + 1)


def _near(text: str, limit: int) -> list[tuple[int, str, str]]:
    """(distance, key, symbol) of the names within `limit` edits, closest first."""
    tables = _tables()
    wanted = key(text)
    found = []
    for candidate, symbol in tables.names.items():
        distance = _distance(wanted, candidate, limit)
        if distance <= limit:
            found.append((distance, candidate, symbol))
    return sorted(found)


def _correct(text: str) -> str | None:
    """Symbol of the one mineral whose name `text` misspells, if there is one.

    The first letter and a "(Ce)" suffix are taken as typed correctly: changing
    them turns one mineral into another far more often than it fixes a typo.
    """
    wanted = key(text)
    length = len(wanted)
    if length < _FUZZY_MIN:
        return None
    symbols = _tables().symbols
    suffix = _element_suffix(text)
    found = [
        (distance, symbol)
        for distance, candidate, symbol in _near(
            text, 1 if length <= _FUZZY_SHORT else 2
        )
        if candidate[0] == wanted[0] and _element_suffix(symbols[symbol][0]) == suffix
    ]
    best = {symbol for distance, symbol in found if distance == found[0][0]}
    return best.pop() if len(best) == 1 else None


def _exact(text: str) -> tuple[str, str] | None:
    """(symbol, how) of steps 1 to 5."""
    tables = _tables()
    if text in tables.symbols:
        return text, "symbol"
    folded = text.casefold()
    if folded in tables.codes:
        return tables.codes[folded], "code"
    if (model := _MODEL_SUFFIX.fullmatch(folded)) and model[1] in tables.codes:
        return tables.codes[model[1]], "code"
    if folded in tables.folded:
        return tables.folded[folded], "symbol"
    if (wanted := key(text)) in tables.names:
        return tables.names[wanted], "name"
    if folded in tables.legacy:
        return tables.legacy[folded], "legacy"
    return None


def resolve(text: str, fuzzy: bool = False) -> Match:
    """Read a mineral name or abbreviation.

    Args:
        text: Name, symbol or phase code.
        fuzzy: Also correct a misspelled name; check for ``how == "typo"``.

    Raises:
        UnknownMineralError: If the text is not recognised.
    """
    cleaned = unicodedata.normalize("NFC", text).strip()
    found = _exact(cleaned)
    if found is None and fuzzy and (corrected := _correct(cleaned)):
        found = corrected, "typo"
    if found is None:
        raise UnknownMineralError(text, suggest(cleaned))
    symbol, how = found
    name, mineral = _tables().symbols[symbol]
    return Match(symbol, name, how, mineral)


def symbol(text: str, fuzzy: bool = False) -> str:
    """Symbol of a mineral name or abbreviation. See `resolve()`."""
    return resolve(text, fuzzy).symbol


def name(text: str) -> str:
    """Mineral name of a symbol (or of anything else `resolve()` reads)."""
    return resolve(text).name


def is_symbol(text: str) -> bool:
    """Whether the text is a mineral symbol, in its exact case."""
    return text in _tables().symbols


def suggest(text: str, limit: int = 5) -> list[str]:
    """Names of the minerals most similar to a text, closest first."""
    tables = _tables()
    wanted = key(text)
    if len(wanted) < 3:
        return []
    symbols = [symbol for _, _, symbol in _near(text, 2)]
    similar = difflib.get_close_matches(wanted, tables.names, n=limit, cutoff=0.6)
    symbols += [tables.names[n] for n in similar]
    return [tables.symbols[s][0] for s in dict.fromkeys(symbols)][:limit]
