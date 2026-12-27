"""Name normalisation shared by every source (nba_api, injury PDFs, odds APIs)."""
from __future__ import annotations

import re
import unicodedata

_SUFFIXES = {"jr", "sr", "ii", "iii", "iv", "v"}

# Other names that sportsbooks and injury reports use for a player -> the key of his box-score name.
_ALIASES = {
    "alexandresarr": "alexsarr",
    "camjohnson": "cameronjohnson",
    "cameronthomas": "camthomas",
    "carltoncarrington": "bubcarrington",
    "hansenyang": "yanghansen",
    "nicolasclaxton": "nicclaxton",
    "ronholland": "ronaldholland",
}


def player_key(name: str) -> str:
    """Join key for a player across sources.

    'Antetokounmpo,Giannis', 'Giannis Antetokounmpo' and 'Carey Jr., Vernon' vs
    'Vernon Carey Jr.' all map to the same key. Accents, punctuation and
    generational suffixes are dropped, and known nicknames are mapped to the box-score name.
    """
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    if "," in s:  # "Last, First" -> "First Last"
        last, _, first = s.partition(",")
        s = f"{first} {last}"
    tokens = re.findall(r"[a-z0-9]+", s.lower())
    tokens = [t for t in tokens if t not in _SUFFIXES]
    key = "".join(tokens)
    return _ALIASES.get(key, key)
