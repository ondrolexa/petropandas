# Mineral symbols

`petropandas.ima` turns a mineral name or abbreviation into its IMA-CNMNC
symbol and back.

```python
from petropandas import ima

ima.symbol("sphene")               # "Ttn"
ima.symbol("granet", fuzzy=True)   # "Grt"
ima.name("Grt")                    # "Garnet"
ima.resolve("sp")                  # spinel: the THERMOCALC code
ima.resolve("Sp")                  # sphalerite: the symbol in its exact case
```

The symbols are those of Warr, L.N. (2021), IMA-CNMNC approved mineral symbols,
*Mineralogical Magazine* 85, 291-320, with a few group and non-mineral names
added. Abbreviations of Kretz (1983), Whitney & Evans (2010) and The Canadian
Mineralogist are read too, where Warr does not give them another meaning.

::: petropandas.ima
    options:
      members: [resolve, symbol, name, suggest, is_symbol, Match, UnknownMineralError]
