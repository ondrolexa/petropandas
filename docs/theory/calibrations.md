# Calibrations

Every published calibration in `petropandas.thermobaro`, grouped by what it measures. Each is an
object named after its authors and year; get it from the registry or its module and call
`temperature()` or `pressure()` with the phases by role:

```python
from petropandas import thermobaro as tb

cal = tb.registry.get("Grt-Bt", "HodgesSpear1982")
cal.temperature(grt=grt, bt=bt, pressure_kbar=5.0)
```

How to choose: use the calibration that matches your rock and lies within its calibrated
range (the `in_range` flag in the result tells you). The calibrations of one method differ by
tens of degrees or several kbar, so compare them with `tb.compare(method, phases)` and report the
one you used. ★ marks the calibration `tb.registry.default(method)` returns, the most-cited
paper of the method (or, where all calibrations share one paper, the package's choice); it
says what is cited most, not what is best.

**Columns.** *Phases* are the roles you pass (in parentheses: optional). *Gives* is the quantity
returned; "needs P" means a `pressure_kbar` is required, and `tb.solve_pt` couples a thermometer
that needs P with a barometer that needs T. Ranges are the calibrated ranges and `—` means none
is published. The reference is shortened; the full text is `tb.registry.table()["reference"]`.
Background on each type is in [Thermobarometry](thermobarometry.md).

<!-- table: calibrations -->

## Trace-element thermometers

The content of a trace element in a mineral, often with the saturation of a buffering phase, gives the temperature. Contents are in ppm by weight.

| Method | Calibration | Phases | Gives | T range (°C) | P range (kbar) | Reference |
|---|---|---|---|---|---|---|
| Ti-in-zircon | `WatsonHarrison2005` | `zrn` | T | 580–1450 | — | Watson and Harrison 2005, Science 308, 841-844, Fig. 1 |
| Ti-in-zircon | `WatsonEtAl2006` | `zrn` | T | 580–1450 | — | Watson, Wark and Thomas 2006, Contrib. Mineral. Petrol. 151, 413-433, eq. 6-7 |
| Ti-in-zircon | `FerryWatson2007` ★ | `zrn` | T (P optional) | 580–1400 | — | Ferry and Watson 2007, Contrib. Mineral. Petrol. 154, 429-437, eq. 15-16 |
| Ti-in-quartz | `WarkWatson2006` ★ | `qz` | T | 600–1000 | — | Wark and Watson 2006, Contrib. Mineral. Petrol. 152, 743-754, eq. 6-8 |
| Ti-in-quartz | `ThomasEtAl2010` | `qz` | T (needs P) | 600–1000 | 5–20 | Thomas, Watson and Spear 2010, Contrib. Mineral. Petrol. 160, 743-759, eq. 9-12 |
| Ti-in-quartz | `HuangAudetat2012` | `qz` | T (needs P) | 600–850 | 1–10 | Huang and Audetat 2012, Geochim. Cosmochim. Acta 84, 75-89, eq. 1 |
| Zr-in-rutile | `ZackEtAl2004` | `rt` | T | 430–1145 | — | Zack, Moraes and Kronz 2004, Contrib. Mineral. Petrol. 148, 471-488, eq. 4 (maximum Zr per sample) |
| Zr-in-rutile | `ZackEtAl2004Mean` | `rt` | T | 430–1145 | — | Zack, Moraes and Kronz 2004, eq. 3 (all inclusion rutile) |
| Zr-in-rutile | `WatsonEtAl2006` | `rt` | T | 470–1450 | — | Watson, Wark and Thomas 2006, Contrib. Mineral. Petrol. 151, 413-433, eq. 8-9 |
| Zr-in-rutile | `FerryWatson2007` ★ | `rt` | T (P optional) | 470–1400 | — | Ferry and Watson 2007, Contrib. Mineral. Petrol. 154, 429-437, eq. 14 and 17 |
| Zr-in-rutile | `TomkinsEtAl2007` | `rt` | T (needs P) | 1000–1500 | — | Tomkins, Powell and Ellis 2007, J. Metamorph. Geol. 25, 703-713, eq. 8-10 |
| Zr-in-rutile | `KohnCombined2020` | `rt` | T (needs P) | 480–1400 | 0.001–31.5 | Kohn 2020, Am. Mineral. 105, 963-971, eq. 9, 11, 13, 15 |
| Zr-in-rutile | `KohnExperimental2020` | `rt` | T (needs P) | 675–1400 | 0.001–30 | Kohn 2020, Am. Mineral. 105, 963-971, eq. 8, 10, 12, 14 |
| Zr-in-titanite | `Hayden2008` ★ | `ttn` | T (needs P) | 600–1000 | 1–25 | Hayden, Watson and Wark 2008, Contrib. Mineral. Petrol. 155, 529-540, eq. 6-7 |
| Ti-in-biotite | `HenryEtAl2005` ★ | `bt` | T | 480–800 | — | Henry, Guidotti and Thomson 2005, Am. Mineral. 90, 316-328, eq. 1-2 and Table 2 |

## Accessory-mineral saturation thermometers

Zircon or apatite saturation of a melt: the melt composition (role `liq`, from `df.bulk.melt_components()`) gives the temperature at which the melt is saturated.

| Method | Calibration | Phases | Gives | T range (°C) | P range (kbar) | Reference |
|---|---|---|---|---|---|---|
| Zrn-saturation | `WatsonHarrison1983` | `liq` | T | 750–1020 | — | Watson and Harrison 1983, Earth Planet. Sci. Lett. 64, 295-304, eq. 2 |
| Zrn-saturation | `Boehnke2013` ★ | `liq` | T | 750–1225 | — | Boehnke, Watson, Trail, Harrison and Schmitt 2013, Chem. Geol. 351, 324-334, eq. 2 |
| Ap-saturation | `HarrisonWatson1984` ★ | `liq` | T | 850–1500 | — | Harrison and Watson 1984, Geochim. Cosmochim. Acta 48, 1467-1477, eq. 7 |

## Exchange thermometers

Temperature from the Fe-Mg (or Fe-Ti, edenite-tremolite) exchange between two coexisting phases. Most need a pressure because the volume change of the reaction is not zero.

| Method | Calibration | Phases | Gives | T range (°C) | P range (kbar) | Reference |
|---|---|---|---|---|---|---|
| Grt-Bt | `FerrySpear1978` ★ | `grt`, `bt` | T (P optional) | 550–800 | — | Ferry and Spear 1978, Contrib. Mineral. Petrol. 66, 113-117, eq. 1 and 7 |
| Grt-Bt | `HodgesSpear1982` | `grt`, `bt` | T (needs P) | — | — | Hodges and Spear 1982, Am. Mineral. 67, 1118-1134, equilibrium 1* |
| Grt-Bt | `GangulySaxena1984` | `grt`, `bt` | T (needs P) | — | — | Ganguly and Saxena 1984, Am. Mineral. 69, 88-97, eq. 12-14 |
| Grt-Bt | `Holdaway1997` | `grt`, `bt` | T (needs P) | 575–950 | — | Holdaway et al. 1997, Am. Mineral. 82, 582-595, eq. 10 (preferred set of Tables 2, 3 and 5) |
| Grt-Bt | `Holdaway2000` | `grt`, `bt` | T (needs P) | — | — | Holdaway 2000, Am. Mineral. 85, 881-892, model 5AV (Table 3), closed form of the workbook of Wu et al. 2004 |
| Grt-Bt | `KanekoMiyano2004A` | `grt`, `bt` | T (needs P) | 550–950 | 2.07–6 | Kaneko and Miyano 2004, Lithos 73, 255-269 and erratum Lithos 86, 347, eq. 10a (Case A, Fe2+ of biotite) |
| Grt-Bt | `KanekoMiyano2004B` | `grt`, `bt` | T (needs P) | 550–950 | 2.07–6 | Kaneko and Miyano 2004, Lithos 73, 255-269 and erratum Lithos 86, 347, eq. 10b (Case B, Fe2+ + Fe3+ of biotite) |
| Grt-Cpx | `EllisGreen1979` ★ | `grt`, `cpx` | T (needs P) | 750–1300 | 15–30 | Ellis and Green 1979, Contrib. Mineral. Petrol. 71, 13-22, eq. 9 |
| Grt-Cpx | `Powell1985` | `grt`, `cpx` | T (needs P) | 700–1500 | — | Powell 1985, J. metamorphic Geol. 3, 231-243, eq. 17 |
| Grt-Cpx | `Krogh1988` | `grt`, `cpx` | T (needs P) | 600–1300 | 20–40 | Krogh 1988, Contrib. Mineral. Petrol. 99, 44-48, eq. 14 |
| Grt-Cpx | `KroghRavna2000` | `grt`, `cpx` | T (needs P) | 600–1740 | — | Krogh Ravna 2000, J. metamorphic Geol. 18, 211-219, p. 213 and Table 3 |
| Amp-Pl | `BlundyHolland1990` | `amp`, `pl` | T (needs P) | 500–1100 | — | Blundy and Holland 1990, Contrib. Mineral. Petrol. 104, 208-224, eq. 4b (4a with form='4a') |
| Amp-Pl | `HollandBlundy1994A` ★ | `amp`, `pl` | T (needs P) | 400–1000 | 1–15 | Holland and Blundy 1994, Contrib. Mineral. Petrol. 116, 433-447, thermometer A (edenite-tremolite, with quartz), p. 441 |
| Amp-Pl | `HollandBlundy1994B` | `amp`, `pl` | T (needs P) | 500–900 | 1–15 | Holland and Blundy 1994, Contrib. Mineral. Petrol. 116, 433-447, thermometer B (edenite-richterite, silica-free), p. 441 |
| Mt-Ilm | `SpencerLindsley1981` ★ | `mt`, `ilm` | T | 600–1300 | — | Spencer and Lindsley 1981, Am. Mineral. 66, 1189-1201, eqs. 17-19 |
| Mt-Ilm | `AndersenLindsley1988` | `mt`, `ilm` | T | 600–1200 | — | Andersen and Lindsley 1988, Am. Mineral. 73, 714-726, eqs. 1, 11, 18 with the Akimoto parameters of Table 4 |
| Grt-Hbl | `GrahamPowell1984` ★ | `grt`, `amp` | T | ≤ 850 | — | Graham and Powell 1984, J. metamorphic Geol. 2, 13-31, eq. 7 |
| Ol-Sp | `Fabries1979` ★ | `ol`, `sp` | T | 700–1200 | — | Fabries 1979, Contrib. Mineral. Petrol. 69, 329-336, eq. 17 |
| Sd-Ank | `AnovitzEssene1987SdAnk` ★ | `sd`, `ank` | T | 250–550 | — | Anovitz and Essene 1987, J. Petrol. 28, 389-414, eq. 32 (p. 410) |
| Grt-Opx | `Harley1984` ★ | `grt`, `opx` | T (needs P) | 800–1200 | 5–30 | Harley 1984, Contrib. Mineral. Petrol. 86, 359-373, eq. 11 (experiments in CFMAS) |
| Grt-Crd | `KanekoMiyano2004` ★ | `grt`, `crd` | T (needs P) | 650–1050 | 4–12 | Kaneko and Miyano 2004, Lithos 73, 255-269, eq. 13 (garnet terms A5-A7 used once) |
| Grt-Ms | `WuZhao2006A` ★ | `grt`, `ms` | T (needs P) | 450–760 | 0.8–11.1 | Wu and Zhao 2006, J. Petrol. 47, 2357-2368, eq. 11a (closed form of the authors' spreadsheet), model A |
| Grt-Ms | `WuZhao2006B` | `grt`, `ms` | T (needs P) | 450–760 | 0.8–11.1 | Wu and Zhao 2006, J. Petrol. 47, 2357-2368, eq. 11b (closed form of the authors' spreadsheet), model B |
| Grt-Ms | `HynesForest1988Eq9` | `grt`, `ms` | T | — | 3–7 | Hynes and Forest 1988, J. metamorphic Geol. 6, 297-309, eq. 9 |
| Grt-Ms | `HynesForest1988Eq10` | `grt`, `ms` | T (needs P) | — | 3–7 | Hynes and Forest 1988, J. metamorphic Geol. 6, 297-309, eq. 10 |
| Grt-Phe | `GreenHellman1982Pelitic` ★ | `grt`, `ms` | T (needs P) | 800–1000 | 20–35 | Green and Hellman 1982, Lithos 15, 253-266, p. 263, pelitic compositions with mg about 67 |
| Grt-Phe | `GreenHellman1982PeliticLowMg` | `grt`, `ms` | T (needs P) | 800–1000 | 20–35 | Green and Hellman 1982, Lithos 15, 253-266, p. 263, pelitic compositions with mg 20-30 |
| Grt-Phe | `GreenHellman1982Basaltic` | `grt`, `ms` | T (needs P) | 800–1000 | 20–35 | Green and Hellman 1982, Lithos 15, 253-266, p. 263, basaltic compositions with mg about 67 |
| Grt-Phe | `CoggonHolland2002` | `grt`, `ms` | T (needs P) | — | — | Coggon and Holland 2002, J. metamorphic Geol. 20, 683-696, Table 4 |

## Solvus thermometers

Temperature from the partitioning of a component between two phases of a miscibility gap (pyroxenes, feldspars, calcite-dolomite).

| Method | Calibration | Phases | Gives | T range (°C) | P range (kbar) | Reference |
|---|---|---|---|---|---|---|
| Opx-Cpx | `BreyKohler1990` ★ | `opx`, (`cpx`), (`grt`) | T (needs P) | — | 10–60 | Brey and Kohler 1990, J. Petrology 31, 1353-1378, eq. 9 (T_BKN) |
| Opx-Cpx | `BreyKohler1990CMS` | `opx`, (`cpx`), (`grt`) | T (needs P) | — | 2–60 | Brey and Kohler 1990, J. Petrology 31, 1353-1378, eq. 4 (CMS system, 2-60 kb) |
| Opx-Cpx | `BreyKohler1990CMAS` | `opx`, (`cpx`), (`grt`) | T (needs P) | — | 10–100 | Brey and Kohler 1990, J. Petrology 31, 1353-1378, eq. 5 (CMAS system, 10-100 kb) |
| Opx-Cpx | `BreyKohler1990Natural` | `opx`, (`cpx`), (`grt`) | T (needs P) | — | 10–60 | Brey and Kohler 1990, J. Petrology 31, 1353-1378, eq. 6 (natural system, 10-60 kb) |
| Opx-Cpx | `WoodBanno1973` | `opx`, (`cpx`), (`grt`) | T | 785–1500 | — | Wood and Banno 1973, Contrib. Mineral. Petrol. 42, 109-124, eq. 27 |
| Opx-Cpx | `Wells1977` | `opx`, (`cpx`), (`grt`) | T | 875–1500 | — | Wells 1977, Contrib. Mineral. Petrol. 62, 129-139, eq. 5 |
| Opx-Cpx | `Putirka2008Eq36` | `opx`, `cpx` | T (needs P) | — | — | Putirka 2008, Rev. Mineral. Geochem. 69, 61-120, eq. 36 (p. 96) |
| Opx-Cpx | `Putirka2008Eq37` | `opx`, `cpx` | T (needs P) | — | — | Putirka 2008, Rev. Mineral. Geochem. 69, 61-120, eq. 37 (p. 96) |
| Ca-in-Opx | `BreyKohler1990` ★ | `opx`, (`cpx`), (`grt`) | T (needs P) | — | 10–60 | Brey and Kohler 1990, J. Petrology 31, 1353-1378, eq. 10 |
| Na-Opx-Cpx | `BreyKohler1990` ★ | `opx`, (`cpx`), (`grt`) | T (needs P) | — | — | Brey and Kohler 1990, J. Petrology 31, 1353-1378, eq. 11 |
| Cc-Dol | `BicklePowell1977` | `cc` | T (needs P) | — | — | Bickle and Powell 1977, Contrib. Mineral. Petrol. 59, 281-292, eq. 1 (Mg only, cc_Fe = 0) and eq. 7 (iron in calcite) |
| Cc-Dol | `AnovitzEssene1987` ★ | `cc` | T | 200–900 | — | Anovitz and Essene 1987, J. Petrol. 28, 389-414, eq. 23 (Mg only, cc_Fe = 0) and eq. 31 (Fe-Mg), Table 3 |
| Two-Feldspar | `Stormer1975` ★ | `afs`, `pl` | T (needs P) | 400–1200 | — | Stormer 1975, Am. Mineral. 60, 667-674, eq. 18 (P in bar |
| Two-Feldspar | `FuhrmanLindsley1988` | `afs`, `pl` | T (needs P) | 750–900 | — | Fuhrman and Lindsley 1988, Am. Mineral. 73, 201-215, eqs. 7-14 and Table 1 (without the composition search) |
| Two-Feldspar | `GreenUsdansky1986` | `afs`, `pl` | T (needs P) | — | — | Green and Usdansky 1986 parameters as tabulated in Table 1 of Fuhrman and Lindsley 1988, Am. Mineral. 73, 201-215 |
| Two-Feldspar | `Benisek2004` | `afs`, `pl` | T (needs P) | 650–950 | — | Benisek et al. 2004, Am. Mineral. 89, 1496-1504, eqs. 1-5, 9-14 and Table 1 (Al-avoidance set) |

## Net-transfer barometers

Pressure from a reaction that transfers mass between phases, such as the GASP equilibrium or the Al exchange between pyroxenes.

| Method | Calibration | Phases | Gives | T range (°C) | P range (kbar) | Reference |
|---|---|---|---|---|---|---|
| Opx-Cpx-P | `Putirka2008Eq38` | `opx`, `cpx` | P | — | — | Putirka 2008, Rev. Mineral. Geochem. 69, 61-120, eq. 38 (p. 96) |
| Opx-Cpx-P | `Putirka2008Eq39` ★ | `opx`, `cpx` | P | — | — | Putirka 2008, Rev. Mineral. Geochem. 69, 61-120, eq. 39 (p. 96) |
| GASP | `HodgesSpear1982` ★ | `grt`, `pl` | P | — | — | Hodges and Spear 1982, Am. Mineral. 67, 1118-1134, equilibrium 2* (Newton and Haselton 1981 form), eqs. 10, 13 |
| GASP | `NewtonHaselton1981` | `grt`, `pl` | P | — | — | Newton and Haselton 1981, in Thermodynamics of Minerals and Melts, Springer, 131-147, eqs. 2, 3, 7, 9, 10 |
| Grt-Opx-Pl-Qz | `PerkinsChipera1985Mg` ★ | `grt`, `opx`, `pl` | P | — | — | Perkins and Chipera 1985, Contrib. Mineral. Petrol. 89, 69-80, eq. 16 (En-Py reaction) |
| Grt-Opx-Pl-Qz | `PerkinsChipera1985Fe` | `grt`, `opx`, `pl` | P | — | — | Perkins and Chipera 1985, Contrib. Mineral. Petrol. 89, 69-80, eq. 17 (Fs-Alm reaction) |
| Grt-Hbl-Pl-Qz | `KohnSpear1990Mg` ★ | `grt`, `amp`, `pl` | P | 500–800 | 2.5–13 | Kohn and Spear 1990, Am. Mineral. 75, 89-96, Table 4 (Mg reaction) |
| Grt-Hbl-Pl-Qz | `KohnSpear1990Fe` | `grt`, `amp`, `pl` | P | 500–800 | 2.5–13 | Kohn and Spear 1990, Am. Mineral. 75, 89-96, Table 4 (Fe reaction) |
| Grt-Bt-Pl-Qz | `WuEtAl2004Mg` ★ | `grt`, `bt`, `pl` | P | 515–878 | 1–11.4 | Wu, Zhang and Ren 2004, J. Metamorph. Geol. 22, 559-573, eq. 16, P(1), Mg reaction (closed form of the authors' spreadsheet) |
| Grt-Bt-Pl-Qz | `WuEtAl2004Fe` | `grt`, `bt`, `pl` | P | 515–878 | 1–11.4 | Wu, Zhang and Ren 2004, J. Metamorph. Geol. 22, 559-573, eq. 17, P(2), Fe reaction (closed form of the authors' spreadsheet) |
| Grt-Ms-Pl-Qz | `WuZhao2006MgA` ★ | `grt`, `ms`, `pl` | P | 450–760 | 0.8–11.1 | Wu and Zhao 2006, J. Petrol. 47, 2357-2368, eq. 12a (Mg reaction) (closed form of the authors' spreadsheet), model A |
| Grt-Ms-Pl-Qz | `WuZhao2006FeA` | `grt`, `ms`, `pl` | P | 450–760 | 0.8–11.1 | Wu and Zhao 2006, J. Petrol. 47, 2357-2368, eq. 12b (Fe reaction) (closed form of the authors' spreadsheet), model A |
| Grt-Ms-Pl-Qz | `WuZhao2006MgB` | `grt`, `ms`, `pl` | P | 450–760 | 0.8–11.1 | Wu and Zhao 2006, J. Petrol. 47, 2357-2368, eq. 12c (Mg reaction) (closed form of the authors' spreadsheet), model B |
| Grt-Ms-Pl-Qz | `WuZhao2006FeB` | `grt`, `ms`, `pl` | P | 450–760 | 0.8–11.1 | Wu and Zhao 2006, J. Petrol. 47, 2357-2368, eq. 12d (Fe reaction) (closed form of the authors' spreadsheet), model B |
| Grt-Ky-Phe-Qz | `CoggonHolland2002Fe` ★ | `grt`, `ms` | P | — | — | Coggon and Holland 2002, J. metamorphic Geol. 20, 683-696, Table 4 |
| Grt-Ky-Phe-Qz | `CoggonHolland2002Mg` | `grt`, `ms` | P | — | — | Coggon and Holland 2002, J. metamorphic Geol. 20, 683-696, Table 4 |

## Single-phase thermobarometers

Pressure or temperature from the composition of one mineral, usually its total Al or Si.

| Method | Calibration | Phases | Gives | T range (°C) | P range (kbar) | Reference |
|---|---|---|---|---|---|---|
| Al-in-Opx | `BreyKohler1990` ★ | `opx`, (`cpx`), (`grt`) | P | — | 10–60 | Brey and Kohler 1990, J. Petrology 31, 1353-1378, Table 3 (P_BKN) |
| Al-in-Opx | `WoodBanno1973GrtOpx` | `opx`, (`cpx`), (`grt`) | P | 1200–1400 | — | Wood and Banno 1973, Contrib. Mineral. Petrol. 42, 109-124, eq. 17 |
| Amp-T | `Putirka2016SiInHbl` | (`amp`), (`liq`) | T | — | — | Putirka 2016, Am. Mineral. 101, 841-858, Si in hornblende (p. 850) |
| Amp-T | `Putirka2016Eq5` ★ | (`amp`), (`liq`) | T | — | — | Putirka 2016, Am. Mineral. 101, 841-858, eq. 5 (p. 850) |
| Amp-T | `Putirka2016Eq6` | (`amp`), (`liq`) | T (needs P) | — | — | Putirka 2016, Am. Mineral. 101, 841-858, eq. 6 (p. 850) |
| Amp-T | `Putirka2016Eq8` | (`amp`), (`liq`) | T (needs P) | — | — | Putirka 2016, Am. Mineral. 101, 841-858, eq. 8 (p. 854) |
| Al-in-Hbl | `Schmidt1992` ★ | `amp` | P | 655–700 | 2.5–13 | Schmidt 1992 (Contrib. Mineral. Petrol. 110, 304-310) as restated by Anderson and Smith 1995, Am. Mineral. 80, 549-559, p. 554 (secondary) |
| Al-in-Hbl | `JohnsonRutherford1989` | `amp` | P | 720–780 | 2–8 | Johnson and Rutherford 1989 (Geology 17, 837-841) as restated by Anderson and Smith 1995, Am. Mineral. 80, 549-559, p. 554 (secondary) |
| Al-in-Hbl | `AndersonSmith1995` | `amp` | P | ≤ 800 | 2–13 | Anderson and Smith 1995, Am. Mineral. 80, 549-559, p. 554 (abstract) |
| Si-in-Phe | `MassonneSchreyer1987` ★ | `ms` | P | 350–700 | 3–24 | Massonne and Schreyer 1987, Contrib. Mineral. Petrol. 96, 212-224 |
| Si-in-Phe | `KamzolkinEtAl2016` | `ms` | P | ≤ 750 | ≤ 35 | Kamzolkin, Ivanov and Konilov 2016, Geol. Ore Deposits 58, 613-622, eqs. 4 and 5 |
| Chl-Qz | `BourdelleEtAl2013` ★ | `chl` | T | ≤ 350 | ≤ 4 | Bourdelle et al. 2013, Contrib. Mineral. Petrol. 165, 723-735, eq. 7 |
| Chl-Qz | `LanariEtAl2014Chl1` | `chl` | T | — | — | Lanari et al. 2014, Contrib. Mineral. Petrol. 167, 968, eq. 38 with the sign corrected |
| Chl-Qz | `LanariEtAl2014Chl2` | `chl` | T (needs P) | 100–500 | 1–20 | Lanari et al. 2014, Contrib. Mineral. Petrol. 167, 968, eq. 40 with the sign corrected |

## Mineral-liquid thermobarometers

Temperature or pressure from a mineral in equilibrium with a melt. The melt is the role `liq`; test equilibrium with `check_equilibrium` or `run(equilibrium=True)`.

| Method | Calibration | Phases | Gives | T range (°C) | P range (kbar) | Reference |
|---|---|---|---|---|---|---|
| Cpx-Liq-P | `Putirka2008Eq30` | (`liq`), (`cpx`) | P | — | — | Putirka 2008, Rev. Mineral. Geochem. 69, 61-120, eq. 30 (p. 91) |
| Cpx-Liq-P | `Putirka2008Eq31` ★ | (`liq`), (`cpx`) | P | — | 0–40 | Putirka 2008, Rev. Mineral. Geochem. 69, 61-120, eq. 31 (p. 91) |
| Cpx-Liq-P | `Putirka2008Eq32a` | (`liq`), (`cpx`) | P | — | 0.001–80 | Putirka 2008, Rev. Mineral. Geochem. 69, 61-120, eq. 32a (p. 91) |
| Cpx-Liq | `Putirka2008Eq32d` | (`liq`), (`cpx`) | T (needs P) | — | — | Putirka 2008, Rev. Mineral. Geochem. 69, 61-120, eq. 32d (p. 94) |
| Cpx-Liq | `Putirka2008Eq33` ★ | (`liq`), (`cpx`) | T (needs P) | — | 0–70 | Putirka 2008, Rev. Mineral. Geochem. 69, 61-120, eq. 33 (p. 94) |
| Cpx-Liq | `Putirka2008Eq34` | (`liq`), (`cpx`) | T (needs P) | — | 0–70 | Putirka 2008, Rev. Mineral. Geochem. 69, 61-120, eq. 34 (p. 94) |
| Ol-Liq | `Putirka2008Eq13` | `liq` | T | 729–2000 | — | Putirka 2008, Rev. Mineral. Geochem. 69, 61-120, eq. 13 (p. 73) |
| Ol-Liq | `Putirka2008Eq14` ★ | `liq` | T | 729–2000 | — | Putirka 2008, Rev. Mineral. Geochem. 69, 61-120, eq. 14 (p. 73) |
| Ol-Liq | `Beattie1993` | `liq` | T (P optional) | 1060–1860 | 0–40 | Beattie 1993, Contrib. Mineral. Petrol. 115, 103-111, eq. 10 (olivine), Tables 1-2 |
| Opx-Liq | `Beattie1993` ★ | `liq` | T (P optional) | 1060–1860 | 0–40 | Beattie 1993, Contrib. Mineral. Petrol. 115, 103-111, eq. 11 (orthopyroxene), Tables 1-2 |
| Pl-Liq | `Putirka2005B` | `liq`, (`pl`) | T (needs P) | 850–1430 | 0–27 | Putirka 2005, Am. Mineral. 90, 336-346, Table 2 model B |
| Pl-Liq | `Putirka2005D` | `liq`, (`pl`) | T (needs P) | 850–1430 | 0–27 | Putirka 2005, Am. Mineral. 90, 336-346, Table 2 model D |
| Pl-Liq | `Putirka2008Eq23` ★ | `liq`, (`pl`) | T (needs P) | — | — | Putirka 2008, Rev. Mineral. Geochem. 69, 61-120, eq. 23 (p. 79) |
| Pl-Liq | `Putirka2008Eq24a` | `liq`, (`pl`) | T (needs P) | — | — | Putirka 2008, Rev. Mineral. Geochem. 69, 61-120, eq. 24a (p. 79) |
| Pl-Liq | `Putirka2008Eq26` | `liq`, (`pl`) | T (needs P) | — | — | Putirka 2008, Rev. Mineral. Geochem. 69, 61-120, eq. 26 (p. 83) |
| Pl-Liq-P | `Putirka2005C` ★ | `liq`, (`pl`) | P | 850–1430 | 0–27 | Putirka 2005, Am. Mineral. 90, 336-346, Table 2 model C |
| Amp-Liq | `Putirka2016Eq3` | (`amp`), (`liq`) | T | — | — | Putirka 2016, Am. Mineral. 101, 841-858, eq. 3 (p. 850) |
| Amp-Liq | `Putirka2016Eq4a` ★ | (`amp`), (`liq`) | T | — | — | Putirka 2016, Am. Mineral. 101, 841-858, eq. 4a (p. 850) |
| Amp-Liq | `Putirka2016Eq9` | (`amp`), (`liq`) | T | — | — | Putirka 2016, Am. Mineral. 101, 841-858, eq. 9 (p. 854) |
| Amp-Liq-P | `Putirka2016Eq7a` | (`amp`), (`liq`) | P | — | — | Putirka 2016, Am. Mineral. 101, 841-858, eq. 7a (p. 850) |
| Amp-Liq-P | `Putirka2016Eq7b` ★ | (`amp`), (`liq`) | P | — | — | Putirka 2016, Am. Mineral. 101, 841-858, eq. 7b (p. 850) |
| Amp-Liq-P | `Putirka2016Eq7c` | (`amp`), (`liq`) | P | — | — | Putirka 2016, Am. Mineral. 101, 841-858, eq. 7c (p. 851) |
| Afs-Liq | `Putirka2008Eq24b` ★ | `liq`, `afs` | T (needs P) | ≤ 1050 | — | Putirka 2008, Rev. Mineral. Geochem. 69, 61-120, eq. 24b (p. 79) |

<!-- /table -->
