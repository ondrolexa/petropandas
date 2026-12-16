# Mass balance

Metasomatism changes the composition of a rock by gains and losses of components. A gain or loss is
only meaningful in a stated **reference frame**: what is assumed constant (mass, volume, or one or more immobile
components). petropandas follows Grant's (1986) notation: $O$ the original rock (protolith), $A$ the altered one.

## Isocon (Grant 1986)

Mass conservation of an immobile component $i$ gives $M^A C_i^A = M^O (C_i^O + \Delta C_i)$ with $\Delta C_i = 0$.
For any component, with the **isocon slope** $s = M^O/M^A$:

$$ \Delta C_i = \frac{C_i^A}{s} - C_i^O, \qquad
   \frac{\Delta C_i}{C_i^O} = \frac{C_i^A}{s\,C_i^O} - 1. $$

The first is in g per 100 g of protolith for wt% input (ppm columns stay in ppm). Total mass and volume change follow:

$$ \frac{M^A}{M^O} - 1 = \frac1s - 1, \qquad \frac{V^A}{V^O} - 1 = \frac1s\,\frac{\rho^O}{\rho^A} - 1. $$

The slope comes from the frame, which `isocon()` requires (`frame=` has no default):

| `frame` | Slope $s$ |
|---------|-----------|
| `"mass"` | 1 (constant mass) |
| `"volume"` | $\rho^O/\rho^A$ (constant volume; needs densities) |
| `"immobile"` | from immobile components (below) |
| `"slope"` | given explicitly |

For one immobile component $s = C^A/C^O$. For several, `fit="lsq"` gives the least-squares line through the origin,
$\sum C^O C^A / \sum (C^O)^2$ (dominated by the largest concentrations, so units matter), and `fit="sum"` the
ratio of sums, $\sum C^A / \sum C^O$ (Ague and van Haren 1996).

When the protolith is a **suite**, it is averaged by the compositional centre (see
[Compositional data](compositional-data.md)), not by the arithmetic mean. $\Delta C_i / C_i^O$ is Ague and van Haren's $\tau$.

## Gresens (1967)

Gresens does not fix the frame. With the volume factor $f_v = V^A/V^O$, the gain or loss of component $i$ per 100 g
of protolith is linear in $f_v$:

$$ x_i = f_v\,\frac{\rho^A}{\rho^O}\,C_i^A - C_i^O. $$

A component is immobile when $x_i = 0$, at $f_v = (\rho^O/\rho^A)\,C_i^O/C_i^A$ (`fv_at_zero`). If several candidate
components cross zero at about the same $f_v$ they are probably immobile and that $f_v$ is the volume change.
Leitch and Day (1990) summarise each candidate by its log volume factor,

$$ \log_{10} f_v = -\log_{10}\!\left(\frac{C_i^A}{C_i^O}\,\frac{\rho^A}{\rho^O}\right), $$

and average over the immobile set. Using $\rho=1$ for both works with masses only, as Potdevin (1993) does.

!!! note "Isocon and Gresens are the same relation"
    Both express $\Delta C_i$ as a linear function of the frame; the isocon fixes it by the slope $s$, the
    Gresens diagram scans it with $f_v$ ($s = \rho^O/(f_v \rho^A)$, hence $x_i$ is the isocon's $\Delta C_i$).

## References

- Grant, J. A. (1986) The isocon diagram — a simple solution to Gresens' equation for metasomatic alteration.
  *Economic Geology* 81, 1976–1982.
- Gresens, R. L. (1967) Composition-volume relationships of metasomatism. *Chemical Geology* 2, 47–65.
- Leitch, C. H. B. & Day, S. J. (1990) *Computers & Geosciences* 16, 925–932.
- Potdevin, J.-L. (1993) *Computers & Geosciences* 19, 1229–1238.
- Riverin, G. & Hodgson, C. J. (1980) *Economic Geology* 75, 424–444.
- Ague, J. J. & van Haren, J. L. M. (1996) *Economic Geology* 91, 1169–1182.
- Baumgartner, L. P. & Olsen, S. N. (1995) A least-squares approach to mass transport calculations using the isocon
  method. *Economic Geology* 90, 1261–1270.
