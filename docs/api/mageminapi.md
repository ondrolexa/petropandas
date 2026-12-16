# MAGEMin

`petropandas.mageminapi` runs [MAGEMin](https://github.com/ComputationalThermodynamics/MAGEMin) through the
[`magemin`](https://pypi.org/project/magemin/) package and returns DataFrames. It is optional:

```bash
pip install petropandas[magemin]
magemin-install            # downloads the MAGEMin library
```

```python
from petropandas import mageminapi as mm
```

How to use it: [Tutorials → MAGEMin](../tutorials/magemin.md).

## System

::: petropandas.mageminapi._system.System

## Point and Path

::: petropandas.mageminapi._where.Point

::: petropandas.mageminapi._where.Path

## Pseudosection

::: petropandas.mageminapi._section.Pseudosection
