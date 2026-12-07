# PetroDB database

`PetroDB` is a client for a PetroDB server: a web database of microprobe data
organised as **projects → samples → spots, areas and profiles**. It returns
analyses as DataFrames ready for the accessors, and uploads DataFrames back.

The examples need a running server and an account, so they are not executed here.

## Connecting

Give the server URL and credentials directly, or leave them out to read them from
the `PETRODBAPI`, `PETRODBUSER` and `PETRODBPASSWORD` environment variables (or a
`.env` file in the working directory) — keeps passwords out of notebooks:

<!-- no-exec -->
```python
from petropandas import PetroDB

db = PetroDB()  # credentials from the environment or .env
db = PetroDB("https://petrodb.example.org", "user", "password")
```

`PetroDB` is a context manager, so the connection is closed when the block ends:

<!-- no-exec -->
```python
with PetroDB() as db:
    for project in db.projects():
        print(project.name)
```

## Reading data

Find a project and a sample by name, then turn their spots into a DataFrame. The
`df()` method filters on the record fields, e.g. the mineral:

<!-- no-exec -->
```python
from petropandas import Grt

project = db.projects(name="Alps")
sample = project.samples(name="DB250")

garnet = sample.spots.df(mineral="Grt")
garnet.mineral.end_members(Grt)
```

Areas (broad-beam bulk analyses) and profiles work the same way:

<!-- no-exec -->
```python
avg = sample.areas.df().oxides.mean()
avg.bulk.TCbulk(H2O=1.5)

profile = sample.profiles(label="grt1")
profile.spots.df().mineral.end_members(Grt)
```

`mineral_data()` collects all spots and profile points of one mineral across a
sample or a whole project, with a `kind` column telling them apart:

<!-- no-exec -->
```python
project.mineral_data("Bt")
```

## Writing data

The client is **read-only by default**: any create, update or delete raises
`ReadOnlyError` before reaching the server. Pass `read_only=False` to allow
changes:

<!-- no-exec -->
```python
import pandas as pd

with PetroDB(read_only=False) as db:
    project = db.create_project(
        "Alps", description="Eclogites of the Tauern Window"
    )
    sample = project.create_sample("DB250")

    analyses = pd.read_csv("DB250_spots.csv")
    sample.create_spots(analyses, label_col="Comment", mineral_col="Mineral")

    profile = sample.create_profile("grt1", mineral="Grt")
    profile.create_spots(pd.read_csv("DB250_grt1.csv"))
```

Entities are edited in place and saved with `update()`, or removed with
`delete()`. Spots, areas and profiles are cached on first access; after changes
made elsewhere, `reset()` on a project or sample reloads them:

<!-- no-exec -->
```python
with PetroDB(read_only=False) as db:
    sample = db.projects(name="Alps").samples(name="DB250")
    sample.name = "DB250a"
    sample.update()
    sample.reset()
```

Errors are reported as `AuthError`, `NotFoundError`, `APIError` and `ReadOnlyError`,
all subclasses of `PetroDBError`. The full API is in the
[database reference](../api/database.md).
