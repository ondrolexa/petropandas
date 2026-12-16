# PetroDB database

**You will learn** to connect to a PetroDB server, read analyses as DataFrames, and write your own back.

!!! info "Background"
    Where the client sits in the package: [Design → Input, plotting and database](../design/io-plotting-db.md#database-client).
    Arguments and data model: [API → database](../api/database.md).

`PetroDB` is a client for a PetroDB server: a web database of microprobe data
organised as **projects → samples → analyses**: spots, profile points and bulk
analyses, with grains for their textural position. It returns analyses as
DataFrames ready for the accessors, and uploads DataFrames back.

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

Bulks (bulk compositions, e.g. from SEM broad-beam analyses or XRF) and
profiles work the same way. The `method` column of bulks comes from their
analytical session, so `sample.bulks.df(method="XRF")` picks the XRF ones:

<!-- no-exec -->
```python
avg = sample.bulks.df().oxides.mean()
avg.bulk.TCbulk(H2O=1.5)

profile = sample.profiles(label="grt1")
profile.spots.df().mineral.end_members(Grt)
```

`analyses()` picks from a whole project by kind, mineral, textural setting,
session, quality and measured values:

<!-- no-exec -->
```python
project.analyses(mineral="Grt", setting="inclusion", where=["CaO:gt:5"]).df()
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

    profile = sample.create_profile("grt1")
    profile.create_spots(pd.read_csv("DB250_grt1.csv"), mineral="Grt")
```

Only measured numbers become values. Other columns of an export are stored as
what they are:

| Column | Stored as |
|---|---|
| `Comment`, `Notes` | comment |
| `No.`, `point_no` | point number of the instrument |
| `Total` | reported total |
| `"<x"`, `bdl`, `n.d.` in a cell | below detection, with the limit |
| `<name>_1s` | 1σ uncertainty of `<name>` |
| `<a>\|<b>_rho` | error correlation of two ratios |
| `grain`, `setting`, `Position` | grain and its textural position |
| `quality` | `ok`, `suspect` or `rejected` |
| other text | kept aside, with a warning |

The file named in `df.attrs["petro_source"]`, as set by
[`read_epma`](../api/io.md) and the lab readers, is recorded with the analyses,
and `df()` gives it back when they all come from one file.

## Grains and textures

A grain says where analyses come from. A `Position` column such as
`"Inclusion in kyanite"` creates one grain for each mineral and position; name
grains yourself to tell individual ones apart:

<!-- no-exec -->
```python
with PetroDB(read_only=False) as db:
    sample = db.projects(name="Alps").samples(name="DB250")
    host = sample.create_grain("ky1", mineral="Ky", setting="matrix")
    sample.create_grain("grt3", mineral="Grt", setting="inclusion", host=host)
    analyses["grain"] = "grt3"
    sample.create_spots(analyses)
```

Entities are edited in place and saved with `update()`, or removed with
`delete()`; deleting a sample removes all its analyses. Spots, bulks and profiles are cached on first access; after changes
made elsewhere, `reset()` on a project or sample reloads them:

<!-- no-exec -->
```python
with PetroDB(read_only=False) as db:
    sample = db.projects(name="Alps").samples(name="DB250")
    sample.name = "DB250a"
    sample.update()
    sample.reset()
```

## Re-importing

A batch upload fails as a whole if a label already exists. `on_conflict` changes
that:

<!-- no-exec -->
```python
with PetroDB(read_only=False) as db:
    sample = db.projects(name="Alps").samples(name="DB250")
    sample.create_spots(analyses, on_conflict="skip")       # add the new ones
    sample.create_spots(analyses, on_conflict="overwrite")  # and replace the rest
```

## Sessions and units

An analytical session records how analyses were made. Units, detection limits
and methods that the lab readers put in `df.attrs` are stored on upload, and
`df()` gives them back, so `df.bulk` knows its units:

<!-- no-exec -->
```python
with PetroDB(read_only=False) as db:
    project = db.projects(name="Alps")
    run = project.create_session(
        "2026-03-12",
        analysis_date="2026-03-12",
        method="EMPA",
        instrument="JXA-8530F",
        conditions={"accelerating_voltage_kV": 15, "beam_current_nA": 20},
        units={"Cr": "ppm"},
    )
    project.samples(name="DB250").create_spots(analyses, session=run)
```

For LA-ICP-MS and isotope work, `channels` describes columns in full, including
their quantity (`"ratio"`, `"age"`), standard and isotope.

## Positions and sample information

Columns `pos_x`, `pos_y` and `pos_z` are stage coordinates, and `distance` the
position along a profile. `df()` gives them in µm, computing the distance from
the coordinates when none is stored:

<!-- no-exec -->
```python
with PetroDB(read_only=False) as db:
    project = db.projects(name="Alps")
    sample = project.create_sample(
        "DB251", latitude=47.07, longitude=12.69, lithology="eclogite"
    )
    sample.create_spots(analyses, position_unit="mm")
```

Minerals are stored as IMA symbols. Uploads and filters accept any name or
abbreviation [`petropandas.ima`](../api/ima.md) reads (`garnet`, `g` and `Grt`
are all `Grt`), and correct a clear typo with a warning. An unknown name raises
before anything is uploaded; pass `allow_custom_mineral=True` to store it as
typed. `update()` of an analysis takes the same argument.

## Images and maps

BSE images, X-ray maps, photomicrographs, scans and reports can be kept with a
sample. Give an image its pixel size and the stage position of its top-left
pixel, so that analyses with `pos_x`, `pos_y` can be placed on it:

<!-- no-exec -->
```python
with PetroDB(read_only=False) as db:
    sample = db.projects(name="Alps").samples(name="DB250")
    sample.upload_file("grt1_Ca.tif", "xray_map", element="Ca",
                       pixel_size_um=2.0, origin_um=(-1520.0, 830.0))
    for image in sample.files(kind="xray_map"):
        image.download("maps/")
```

## Members

Project members are viewers (read), editors (also change data) or owners (also
manage the project and its members):

<!-- no-exec -->
```python
with PetroDB(read_only=False) as db:
    project = db.projects(name="Alps")
    project.add_user("jane")             # viewer
    project.set_role("jane", "editor")
    project.members()
```

Errors are reported as `AuthError`, `NotFoundError`, `PermissionDeniedError`,
`APIError` and `ReadOnlyError`, all subclasses of `PetroDBError`. The full API is in the
[database reference](../api/database.md).
