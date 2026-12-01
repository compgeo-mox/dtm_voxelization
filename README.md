[![License: GPL v3](https://img.shields.io/badge/License-GPL%20v3-blue.svg)](https://www.gnu.org/licenses/gpl-3.0)

# dtm_voxelization

Refined, terrain-carved hex grids of a real DTM (digital terrain model), split
along fracture surfaces and exported to [SPEED](https://bitbucket.org/ilmaz/speed).

A **case** -- one DTM, its refinement region and its fracture surfaces -- is a
TOML file. Running it goes through five steps, each reading the previous one's
output from disk. Every file they write is in the DTM's frame -- x east, y
north, z up, the coordinates of the case's points -- whatever frame the grid
is built in:

| step | does | writes (in the case's `output`) |
|---|---|---|
| `grid` | Cartesian hex grid over the DTM with two nested refined regions, carved: hexes not in the rock are dropped | `grid.vtu`, `frame.npz`, `dtm_surface.stl` |
| `surfaces` | fracture surfaces as triangles in the DTM's frame, for inspection | `surfaces/<name>.stl` |
| `cut` | the voxelized image of each surface on the grid | `cut_faces/<name>.npz`, `.vtu` |
| `detach` | the grid split along the cut faces of all surfaces at once | `detached.vtu` |
| `speed` | SPEED mesh with labelled boundary quads | `speed/<case>.mesh`, `speed/<case>_boundary.vtu` |

## Installation

Python >= 3.11, with numpy, scipy and meshio:

```bash
pip install -e .
```

Cases with `surface = "poisson"` also need Open3D, and turning a LAS point
cloud into the inputs below needs laspy and VTK:

```bash
pip install -e ".[poisson]"
pip install -e ".[las]"
```

## Usage

```bash
python -m dtm_voxelization cases/rialba.toml                   # all steps
python -m dtm_voxelization cases/rialba.toml cut detach speed  # only these
```

(`dtm-voxelization` once installed.) Steps always run in pipeline order,
whatever order they are given in. Rerunning only the later ones is the usual
way to change the surfaces without rebuilding a large grid.

A LAS point cloud becomes a case's `points` file, plus two files for
ParaView, all written next to it:

```bash
python -m dtm_voxelization.las_export path/to/cloud.las cases/san_martino.toml   # cloud.xyz, .vtp, .stl
```

All three are in the cases' frame: x/y centred on the cloud's mean (rounded
to 1 mm, logged and written in the `.xyz` comment line), z elevation. The
`.vtp` holds every point in binary -- open it rather than the `.xyz`, whose
size ParaView's CSV reader does not survive. The `.stl` is the surface the
given `poisson` case would reconstruct from the cloud, with its `outward`,
`voxel_size` and `poisson_depth`.

That reconstruction is closed, and away from the data it closes itself with
surfaces of no meaning, so the export keeps only the triangles within
`las_export.MAX_GAP` (5 m) of a point -- which is the same as choosing how
wide a gap in the cloud the reconstruction may bridge by itself, and every
hole in the result is one this trim opened. What is left is then tidied by

```bash
python -m dtm_voxelization.clean_stl IN.stl OUT.stl   # on a surface you already have
```

which keeps only the surface's largest connected part, triangulates over the
holes with VTK, and smooths with a few
Taubin iterations -- centimetres, and a vertex moving more than 1% of the
mesh diagonal fails the run rather than writing a surface turned inside out.
las_export runs it on what it writes. None of this touches the `dtm_surface.stl`
a case builds.

Orthophotos become a textured view of the DTM:

```bash
python -m dtm_voxelization.pcn_orthophoto cases/rialba.toml    # data/orthophoto/rialba_pcn2012.tif
python -m dtm_voxelization.orthophoto cases/rialba.toml 0.5 data/orthophoto/rialba_pcn2012.tif
```

`pcn_orthophoto` fetches AGEA's 2012 orthophoto (50 cm) over the whole DTM
from the Geoportale Nazionale's WMS (no access constraints stated; credit
"Geoportale Nazionale - Ortofoto AGEA 2012"). `orthophoto` lays the photos one
over the other at the given pixel size, each later one over the earlier
wherever it has a picture, and writes `orthophoto_<pixel>m.png`, the texture,
and `orthophoto_<pixel>m.vtp`, the terrain every 2 m with its texture
coordinates, and `lake_<pixel>m.vtp`, the lake's surface flat at 198 m a.s.l.
over the DTM's bathymetry, with the same texture. In ParaView open the `.vtp`
files, set Coloring to Solid Color and load the `.png` under Properties >
Texture; the lake looks best with some Specular and an Opacity just under 1. A texture is at most 16384 pixels
a side, which at Rialba means at least 0.11 m per pixel.

`python -m dtm_voxelization.backdrop cases/rialba.toml` writes the land and
lake 6 km around the DTM, with a hole where the DTM is: `backdrop.png`,
`backdrop.vtp`, `backdrop_lake.vtp`. Its ground is Regione Lombardia's DTM 5x5
(2015, bare ground, from the geoportal's `BaseMap/DTM5_RL_img` ImageServer),
shifted to meet the DTM along its edge; its photo is the same AGEA 2012 at
1 m. Both are kept in `data/dem/<case>_backdrop_dtm5.tif` and
`data/orthophoto/<case>_backdrop_pcn2012.tif`, so they are fetched once. The
national WMS fails on a few spots (a broken file on its side): the photo is
fetched in 500 px pieces, split down to 125 px where it fails, and what still
fails is left black and logged as `PHOTO MISSING`.

`python -m dtm_voxelization.railway cases/rialba.toml` writes the railway
through the case (OpenStreetMap, ODbL, cached in `data/xyz/railway_osm.json`)
as `railway.csv`, `s x y z kind` every 2 m, and `railway.vtu`: kind 0 in the
open, 1 under an avalanche gallery, 2 in a tunnel.

## A case

A new DTM is a new copy of [`cases/rialba.toml`](cases/rialba.toml) (a
terrain) or [`cases/san_martino.toml`](cases/san_martino.toml) (a wall with
overhangs). Relative paths are resolved against the TOML file's folder;
unknown or missing keys are errors.

```toml
name = "rialba"                  # also names the SPEED mesh: speed/rialba.mesh
output = "../output/rialba"

[dtm]
points = "../data/xyz/merged.xyz"   # point cloud, X Y Z columns, 2-line header
surface = "height_field"            # the terrain is z = f(x, y)
trim_to_footprint = false           # the points cover the whole rectangle

[grid]
target_cells = 100_000           # carved cells to aim for (accepted within +-30%)
z_padding = 50.0                 # domain below the lowest and above the highest DTM point
inner_regions = [                # level-2 rectangles: xmin, xmax, ymin, ymax
    [-260.0, -110.0, 175.0, 270.0],
    [-200.0,  -60.0, 240.0, 360.0],
]
region_z_padding = 20.0          # clearance above and below the terrain inside each
outer_scale = 1.5                # level-1 region: the inner one scaled in x, y and z,
                                 # never less than 1.5 coarse cells wider in x and y
validate_mesh = false            # exhaustive conformity checks, slow on large grids

[[surfaces]]                     # an STL, moved into the DTM's frame
name = "frattura_verticale"
stl = "../data/surfaces/frattura_verticale_shifted.stl"
translation = [0.0, 0.0, -474.976610]

[[surfaces]]                     # or a polygon given directly in that frame
name = "piano_1"
corners = [[x1, y1, z1], [x2, y2, z2], [x3, y3, z3], [x4, y4, z4]]
```

`surfaces` may be left out entirely: the grid is then exported to SPEED
without cracks.

A DTM that is not a function of (x, y) -- a wall, overhangs, re-entrances --
takes a reconstructed surface instead:

```toml
[dtm]
points = "../data/xyz/san_martino.xyz"
surface = "poisson"              # a 3D surface reconstructed from the points
outward = [0.0, 1.0, 0.0]        # rotate the least-squares plane horizontal, out of the rock up
trim_to_footprint = true         # domain: largest rectangle inside the points' footprint
voxel_size = 0.25                # down-sampling before the reconstruction
poisson_depth = 10               # octree depth of the reconstruction
```

With `outward` the grid is built in the rotated frame, so `inner_regions` are
given in that frame too: the `grid` step logs the domain rectangle it builds.
Fracture surfaces stay in the DTM's own frame and are rotated for you.

The rotation stays inside the steps: what they write -- `grid.vtu`,
`dtm_surface.stl`, `surfaces/`, `cut_faces/`, `detached.vtu` (with its
`opening` vectors), the SPEED mesh and its `.vtu` files -- is rotated back to
the DTM's frame, x east, y north, z up, and the steps that read a product
again rotate it into the grid's frame (`frame.written`, `frame.read_back`).
At San Martino the wall stands as it does on site, facing south. The terrain
surface is written to `dtm_surface.stl` (binary); for a `poisson` surface
only the part over the domain rectangle is kept.

## Method

**Terrain.** A `height_field` is the linear interpolant of the points over
their Delaunay triangulation in (x, y), and a hex is kept when its top lies
below it at the hex's (x, y) centroid. A `poisson` surface can fold over
itself: the points are down-sampled, their normals estimated and oriented
consistently along the surface (so the underside of an overhang points
down), and a screened Poisson reconstruction (Open3D) gives a triangle mesh.
A hex is then kept when the vertical ray up from the top of its centroid's
segment crosses the mesh an odd number of times -- the top is in the rock --
and the segment down to the hex bottom crosses nothing. On a height field
this is the same rule. With `outward`, all of it happens in the frame where
the points' total least-squares plane is horizontal; the rotation is saved
in `frame.npz`.

**Grid.** The inner regions are split twice (3x3x3, then 3x3x3 again), the
outer region -- their bounding box scaled by `outer_scale`, and in x/y at least 1.5
coarse cells wider on every side, which the second split's buffer needs -- once, with the
conforming wall/corner/concave transition templates of
[`templates.py`](src/dtm_voxelization/templates.py) around each. The coarse
cell size is first chosen without building anything, from the predicted
carved count -- coarse cells plus the hexes each refined level adds, weighted
by the rock fraction of its region -- so that even the first build is near
`target_cells`; builds then rescale it by the observed carved count until it
lands within 30%. The log reports the peak memory after each stage.

Each inner region takes its own z range from the terrain over its own
rectangle, so a slope needs no single box tall enough for all of it.
Regions at different depths are refined by separate calls, which must stay 3
cells of the first split apart -- one coarse cell -- since a column can take
only one transition role over its whole height. Closer ones, intersecting
ones included, are merged into one call over the union of their footprints,
as deep as the deepest; the log says when. Where that union's outline steps,
it must step by at least 2 cells: a reentrant corner with a single cell of
run past it has no transition template, and the build refuses it.

**Cut.** A grid face belongs to a surface's voxelized image when the segment
joining the two cells that share it crosses the surface an odd number of
times. Parity is what makes the result a continuous staircase sheet rather
than a fuzzy band. Ties -- a surface lying exactly on cell centres, which is
the normal case for a flat sheet -- are broken by nudging the surface once
along a direction skew to the grid. Surfaces may be curved, need not be
aligned with the grid and may end inside it.

**Detach.** Each node on a crack gets one copy per group of incident cells
that can still reach each other without crossing a cut face. The two sides
of a crack stop sharing points, while a node at a crack tip -- where the
cells wrap around the end of the surface -- stays one point, so cracks close
at their tips. All surfaces are split together, so crossing fractures come
out right. The split fails loudly if cells across a cut face still share a
node away from a tip. In `detached.vtu`, *Warp By Vector* on `opening` opens
the cracks.

**SPEED.** The `GRIDFILE` layout: nodes, then boundary quads, then hexes,
1-based. Hexes are in VTK/Exodus order with positive Jacobians and quads are
wound outward; both are checked before writing. Quad tags, for the `.mate`
file. Hexes come first, labelled by the two surveyed planes and the case's two
outlines (see [`planes.py`](src/dtm_voxelization/planes.py); the outlines live
in `data/regions/`, X Y Z in UTM32N with the z unused): `3` the
`conglomerate` over the upper plane and `4` the `deposit` over it, each inside
its own outline; `2` the layer the planes hold between them, which runs under
both bodies; `1` everything else, outside the two outlines or under the lower
plane. Then `5`, the `back_deposit` behind the conglomerate, which is not a
body between the planes but a surface layer: it takes the top `BACK_DEPTH`
(5 m) of ground inside its outline, or the top hex where the hexes are taller
than that, over the rock and the layer between the planes but never over the
conglomerate's own top. Then the quads: `6` lateral and bottom faces
(bounding-box planes), `7` everything else on the boundary -- the carved
terrain and both sides of every crack. So the labels run 1 to 7, the rock's
five and the boundary's two, with no hole and nothing repeated -- SPEED reads quad and
hex labels out of the same column, which is why they do not share numbers. The
label rides on `grid.vtu`, `detached.vtu` and `source_mesh.vtu` as the cell
array `material`, and on `speed/<case>_materials.vtu` for the exported mesh. Tags are decided in the grid's frame; every mesh is written
in the DTM's frame.

The outlines themselves, for Rialba, are made by `python -m
dtm_voxelization.deposit_regions CASE.toml`, which writes the two the case
names: the surveyed deposit carried south onto the SS36 along the arc that
faces it (the road comes from a kmz in degrees, so this is the one step that
wants `rasterio`), and the ground behind the conglomerate out to the end of y,
closed over the conglomerate's own vertices and over the upper plane's outcrop
where its wedge still shows material 2. It writes the curves to check them on
beside the grid, draped over the terrain.

`python -m dtm_voxelization.source_mesh CASE.toml` cuts the box around the
source points out of `grid.vtu` and writes it as a mesh of its own, with the
same labels: the same cells as the big grid, a full rectangle in plan, no
transition elements inside it.

`python -m dtm_voxelization.section CASE.toml` carries the labels down to the
2D model as well: besides `domain.txt`, the outline of the section, it writes
`regions.txt` with four columns -- x, y, the material and which piece. The
pieces come from the labelling rule itself, not from the cells: on this plane
the surveyed planes are straight lines and a footprint is a run of x, so they
have straight edges and tile the domain exactly, sharing its boundary.
`regions.vtp` is the same, as polygons to look at.

## Running in a container (Apptainer)

The image carries the dependencies, Open3D included (Python 3.12), not the code: `shell.sh` bind-mounts this
repository at `/workspace`, so edits on the host take effect without a
rebuild.

```bash
source apptainer/build.sh                      # -> apptainer/dtm_voxelization.sif
source apptainer/shell.sh                      # a shell inside it, repo at /workspace
dtm-voxelization cases/rialba.toml             # inside
```

On a PBS cluster, [`pipeline.sh`](pipeline.sh) runs everything a case needs --
the pipeline, the source points, the mesh of their box, the section -- and tars
what it wrote into `output/results_<jobid>.tar.gz`, so a run is one job and one
file to fetch:

```bash
apptainer/submit.sh -- bash pipeline.sh          # output in the repo's own output/
```

`submit.sh` asks for `DTM_NCPUS` cores (32) and `DTM_MEM_GB` gigabytes (128),
and holds OpenMP, OpenBLAS and MKL to that core count: PBS gives a job its
cores but does not confine it to them.

The output folder is separately bindable, for writing results to scratch:

```bash
source apptainer/shell.sh -o /scratch/$USER/run1                       # /workspace/output -> there
source apptainer/shell.sh -- dtm-voxelization cases/rialba.toml speed  # one command and exit
source apptainer/shell.sh -b /scratch:/scratch                         # extra bind, repeatable
```

`-d` does the same for `data/`, `-a` (or `$APPTAINER_BIN`) picks the apptainer
executable, falling back to `/opt/mox/apptainer/bin/apptainer`. The container
runs with `--containall --no-home --writable-tmpfs`: only the binds are
visible, and results must land in one of them to survive. See the header of
[`build.sh`](apptainer/build.sh) for the cluster knobs (`APPTAINER_TMPDIR`,
`APPTAINER_CACHEDIR`, `--fakeroot`).

## Data

- `data/xyz/merged.xyz` -- the Rialba DTM point cloud, UTM32N minus its mean
  (527837.392605, 5082191.470488, 474.976610), z included.
- `data/surfaces/frattura_verticale_shifted.stl` -- a vertical fracture, x/y
  already in that frame, z still absolute (hence the case's translation).
- `data/xyz/san_martino.xyz.gz` -- the San Martino wall from photogrammetry,
  2,020,328 points: UTM32N minus (530019.040, 5079646.715) in x/y, z
  elevation. It is `SANMARTINO_GROUND_Qorto.las` (16.5 M points, 429 MB, which
  GitHub would not take even gzipped at 172 MB) cut to `data/regions/San
  Martino area of interest.txt`, by `python -m dtm_voxelization.las_export
  CLOUD.las cases/san_martino.toml`, which writes it here and says what to set
  the case's `origin` to. Gzipped it is 16 MB against 49, and numpy reads and
  writes that by the name alone, so a case can point at either.

## Issues

Create an [issue](https://github.com/compgeo-mox/dtm_voxelization/issues).

## License

See [license](./LICENSE).
