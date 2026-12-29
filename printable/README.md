# Printable building models

The STL and 3MF files were removed on December 29, 2026 because they no longer matched the current roof model. The notes below describe the files the script makes when it is run again.

One model per building (A–N, no I), in two formats with the same geometry:

- `stl/Building_X_1-200.stl`
- `3mf/Building_X_1-200.3mf` (units: millimetres)

**Scale: 1:200** (1 mm on the print = 20 cm on the building). The largest, Building L, is about 164 × 107 × 42 mm.
`Site_all_buildings_1-600.stl` / `.3mf` is every building together on a 2 mm base plate at **1:600** (about 195 × 196 mm).

Each model is a single closed, watertight solid that sits flat on the bed, with the building letter engraved
(mirrored, so it reads correctly from below) in the underside. Deck railings are printed as solid 0.8 mm walls.
One colour; no supports should be needed except under the eaves if your printer struggles with 1.5 mm overhangs.

Made from `roofs/model.json` by `tools/make_prints.py` (run `python tools/make_prints.py printable` to rebuild).
Porch strips, C10's west end, C11, D9 (was D10) and N13 are sized from ground photos: fine for a model, not for ordering materials.

3D shapes measured from Google 3D imagery (© Google) and OpenStreetMap data (© OpenStreetMap contributors).
