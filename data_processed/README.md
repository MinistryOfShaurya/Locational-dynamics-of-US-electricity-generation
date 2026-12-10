# data_processed/

Cleaned inputs built by Pipeline 1 (`bash run_all.sh`, or the `01_*`, `02a_*` and `02b_*` scripts).
They are rebuilt from `data_raw/` in a few minutes (about 400 MB) and are not stored here, with one exception.

`generators.csv` is stored: the unit-level fleet table, one row per generating unit, 1950–2025, with plant code, generator, fuel class, nameplate capacity, opening year, retirement year and its basis, and coordinates. `generators.parquet` holds the same table for the scripts.
