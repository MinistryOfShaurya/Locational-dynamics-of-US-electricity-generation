#!/usr/bin/env bash
# Full reproduction, in order:   bash run_all.sh   (about 30 minutes on a laptop, up to an hour on a slower machine)
# Needs in data_raw/: the HISDAC-US rasters (03d) and EIA Monthly Energy Review Table 7.2a (03e); see the README.
# The 02a scripts download their files if missing.
# Stops at the first script that fails and records the run in results/run_manifest.json.
# To compare with an earlier run:   python 06b_rerun_compare.py <folder with the earlier result tables>
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$(python -c 'from paths import ROOT; print(ROOT)')"     # the project folder, as every script sees it

# ---- inputs that are not downloaded ----
need() { if [ ! -e "$ROOT/$1" ]; then echo "Missing input: $1"; echo "  $2"; MISSING=1; fi; }
MISSING=0
need data_raw/mer_t0702a.csv "EIA Monthly Energy Review, Table 7.2a (net generation by source); see the README, Data sources. Needed by 03e."
if [ "$MISSING" = 1 ]; then echo "Add the file above and run again."; exit 1; fi

# P5_SKIP_03D=1 runs without the HISDAC-US rasters: 03d is skipped and 03e, 03f leave their same-year columns empty
MISSING=0
for y in 1950 1960 1970 1980 1990 2000 2010 2015; do
  need "data_raw/hisdac/BUA/BUA_$y.tif" "HISDAC-US built-up areas (Uhl and Leyk), year $y; download BUA.tar.gz from https://doi.org/10.7910/DVN/J6CYUJ and extract it into data_raw/hisdac/. Needed by 03d."
done
SKIP_03D="${P5_SKIP_03D:-0}"
if [ "$MISSING" = 1 ] && [ "$SKIP_03D" != 1 ]; then
  echo "Add the rasters above, or set P5_SKIP_03D=1 to run without 03d (same-year urban land)."; exit 1
fi

# ---- running and recording ----
step() { echo; echo "=== $1"; }
finish() { python provenance.py finish "$1" || true; }
run() {   # run one script, record its time, and stop the whole run if it fails
  local t0=$SECONDS
  if python "$1.py"; then
    python provenance.py stage "$1" ran $((SECONDS - t0))
  else
    python provenance.py stage "$1" failed $((SECONDS - t0)); finish failed
    echo; echo "FAILED: $1.py. The run stopped here; tables written by later scripts are from an earlier run, if they exist."
    echo "See results/run_manifest.json."; exit 1
  fi
}
skip() { echo "SKIPPED: $1.py ($2)"; python provenance.py stage "$1" skipped 0; }
python provenance.py start "bash run_all.sh (P5_SKIP_03D=$SKIP_03D)"

step "Pipeline 1: build the inputs"
for s in 02a_socio_county_pop 02a_socio_acs2023 02a_socio_urban_areas 02a_socio_boundaries; do run $s; done
run 01_build_plants
run 01b_plant_generation
for s in 02b_grid_dc_process_eia860m_lbnl 02b_grid_dc_process_uswtdb_uspvdb; do run $s; done

step "Pipeline 2: distance from capacity to urban areas"
run 03_component1_distance
run 03g_centroid_plants
run 03c_decomposition_historical
if [ "$SKIP_03D" = 1 ]; then
  skip 03d_same_year_footprints "P5_SKIP_03D=1"
  # 03e and 03f would read a file left by an earlier run of 03d: remove it
  if [ -e "$ROOT/data_processed/plant_footprint_distances.parquet" ]; then
    rm "$ROOT/data_processed/plant_footprint_distances.parquet"
    echo "Removed data_processed/plant_footprint_distances.parquet, written by an earlier run of 03d."
  fi
else
  run 03d_same_year_footprints
fi
run 03e_generation_weighted
run 03f_change_intervals
run 03h_urbanized_area_split

step "Pipeline 3: the interconnection queue"
run 04_queue_vs_fleet
run 04b_queue_decomposition

step "Pipeline 4: capacity against population"
run 13_extensions

step "Pipeline 5: checks"
run 03b_survivorship
run 06_validation
run 06c_location_checks       # plant coordinates against the wind, solar and OpenStreetMap records
if [ "$SKIP_03D" = 1 ]; then skip 16_further_checks "P5_SKIP_03D=1"; else run 16_further_checks; fi          # part 2 reads the 03d distances

step "Pipeline 6: electricity demand and the distance from plant to demand"
run 05a_demand_by_county
run 05b_demand_weighted_metrics
run 05e_supply_demand_distance
run 05i_haul_checks          # about 11 minutes: states left out, 200 half-samples of the plants

step "Pipeline 7: figures"
run 07_figures
run 14_supplement_figures
run 05d_figures_demand
run 14b_figure_check          # figure files against figure_manifest.csv, and the state of the caption check

finish complete
echo
python provenance.py report
