# Power plants and cities: Locational dynamics of US electricity generation, 1970–2025

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-2b6cb0?style=for-the-badge" alt="MIT License"></a>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/Python-3.13-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.13"></a>
  <img src="https://img.shields.io/badge/units-39%2C078-555555?style=for-the-badge" alt="39,078 generating units">
</p>

<p align="center">
  <img src="assets/poster.png" alt="Line drawing of a city on the left and power plants on the right, linked by a transmission line that carries power back to the city. A closed plant stands next to the city, while nuclear, coal, solar and wind plants stand farther away, over a faint outline of the contiguous US. An arrow labelled Outward Shift runs from the city out to the distant plants." width="900">
</p>

<p align="center"><em>Replication code and data for measuring locational dynamics of US power generating capacity.</em></p>

---

## Main Findings

| | 1970 | 2025 | File |
|---|---|---|---|
| Mean distance from capacity to the nearest urban area (≥50,000 people) | 20.4 km | 32.2 km | `results/c1_capacity_weighted_metrics.csv` |
| Same, capacity-weighted median | 1.7 km | 17.2 km | `results/c1_median_and_storage.csv` |
| Same, without hydro | 13.9 km | 30.7 km | `results/c1_capacity_weighted_metrics.csv` |
| Same, weighted by the electricity each unit produces | 20.9 km | 31.3 km | `results/c1_generation_weighted_series.csv` |
| Distance to the Census urbanized areas of each census (about three-fifths of the fall is from newly designated areas) | 33.3 km (1990) | 26.0 km (2010) | `results/c1_same_year_footprints.csv`, `results/c1_urbanized_area_split.csv` |
| Distance to the built-up urban land of the same year, two rules for urban land | 38.4–51.8 km | 23.1–29.4 km (2010) | `results/c1_same_year_footprints.csv` |
| Distance when it opened, to the urbanized areas of its census: capacity added in the 1990s, and in 2020–2025 | 24.1 km (1990s) | 42.3 km (2020–2025) | `results/c1_distance_at_opening.csv` |
| Least distance from the year's output to the year's demand, within interconnections (a modelled minimum, not observed power flows) | 97 km | 106 km (124 km in 1990) | `results/c1_supply_demand_distance.csv`, `results/c1_haul_states_and_half_samples.csv` |
| Plants' shift minus residents' shift since 1970 (`relative_shift` in the files) | | 14.5 km (19.6 km without hydro) | `results/c1_relative_shift.csv` |
| Share of the fall in proximity that comes from fleet change (plants opening and closing) | | about 80% | `results/c1_plants_vs_people.csv` |
| Plants' shift minus the shift of modelled electricity demand since 1970 | | 12.0 km | `results/c1_demand_weighted_metrics.csv` |
| Mean distance counting plants, not megawatts: all plants (plants of 20 MW or more) | 43.2 km (27.3 km) | 29.7 km (39.1 km) | `results/validation_sensitivity.csv` |

<p align="center">
  <img src="figures/fig02_distance_to_urban_by_fuel.png" alt="Distance to the nearest urban area by fuel" width="46%">
  <img src="figures/fig21_relative_shift.png" alt="Mean distance from capacity and from residents to the nearest urban area" width="46%">
</p>
<p align="center"><sub>Left: distance from capacity to the nearest urban area, by fuel (paper Figure 3). Right: capacity against population since 1970 (paper Figure 5).</sub></p>

---

## 1. System Requirements

### Software Dependencies

| Package | Version | Used for |
|---|---|---|
| Python | 3.13 | runtime |
| numpy | 2.5.3 | arrays |
| pandas | 3.0.5 | tables |
| geopandas | 1.2.0 | spatial data |
| shapely | 2.2.0 | geometry |
| pyproj | 3.8.0 | projections and geodesic distances |
| pyogrio | 0.13.0 | reading GeoPackage, GeoJSON and zipped shapefiles |
| scikit-learn | 1.9.1 | nearest-neighbour search (BallTree) |
| scipy | 1.18.1 | connected urban patches, nearest-neighbour search |
| rasterio | 1.5.2 | HISDAC-US built-up rasters |
| POT | 0.9.7 | optimal transport: least distance from output to demand |
| matplotlib | 3.11.2 | figures |
| openpyxl, xlrd | 3.1.5, 2.0.2 | EIA and Census Excel files (.xlsx, .xls) |
| pyarrow | 26.0.1 | Parquet files |
| requests | 2.34.2 | fetching the Census files that are missing from `data_raw/` |

Pinned versions are in [`requirements.txt`](requirements.txt).

### Tested On

| OS | Version |
|----|---------|
| macOS | 27 (arm64) |
| Linux | Ubuntu 24.04 (x86_64) |

With Python 3.13, full run from raw data on each.

### Hardware

- A normal laptop. No GPU needed.
- Internet is needed on the first run only if a Census file is missing from `data_raw/socio/` (two large files, about 300 MB together, and a few small record layouts and table shells).
- Everything else is in this folder, including the eight HISDAC-US built-up layers that `03d` reads (48 MB in `data_raw/hisdac/BUA/`).

---

## 2. Installation Guide

### Instructions

```bash
# 1. Create an environment
conda create -n power_plants python=3.13 -y
conda activate power_plants

# 2. Install the packages, from this folder
pip install -r requirements.txt
```

No paths need editing. The scripts find the project folder by themselves (see `paths.py` if your data live somewhere else).

---

## 3. Demo

Nothing to run for a quick look. Every number and figure of the paper is already in this folder:

| Folder | Contents |
|--------|----------|
| `results/` | The result tables (CSV), one or more per analysis step |
| `figures/` | Every figure of the paper and the supplement, as PNG |

To make them yourself, run the full reproduction below.

---

## 4. Instructions for Use

### Full Reproduction

Run from this folder:

```bash
bash run_all.sh
```

This one command runs the seven pipelines in order, from the raw files to every table and figure. Later steps read the outputs of earlier ones, keep the order if you run scripts one by one.

`run_all.sh` stops if a script fails. It saves the Python and package versions, script timings, skipped scripts, and any missing output tables in `results/run_manifest.json`. At the end, it records a SHA-256 checksum for each input file in `results/run_inputs.csv`.

Before starting, it checks for the inputs that would need a manual download if missing (they come with this folder). Only the HISDAC-US rasters are optional. To run without them, use `P5_SKIP_03D=1 bash run_all.sh`. This skips `03d` and `16` and leaves the same-year columns in `03e` and `03f` empty.

#### Pipeline 1: Build the inputs

Cleans the raw files into `data_processed/`.

| Script | What it does |
|---|---|
| `02a_socio_county_pop.py` | County population 1950–2020 assigned to 2020 county codes, and county population centres. Boundaries are not converted, so a county created later (six in the contiguous US since 1970) has no population for the years before it |
| `02a_socio_acs2023.py` | Tract and county profiles from the 2019–23 American Community Survey |
| `02a_socio_urban_areas.py` | 2020 and 2010 Census urban areas |
| `02a_socio_boundaries.py` | County and state boundaries |
| `01_build_plants.py` | **Builds the US generating fleet unit by unit, 1950–2025.** Every EIA-860 file from 1990 to 2025 is one observation of each unit, retired units included. Each unit carries the fuel and capacity listed nearest to each year. Every join of two records into one unit is listed for review (`validation_link_review_queue.csv`, `validation_link_review_summary.csv`), and some are marked to check first (`check_first`) |
| `01b_plant_generation.py` | Plant net generation, 2005–2025, for generation weighting |
| `02b_grid_dc_process_eia860m_lbnl.py` | Planned units (EIA-860M) and the interconnection queue (LBNL) |
| `02b_grid_dc_process_uswtdb_uspvdb.py` | Wind turbine and solar databases |

#### Pipeline 2: Distance from capacity to urban areas

| Script | What it does | Outputs |
|---|---|---|
| `03_component1_distance.py` | Capacity-weighted distance to the nearest urban area, people within 50 km of each megawatt, residents' distance to the nearest plant. Ranges from resampling the plants (2.5th to 97.5th percentile) | `c1_capacity_weighted_metrics.csv`, `c1_generation_weighted_metrics.csv`, `c1_people_to_plants.csv` |
| `03g_centroid_plants.py` | Plants with no coordinates in any file (placed at the population centre of their county): share of capacity and of plants, and the resident distance with and without them | `c1_centroid_plants.csv`, `c1_resident_distance_bounds.csv` |
| `03c_decomposition_historical.py` | Kitagawa split into fuel mix and siting within fuels (a fuel under 0.1% of capacity in either year counts in the mix term only), counterfactuals, test against each census year's own cities | `c1_decomposition.csv`, `c1_counterfactual_series.csv`, `c1_historical_geography.csv`, `c1_fuel_shares_and_means.csv`, `c1_decomposition_groupings.csv` |
| `03d_same_year_footprints.py` | Same distance against each year's own urban land: built-up land from HISDAC-US, Census urbanized areas of each census from 1990, fixed city centres and the edges of the largest cities | `c1_same_year_footprints.csv`, `c1_same_year_decomposition.csv`, `c1_footprint_calibration.csv`, `c1_footprint_calibration_by_year.csv`, `c1_footprint_patch_size.csv` |
| `03e_generation_weighted.py` | The series weighted by electricity produced (nameplate × capacity factor of the fuel in its state and year), checked against plant output for 2005–2025. State factors above one are listed. As a check, fossil output is also shared among states by the generation plants reported in place of the fuel they burned | `c1_generation_weighted_series.csv`, `c1_generation_decomposition.csv`, `c1_capacity_factors.csv`, `c1_capacity_factors_state.csv`, `c1_capacity_factors_above_one.csv`, `c1_reported_fossil_coverage.csv`, `c1_generation_weighted_reported_fossil.csv` |
| `03f_change_intervals.py` | Ranges for changes between years (plants resampled, the same draw in both years, 2.5th to 97.5th percentile) | `c1_change_intervals.csv` |
| `03h_urbanized_area_split.py` | The fall in distance against the Census urbanized areas of 1990, 2000 and 2010 in the contiguous US, split between growth of existing areas and newly designated ones. Also the main results against two other fixed references, the capacity-weighted median and the mean without storage | `c1_urbanized_area_split.csv`, `c1_reference_checks.csv`, `c1_median_and_storage.csv` |

#### Pipeline 3: The interconnection queue

| Script | What it does | Outputs |
|---|---|---|
| `04_queue_vs_fleet.py` | Queue requests and planned units against today's fleet: residents within 25 km and distance to the nearest urban area | `c1_queue_vs_fleet.csv`, `c1_queue_large_counties.csv`, `c1_eia860m_planned_metrics.csv` |
| `04b_queue_decomposition.py` | Queue against fleet, split into resource mix and siting within resources. Gas, solar, wind and storage requests by the year they entered the queue. In both queue scripts a hybrid request takes the class of its first resource (`queue_class` in `common.py`) | `c1_queue_decomposition.csv`, `c1_queue_by_request_year.csv` |

#### Pipeline 4: Capacity against population

| Script | What it does | Outputs |
|---|---|---|
| `13_extensions.py` | Plants' shift minus residents' shift, with the shares of capacity and of residents inside a 2020 urban area, plants-vs-people (Shapley) split, barycentre | `c1_relative_shift.csv`, `c1_plants_vs_people.csv`, `c1_barycentre.csv` |

#### Pipeline 5: Checks

| Script | What it does | Outputs |
|---|---|---|
| `03b_survivorship.py` | Fleet capacity against EIA's published totals, like with like (utility units against the utility-only series before 1989), what the shortfall would do to the headline, and the non-utility capacity of 1970 | `validation_capacity_vs_eia.csv`, `validation_coverage_like_for_like.csv`, `validation_nonutility_1970.csv` |
| `06_validation.py` | Second method (tracts, geodesic distance to the nearest urban area), record checks with the list of flagged records, the spot-check sample and the state of its review, sensitivity tests, comparison with Cirillo et al. (1977) | `validation_*.csv` |
| `06c_location_checks.py` | Plant coordinates against records that do not come from EIA: wind plants against the US Wind Turbine Database, solar plants against the US Large-Scale Solar Photovoltaic Database, and the plants of 1970 against the power plants mapped in OpenStreetMap (matched by EIA code). Lists 120 unmatched plants of 1970 for a check by hand, and recalculates the 1970 mean with the corrected locations recorded in `review/location_review.csv` | `validation_location_wind_solar.csv`, `validation_location_wind_solar_summary.csv`, `validation_location_osm_1970.csv`, `validation_location_osm_1970_summary.csv`, `validation_location_sample_1970.csv`, `validation_location_recalc_1970.csv` |
| `16_further_checks.py` | Nineteen checks: the within-fuel term split into units that opened, retired, changed fuel class or operated in both years; capacity outside the urban land of its own year but inside a 2020 urban area; requests of 2000–2019 that reached operation, by distance band; ranges with whole states resampled; distance of each unit when it opened and now; a retirement model with age, size, fuel, state and distance (intervals by plant); coordinate error (plants moved by the differences between the 2013 and 2025 plant files, 100 draws); population moved within counties with the built-up land of each year; residents near capacity from census tracts; plants of 50 MW or more by fuel; the queue against recent additions, with completed requests by the year they came online; relabels the joining rules may have missed; one range from five sources of uncertainty together; capacity whose imputed retirement year could move; the main result without joined units and without plants with a flagged coordinate; the queue counted step by step, split by component and placed at estimated sites; counts used in the text (units without a location, residents' distance with other plant sizes, fuel-mix terms measured from the fleet mean); the fleet of 2000 taken directly from the two generator files of that year that the build does not read; plants under 1 MW, the entry limit of the fixed-distance series and the coal units opened at new plant codes | `c1_within_fuel_split.csv`, `c1_urban_growth_around_plants.csv`, `c1_queue_completion_by_distance.csv`, `c1_change_intervals_by_state.csv`, `c1_distance_at_opening.csv`, `c1_retirement_model.csv`, `c1_coordinate_error.csv`, `c1_population_placement.csv`, `c1_residents_near_capacity.csv`, `c1_large_plants_by_fuel.csv`, `c1_queue_vs_recent_additions.csv`, `c1_missed_relabels.csv`, `c1_change_combined_range.csv`, `c1_imputed_retirement_gaps.csv`, `c1_change_without_joined_or_flagged.csv`, `c1_queue_count_steps.csv`, `c1_queue_components.csv`, `c1_queue_site_reweighted.csv`, `c1_queue_without_county.csv`, `c1_queue_gap_split.csv`, `c1_units_without_location.csv`, `c1_resident_distance_checks.csv`, `c1_mix_terms_from_mean.csv`, `c1_fleet_2000_direct_check.csv`, `c1_plants_under_1mw.csv`, `c1_fixed_distance_entry_limit.csv`, `c1_coal_new_plant_codes.csv` |

#### Pipeline 6: Electricity demand and the distance from plant to demand

Electricity is not only used where people live, factories, mines and offices use lot of it too. Here we build county electricity demand for 1960–2024, redo the population measures with demand as weight, and measure the least distance plant output has to travel to reach demand.

| Script | What it does | Outputs |
|---|---|---|
| `05a_demand_by_county.py` | County electricity demand by customer class, 1960–2024: state sales by class (EIA SEDS) shared to counties by population, industrial sales by manufacturing and mining employment (County Business Patterns). Checked against reported zone loads (PJM, MISO, CAISO, 2019–2023), the change in zone loads (CAISO 2000–2023, PJM 2019–2023, also with each PJM zone left out in turn), and each state's net interstate electricity flow. The PJM change starts in 2019 because the workbook's own growth rates for 2019 disagree with the change in its zone totals, which they match in every other year (`validation_pjm_growth_field.csv`) | `data_processed/county_demand_1960_2024.parquet`, `validation_demand_zone_loads.csv`, `validation_demand_zone_trends.csv`, `validation_demand_zone_trends_loo.csv`, `validation_pjm_growth_field.csv`, `validation_state_flows.csv` (and `_detail` files) |
| `05b_demand_weighted_metrics.py` | The population-based measures with total, residential, commercial or industrial demand as the weight, and the plants-versus-demand split | `c1_demand_weighted_metrics.csv`, `c1_demand_plants_vs_demand.csv` |
| `05e_supply_demand_distance.py` | Least distance from plant output to county demand (optimal transport within interconnections, with national, NERC and balancing-authority checks), by interconnection and by fuel. For 1970, 1980 and 1990 the estimated output is compared with the output utilities reported plant by plant (Form EIA-759), the fuel classes of the fleet with the fuels they reported, and the capacity the form lists for 1970 and 1980 with the capacity of the fleet. The least distance is repeated with fossil output shared by reported generation, with both orderings of the split | `c1_supply_demand_distance.csv`, `c1_supply_demand_by_region.csv`, `c1_supply_demand_plants_vs_demand.csv`, `c1_supply_demand_by_fuel.csv`, `c1_reported_output_1970_1990.csv`, `c1_reported_output_plants_not_matched.csv`, `c1_reported_fuels_1970_1990.csv`, `c1_reported_capacity_1970_1980.csv`, `c1_supply_demand_reported_fossil.csv`, `c1_supply_demand_reported_fossil_split.csv`, `figures/fig29_supply_demand_separation` |
| `05i_haul_checks.py` | Checks on the least distance: capacity factors averaged over five years; each change split into siting, utilisation and demand, and into the fleet and demand, under three rules for a state capacity factor above one and two rules for a state and fuel with no factor in the other year; ranges of each change with whole states left out in turn and with 200 half-samples of the plants (the longest step); other demand surfaces and capacity factors, with the 1990–2025 change split into the fleet and demand under each; a fleet for 2030 from the retirements dated in the 2025 EIA-860 file, units that opened in 2026, planned units and the queue (with and without requests that propose a year after 2030 or none) | `c1_haul_averaged_factors.csv`, `c1_haul_three_way.csv`, `c1_haul_three_way_factor_rules.csv`, `c1_haul_factors_above_one.csv`, `c1_haul_factors_missing.csv`, `c1_haul_states_and_half_samples.csv`, `c1_haul_variants.csv`, `c1_haul_variants_fleet_demand.csv`, `c1_haul_2030.csv` |
| `05d_figures_demand.py` | Figures for this pipeline | `figures/fig27_distance_to_demand`, `figures/supp/S21_zone_trends_pjm.png` |

#### Pipeline 7: Figures

| Script | Outputs |
|---|---|
| `07_figures.py` | `figures/fig*.png` |
| `14_supplement_figures.py` | `figures/supp/` (map atlas) and the remaining paper figures |
| `14b_figure_check.py` | Checks the figure files against `figure_manifest.csv`: `results/validation_figure_captions.csv` |

The figure scripts also write a PDF (vector) next to each PNG when you run them. `figstyle.py` holds the page widths (90, 140 and 190 mm) and the finishing: no gridlines, a letter on each panel, no title and no notes in the image (they are in the captions, and the text taken off is kept in `figures/figure_text_removed.csv`).

### Expected Run Time (Full Reproduction)

**Expected run time for our code:** about 35 minutes on a laptop. Three steps take most of it: `05i` (the least distance with states left out, half-samples of the plants and other demand surfaces), about 14 minutes; `05e` (optimal transport), about 6 minutes; and `16` (further checks), about 3 minutes.

### Option to compare your run with our results

Copy the tables first, run, then compare:

```bash
cp -r results results_shipped
bash run_all.sh
python 06b_rerun_compare.py results_shipped
```

`run_all.sh` does not do this comparison itself, it needs the tables of an earlier run. The script compares the file list, columns, row counts and every cell as written in the file (`001` and `1` count as different). Text and whole-number columns must match exactly, decimal columns within a tolerance (relative 1e-9 by default, change it with `--rtol` and `--atol`). It prints a table, exits with status 1 if any table differs or is missing, and writes `results/validation_rerun.csv` and `results/rerun_check.json`.

Matching tables only tell that the code gives the same result again. For checks of the data itself see Pipeline 5 and Review records.

### Tests

```bash
python tests/test_common.py
```

`tests/test_common.py` tests the shared helpers (distances, sums within a radius, weighted medians, units operating in a year, fuel and queue classes, generator IDs) and one rule of the generator joins: a joined unit never has two records in the same EIA file. The join test reads `data_processed/unit_panel.parquet` and is skipped until `01_build_plants.py` has run. With pytest installed (it is not in `requirements.txt`), `python -m pytest tests` runs the same tests.

What to expect: on another machine most tables agree within the tolerance but are not identical (differences near 1e-12, from the order of floating-point sums). One table can differ more, `c1_supply_demand_by_fuel.csv`. The least total distance is the same, but more than one assignment of output to demand gives it, and a fuel's mean distance differed by up to 0.9 km between our macOS and Linux runs.

### Review records

Scripts only list records for checking (in `results/`). What a person found is written by hand in `review/`, no script writes there.

Three lists are reviewed so far: the spot check, the 160 joins to check first and the 120 plants of 1970. For the spot check we checked all 30 plants of the sample against satellite imagery at the coordinates, the Census county at that point and the EIA generator inventories. For 18 the imagery supports the location. 16 of them are accepted, the other 2 stay unresolved because the pin falls in the next county. 1 is rejected (Poston, its coordinates are only the county centre). The remaining 11 are unresolved too, the imagery at the pin does not clearly show the plant. Of the 160 joins, 134 are accepted, 22 are unresolved and 4 are rejected. The join rules were corrected after that, and 157 of the 160 are still in the list. Of the 120 plants, 87 are accepted, 31 are rejected and 2 are unresolved, and for 27 of them the decision rests on a screen of documents because the imagery did not settle it. One of the 120 (Colfax) does not count as operating in 1970 anymore, the list in `results/` holds the other 119. The flagged records, the figure captions and the other joins are not checked by anyone yet and stay `unreviewed`.

| List (`results/`) | Checked by a person | Decisions (`review/`) | Used by |
|---|---|---|---|
| `validation_spotcheck_sample.csv`, 30 plants drawn at random (state in `validation_spotcheck_review.csv`) | 30 of 30 | `spotcheck_review.csv` | `06_validation.py` |
| `validation_anomalies.csv`, records flagged by the checks | 0 of 262 | `anomaly_review.csv` | `06_validation.py` |
| `validation_link_review_queue.csv`, every join of two generator records (`check_first` marks the reviewed ones) | 157 of 1,180 | `generator_link_review.csv` | `01_build_plants.py`: a rejected join is not made |
| `validation_figure_captions.csv`, every figure with the hash of its file | 0 of 36 | `figure_caption_review.csv` | `14b_figure_check.py` |
| `validation_location_sample_1970.csv`, plants of 1970 that no outside inventory places | 119 of 119 | `location_review.csv` | `06c_location_checks.py`: a corrected location recalculates the 1970 mean (`validation_location_recalc_1970.csv`) |

Columns and how to add a check: `review/README.md`.

### Where each figure and table in the paper comes from

`figure_manifest.csv` is the record of the figures: for each file, the number it carries in the paper, the script that draws it and the result tables it reads. If the paper is renumbered only the manifest changes, the file names stay.

| Paper | File |
|---|---|
| Figure 1, Figures S1–S4 | Method diagrams (drawn, not computed) |
| Figure 2 | `figures/fig26_new_capacity_by_distance.png` |
| Figure 3 | `figures/fig02_distance_to_urban_by_fuel.png` |
| Figure 4 | `figures/fig19_decomposition.png` |
| Figure 5 | `figures/fig21_relative_shift.png` |
| Figure 6 | `figures/fig03_three_distance_views.png` |
| Figure 7 | `figures/fig20_historical_geography.png` |
| Figure 8 | `figures/fig33_change_by_reference.png` |
| Figure 9 | `figures/fig29_supply_demand_separation.png` |
| Figure 10 | `figures/fig06_queue_vs_fleet.png` |
| Figure S5 | `figures/fig01_fleet_maps.png` |
| Figures S6–S11 | `figures/supp/S01_decades_coal.png` … `S06_decades_solar.png` |
| Figure S12 | `figures/supp/S14_distance_bands.png` |
| Figure S13 | `figures/supp/S15_fleet2025_by_vintage.png` |
| Figure S14 | `figures/supp/S20_county_pop_change.png` |
| Figure S15 | `figures/fig17_generation_weighted.png` |
| Figure S16 | `figures/fig04_capacity_share_bands.png` |
| Figure S17 | `figures/fig05_vintage_heatmap.png` |
| Figure S18 | `figures/fig07_queue_maps.png` |
| Figure S19 | `figures/fig15_survivorship.png` |
| Figure S20 | `figures/fig16_sensitivity.png` |
| Figure S21 | `figures/supp/S21_zone_trends_pjm.png` |
| Figure S22 | `figures/fig30_footprint_sensitivity.png` |
| Figure S23 | `figures/fig22_cdf_capacity_population.png` |
| Figure S24 | `figures/fig23_plants_vs_people.png` |
| Figure S25 | `figures/fig27_distance_to_demand.png` |
| Table 1, Table S55 | `c1_capacity_weighted_metrics.csv`, `c1_resident_distance_bounds.csv`, `c1_generation_weighted_series.csv`, `c1_people_to_plants.csv`, `c1_relative_shift.csv` |
| Table S54, Table S6 | `c1_decomposition.csv` |
| Table S2 | `validation_capacity_vs_eia.csv` |
| Tables S3, S4 | `c1_capacity_weighted_metrics.csv` (`kind` = vintage / stock) |
| Table S5 | `validation_sensitivity.csv` |
| Table S7 | `validation_cirillo_check.csv` |
| Table S8 | `c1_barycentre.csv` |
| Table S9 | `validation_demand_zone_loads.csv`, `validation_demand_zone_trends.csv`, `validation_demand_zone_trends_loo.csv`, `validation_pjm_growth_field.csv` |
| Table S10 | `c1_demand_weighted_metrics.csv`, `c1_demand_plants_vs_demand.csv` |
| Table S11 | `validation_state_flows.csv` |
| Table S12 | `c1_change_intervals.csv` |
| Table S13 | `c1_same_year_footprints.csv`, `c1_footprint_calibration.csv` |
| Table S14 | `c1_generation_weighted_series.csv`, `c1_generation_decomposition.csv` |
| Table S15 | `c1_supply_demand_distance.csv`, `c1_supply_demand_by_region.csv`, `c1_supply_demand_plants_vs_demand.csv`, `c1_supply_demand_by_fuel.csv` |
| Table S16 | `validation_fleet_reconstruction.csv`, `validation_link_placebo.csv` |
| Tables S17, S18 | `c1_centroid_plants.csv`, `c1_resident_distance_bounds.csv` |
| Table S19 | `validation_coverage_like_for_like.csv` |
| Table S20 | `c1_footprint_calibration_by_year.csv` |
| Tables S21–S23 | `c1_haul_averaged_factors.csv`, `c1_haul_states_and_half_samples.csv`, `c1_haul_three_way.csv` |
| Tables S24, S25 | `c1_queue_decomposition.csv`, `c1_queue_by_request_year.csv` |
| Tables S26, S27 | data sources and evidence behind each result (text tables; see Data sources below) |
| Table S28 | `c1_urbanized_area_split.csv` |
| Table S29 | `c1_decomposition_groupings.csv` |
| Table S30 | `c1_reference_checks.csv` |
| Table S31 | `c1_within_fuel_split.csv` |
| Table S32 | `c1_urban_growth_around_plants.csv` |
| Table S33 | `c1_queue_completion_by_distance.csv` |
| Table S34 | `c1_change_intervals_by_state.csv` |
| Table S35 | `c1_haul_variants.csv` |
| Table S36 | `c1_distance_at_opening.csv` |
| Table S37 | `c1_change_combined_range.csv`, `c1_coordinate_error.csv` |
| Table S38 | `c1_retirement_model.csv` |
| Table S39 | `c1_population_placement.csv` |
| Table S40 | `c1_residents_near_capacity.csv` |
| Table S41 | `c1_large_plants_by_fuel.csv` |
| Table S42 | `c1_queue_vs_recent_additions.csv` |
| Table S43 | `c1_haul_2030.csv` |
| Table S44 | `c1_missed_relabels.csv` |
| Table S45 | `c1_imputed_retirement_gaps.csv` |
| Table S46 | `c1_capacity_factors_above_one.csv` |
| Table S47 | `c1_haul_three_way_factor_rules.csv`, `c1_haul_factors_above_one.csv` |
| Table S48 | `c1_reported_output_1970_1990.csv`, `c1_reported_output_plants_not_matched.csv` |
| Table S49 | `c1_reported_fuels_1970_1990.csv` |
| Table S50 | `c1_reported_capacity_1970_1980.csv` |
| Table S51 | `c1_haul_three_way_factor_rules.csv`, `c1_haul_factors_missing.csv` |
| Table S52 | `c1_haul_variants_fleet_demand.csv` |
| Section S9.21 (text) | `c1_change_without_joined_or_flagged.csv` |
| Section S9.23 (text) | `validation_location_wind_solar_summary.csv`, `validation_location_osm_1970_summary.csv`, `validation_location_sample_1970.csv`, `validation_location_recalc_1970.csv` |
| Section S7.3 (text) | `c1_reported_fossil_coverage.csv`, `c1_generation_weighted_reported_fossil.csv`, `c1_supply_demand_reported_fossil.csv`, `c1_supply_demand_reported_fossil_split.csv` |
| Sections S7.2, S7.5, S9.4, S9.14, S9.18, S10.1, S10.5 and S10.6 (text) | `c1_footprint_patch_size.csv`, `c1_units_without_location.csv`, `c1_coal_new_plant_codes.csv`, `c1_resident_distance_checks.csv`, `c1_fleet_2000_direct_check.csv`, `c1_plants_under_1mw.csv`, `c1_fixed_distance_entry_limit.csv`, `c1_mix_terms_from_mean.csv` |
| Text under Tables S24 and S42 | `c1_queue_without_county.csv`, `c1_queue_gap_split.csv`, `c1_queue_count_steps.csv`, `c1_queue_components.csv`, `c1_queue_site_reweighted.csv` |
| Table S5 (rows without storage and for the median), Table 1 (median) | `c1_median_and_storage.csv`, `c1_capacity_weighted_metrics.csv` |

All result files are in `results/`. `figures/supp/` also holds regional close-up maps (S07–S12) that are not in the paper.

---

## Directory Structure

```
.
├── run_all.sh                # Runs everything in order and records the run (results/run_manifest.json)
├── paths.py                  # Where the project lives (found automatically)
├── common.py                 # Shared helpers: fuel classes and colours, distance functions
├── figstyle.py               # How figures are finished and saved
├── provenance.py             # Code version, software and input hashes for the run record
├── review_records.py         # Reads the review tables
├── 01_*.py, 02*_*.py         # Pipeline 1: build the inputs
├── 03*_*.py, 04*_*.py, 13*_*.py  # Pipelines 2–4: the analysis
├── 03b_*.py, 06_*.py, 06c_*.py, 16_*.py  # Pipeline 5: checks
├── 05*_*.py                  # Pipeline 6: electricity demand and plant-to-demand distance
├── 07_figures.py, 14*_*.py   # Pipeline 7: figures and the figure check
├── 06b_rerun_compare.py      # Optional: compare your run with an earlier set of tables
│
├── data_raw/                 # Source files, as downloaded (see Data Sources)
├── data_processed/           # Built by Pipeline 1; only the unit-level fleet table (generators.csv) is stored
├── results/                  # Result tables behind every number in the paper
├── figures/                  # Paper and supplement figures (PNG)
│   └── supp/                 # Supplementary map atlas
├── review/                   # What a person checked against a source (never written by a script)
├── tests/                    # Tests of the shared helpers and the generator joins
├── figure_manifest.csv       # Each figure file: number in the paper, script, tables read
├── assets/                   # Fonts used in the figures
├── requirements.txt          # Pinned Python dependencies
└── LICENSE
```

---

## Data Sources

All sources are public.

### Power plants: `data_raw/eia860_2025/`, `eia860_hist/`, `eia860a/`, `eia860b/`, `eia923/`, `eia759/`, `eia860m/`, `mer_t0707a.csv`, `mer_t0702a.csv`

| Item | Description | Source |
|---|---|---|
| `eia860_2025/` | EIA-860 2025 final: every unit operating, planned or retired, and plant coordinates | https://www.eia.gov/electricity/data/eia860/ |
| `eia860_hist/e2001 … e2024/` | EIA-860 releases of 2001, 2005, 2008, 2010, 2013, 2016, 2019, 2022 and 2024: each is one observation of every unit (fuel, nameplate, status), with retired-unit records and the coordinates of plants since dropped | same page, archive |
| `eia860a/`, `eia860b/` | EIA-860A (utilities, 1990–1997) and EIA-860B (non-utilities, 1998): one observation of every unit per file, and units retired before 2001 | same page, archive |
| `eia923/` | Plant net generation (EIA-906/920 for 2005, EIA-923 for 2010–2025) | https://www.eia.gov/electricity/data/eia923/ |
| `eia759/f7591970u.xls`, `f7591980u.xls`, `f7591990u.xls` | Form EIA-759, monthly utility plant files for 1970, 1980 and 1990: net generation reported by each utility plant, for the check of estimated output | https://www.eia.gov/electricity/data/eia923/eia906u.php |
| `eia860m/october_generator2026.xlsx` | Monthly generator inventory: planned units and retirement records | https://www.eia.gov/electricity/data/eia860m/ |
| `mer_t0707a.csv` | EIA Monthly Energy Review Table 7.7a: published capacity totals, for the coverage check | https://www.eia.gov/totalenergy/data/browser/csv.php?tbl=T07.07A |
| `mer_t0702a.csv` | EIA Monthly Energy Review Table 7.2a: net generation by source since 1949, for the capacity factors | https://www.eia.gov/totalenergy/data/browser/csv.php?tbl=T07.02A |

### Population and places: `data_raw/census/`, `data_raw/socio/`

| Item | Description | Source |
|---|---|---|
| `census/cencounts.csv` | County population 1900–1990 | https://data.nber.org/census/population/cencounts/cencounts.csv |
| `census/CenPop20*_Mean_*.txt` | County and tract population centres, 2010 and 2020 | https://www2.census.gov/geo/docs/reference/cenpop2020/ |
| `socio/popest/` | County population estimates 1970–2020 (intercensal) | https://www2.census.gov/programs-surveys/popest |
| `socio/urban_areas/` | 2020 and 2010 Census urban areas and their population lists; urbanized areas of 1990 and 2000 (`ua99_d00_shp.zip` and the 1990 file) | https://www2.census.gov/geo/tiger/ |
| `hisdac/BUA/BUA_1950.tif` … `BUA_2015.tif` (the eight layers used, stored; the full archive is `BUA.tar.gz` at the link) | HISDAC-US built-up areas, 250 m grid, every five years (Uhl and Leyk) | https://doi.org/10.7910/DVN/J6CYUJ |
| `socio/tiger/` | County and state boundaries (2020) | https://www2.census.gov/geo/tiger/ |
| `socio/gazetteer/` | County and tract land areas | https://www2.census.gov/geo/docs/maps-data/data/gazetteer |
| `socio/acs2023/` | American Community Survey 2019–2023 5-year tables | https://www2.census.gov/programs-surveys/acs/summary_file/2023/table-based-SF |

Two files are over 100 MB and are downloaded on the first run if they are missing: `socio/popest/cc-est2020int-alldata.csv` and `socio/acs2023/acsdt5y2023-b17001.dat`.

### Queue, wind and solar: `data_raw/lbnl/`, `uswtdb/`, `uspvdb/`

| Item | Description | Source |
|---|---|---|
| `lbnl/lbnl_ix_queue_data_file_thru2025.xlsx` | Interconnection queue to the end of 2025 | LBNL *Queued Up* 2026: https://emp.lbl.gov/queues |
| `uswtdb/csv/` | US Wind Turbine Database V9.1 | https://energy.usgs.gov/uswtdb/ |
| `uspvdb/gj/` | US Large-Scale Solar Photovoltaic Database v4.0 | https://energy.usgs.gov/uspvdb/ |

### Plant locations from OpenStreetMap: `data_raw/osm/`

| Item | Description | Source |
|---|---|---|
| `osm/us_power_plants.geojson` | Every feature tagged `power=plant` in the contiguous US (24–50° N, 125–66° W), exported as GeoJSON from the Overpass API with overpass-turbo (`nwr["power"="plant"](24.0,-125.0,50.0,-66.0); out tags center;`), for the location check of the 1970 plants | © OpenStreetMap contributors, https://www.openstreetmap.org/copyright |

### Electricity demand: `data_raw/eia_seds/`, `cbp/`, `zone_loads/`

| Item | Description | Source |
|---|---|---|
| `eia_seds/use_all_phy.csv`, `use_all_btu.csv`, `codes.csv` | State Energy Data System, 1960–2024: electricity sales by customer class, and net interstate flows | https://www.eia.gov/state/seds/ |
| `cbp/cbp86co.zip` … `cbp19co.zip` | County Business Patterns, 1986, 1990, 2000, 2010 and 2019: manufacturing and mining employment (read from the zip files) | https://www.census.gov/programs-surveys/cbp.html |
| `zone_loads/{PJM,MISO,CAISO,ERCOT}/02_load_by_zone_and_class.xlsx`, `zone_loads/county_to_iso_or_city.csv` | Annual load by zone and customer class, and the share of each county in each zone, from Feng and You's Data-Center-Equality v1.0.0. The ERCOT file has no reported totals for 2019–2023, so the check uses PJM, MISO and CAISO | https://doi.org/10.5281/zenodo.23019736 |

---

## License

The code is released under the [MIT License](LICENSE).

The data come from public sources, and their own terms apply. Users are solely responsible for complying with the terms and conditions that apply to the data they use.

Here, EIA, Census and USGS data are US government works, and so are SEDS and County Business Patterns. The zone-load files come from Feng and You's Data-Center-Equality repository under the MIT License (notice in `data_raw/zone_loads/LICENSE_Data-Center-Equality.txt`). The figure font, Source Sans 3, is under the SIL Open Font License (`assets/fonts/OFL.txt`). The OpenStreetMap export in `data_raw/osm/` is © OpenStreetMap contributors and available under the Open Database License (ODbL 1.0, https://opendatacommons.org/licenses/odbl/). The tables built from it, `results/validation_location_osm_1970.csv` and `results/validation_location_osm_1970_summary.csv`, are released under the same licence.
