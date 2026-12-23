# Review records

These tables hold decisions made after checking something against a source outside the pipeline. They are filled in by hand. No script writes to this folder, so running the pipeline again cannot change or remove a decision.

The rows of `location_review.csv` combine two checks: a screen of documents, such as permits, regulatory filings, historical surveys and photographs, for the site of each plant, and the author's answer on whether a plant is visible at the coordinates in satellite imagery (`imagery_answer`). A row carries the author's name where the imagery settles it together with the documents. Where the imagery is unclear, or shows a plant at a point that the documents reject, the decision follows the documents and the `reviewer` column says so.

The rows of `generator_link_review.csv` cover the 160 joins that `check_first` marked when the review was made. The join rules were corrected afterwards, and 157 of the 160 are still candidates. A reviewed list is kept: `check_first` now marks the reviewed joins, and a changed build does not put unchecked joins in their place. The unit records of both IDs in the EIA files were compared first, and the author then went through the resulting decisions and confirmed them. The other joins have not been checked one by one.

The pipeline does two things with them. It lists the candidates for review in `results/` (the files named below), and next to each candidate it reports the decision on record here. A candidate with no row here, or with `review_status` set to `unreviewed`, has not been checked, and the result tables say so.

## Tables

| Table here | Key | Candidates listed in | What is checked |
|---|---|---|---|
| `spotcheck_review.csv` | `plant_id` | `results/validation_spotcheck_sample.csv` (30 plants, fixed random sample); state in `results/validation_spotcheck_review.csv` | The plant's location, fuel, capacity, opening and retirement year against an outside source |
| `anomaly_review.csv` | `anomaly_id` | `results/validation_anomalies.csv` | Records flagged by the checks in `06_validation.py`: coordinates in another state or in no state, opening year after retirement, no opening year, coordinates that moved between the 2013 and 2025 plant files |
| `generator_link_review.csv` | `link_id` | `results/validation_link_review_queue.csv`; totals in `results/validation_link_review_summary.csv` | Whether two generator records joined by `01_build_plants.py` are the same physical unit |
| `figure_caption_review.csv` | `file` | `results/validation_figure_captions.csv` | Whether the caption in the paper says what the figure shows, including the notes and titles removed from the figure (`figures/figure_text_removed.csv`) |
| `location_review.csv` | `plant_id` | `results/validation_location_sample_1970.csv` (plants of 1970 that no outside inventory places, written by `06c_location_checks.py`; 120 were reviewed, and the list now holds 119, because Colfax no longer counts as operating in 1970) | The plant's location against imagery and historical sources |

## Columns

Every table has its key and these five columns.

| Column | Content |
|---|---|
| `review_status` | `unreviewed` or `reviewed` |
| `decision` | `accepted`: the source agrees with the record or the automated decision. `rejected`: the source contradicts it. `unresolved`: the source does not settle it. |
| `source_url` | The page, file or imagery that was consulted. A full citation is accepted where there is no URL. For a caption check, the manuscript or supplement file that was read. |
| `reviewer` | Who checked, or, for a row that no person has confirmed, how it was checked |
| `reason` | A short note. Required when the decision is `rejected` or `unresolved`. |

A row marked `reviewed` must have a decision, a source and a reviewer. A row marked `unreviewed` must leave the other four columns empty. A script that reads a table which breaks these rules stops and names the rows.

The tables carry no date. What was checked is fixed by the row itself: its key, and for the spot check and the captions the values or the file hash that were looked at.

Three tables carry extra columns:

- `spotcheck_review.csv` also holds the values that were checked (`plant_name`, `state`, `county`, `fuel`, `cap_mw`, `open_year`, `retire_year`, `lat`, `lon`, `coord_source`). After each run, `06_validation.py` compares them with the fleet table it has just read. If a reviewed record has changed, `results/validation_spotcheck_review.csv` flags it and names the fields, and the plant needs to be checked again. It also holds what the reviewer found in each part of the check:

  | Column | Content |
  |---|---|
  | `matching_generator_ids` | The generator entries of the plant in the EIA inventories that have the capacity and years of the record |
  | `record_finding` | `match`; `match, more than one unit` (several units of the plant have the same capacity and years, and the sample does not say which was drawn); `no match` |
  | `location_finding` | What the imagery shows at the coordinates. `supported`: the plant. `partial`: the site, without the unit being identifiable. `offset`: the plant is visible near the point and not at it. `unresolved`: no plant can be made out. `unsuitable`: the coordinates are not a plant location |
  | `county_at_point` | The county in which the coordinates fall |

  The decision of a spot-check row follows from these. `accepted`: the record is matched, the location is supported and the county of the point is the county of the record. `rejected`: the location is unsuitable. `unresolved`: every other case, with the open point given in `reason`.
- `location_review.csv` also holds the values that were checked (`plant_name`, `state`, `lat`, `lon`, `cap_1970_mw`), `location_finding` (the same terms as in the spot check, judged from the documents in `source_url`), `imagery_answer` (`Yes`, `No` or `Unsure`: whether a plant is visible at the coordinates in present-day imagery), and `corrected_lat` and `corrected_lon`, the location found for a row whose decision is `rejected`. A rejected row without a location found is kept, and it changes no number.
- `figure_caption_review.csv` also holds `figure_sha256`, the SHA-256 of the PNG that was looked at (copy it from `results/validation_figure_captions.csv`). A figure that has been redrawn since is flagged.

## What a decision changes

- A `rejected` row in `generator_link_review.csv` is an input to the build: the join is not made on the next run, and the queue shows it with `made` set to `False`. This table is the only way a join is overridden.
- A row of `location_review.csv` changes one table, `results/validation_location_recalc_1970.csv`: `06c_location_checks.py` recalculates the 1970 mean distance with each corrected location, counts an accepted location as no change, and leaves out unresolved rows. The other result tables keep the EIA coordinates.
- Decisions in the other tables change no number. They record what was checked.

## How to record a check

1. Open the candidates file in `results/` and pick a row. The queues are sorted with the largest capacity, or the largest distance, first. In the join queue, `check_first` marks the joins to start with: the 100 largest, and 60 more drawn by capacity from the rest. Once 100 joins have been reviewed, it marks the reviewed ones.
2. Check it against a source.
3. Add or edit the row in the table here: copy the key exactly, set `review_status` to `reviewed`, and fill in the decision, the source and your name. For a spot check, make sure the values in the row are the ones you checked.
4. Run the script that reads the table (`06_validation.py`, `06c_location_checks.py`, `01_build_plants.py` or `14b_figure_check.py`) and commit the table.

Do not mark a row reviewed for a check that was not made, and do not fill in rows from memory of an earlier check without its source.

## Where the state of each check is reported

Not in this file. The result tables named above are rewritten on every run and give the current count of reviewed and unreviewed candidates; each script also prints that count.
