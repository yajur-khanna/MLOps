# Lab 3: Apache Beam on a structured dataset

Based on the course's [Apache Beam lab](https://github.com/raminmohammadi/MLOps/tree/main/Labs/Data_Labs/Apache_Beam_Labs), which counts words in *King Lear*. This version builds a Beam pipeline for the [Palmer Penguins](https://github.com/allisonhorst/palmerpenguins) measurements instead (344 penguins, 3 species, CC0 licence).

The original lab is kept unchanged in [`reference/`](reference/) for comparison.

## What is different

| | Original lab | This lab |
|---|---|---|
| Data | Plain text (King Lear) | CSV with numeric columns and 11 incomplete rows |
| Bad records | Not handled | Rows missing a measurement go to a dead-letter output with the reason |
| Beam features | `FlatMap`, `Map`, `CombinePerKey(sum)` | `ParDo` with a `DoFn`, tagged outputs, a custom `CombineFn`, `Mean.PerKey`, `Top.PerKey`, metrics counters |
| Feature engineering | None | Derived `bill_ratio` column |
| Output | One file, `part-00000-of-00001` | Four named CSV files with headers, plus the rejected rows |
| Testing | None | `TestPipeline` with `assert_that` |
| Logging | `print` | A named logger (from Lab 1) |

## Files

| Path | Contents |
|---|---|
| `Beam_Penguins_Pipeline.ipynb` | The lab, with its outputs |
| `data/penguins.csv` | The dataset (the notebook downloads it if missing) |
| `outputs/species_summary.csv` | Count, mean body mass, mean flipper length and mean bill ratio per species |
| `outputs/island_counts.csv` | Penguins per species and island |
| `outputs/mass_by_sex.csv` | Mean body mass per species and sex |
| `outputs/heaviest.csv` | The 3 heaviest penguins of each species |
| `outputs/invalid_rows.csv` | Rejected rows and the reason |
| `reference/` | The original lab |

## Run it

From the repository root:

```bash
.venv/bin/pip install apache-beam "pandas<3"
```

Then open `Beam_Penguins_Pipeline.ipynb` with the **Python (MLOps .venv)** kernel and run all cells. `pandas` is only needed because Beam loads its notebook support inside Jupyter, and that support does not work with pandas 3 yet.

## Results

- 342 of 344 rows are valid. The 2 rows with no measurements are rejected, with the reason. The 9 rows with no recorded sex are kept as `UNKNOWN`.
- Gentoo is the heaviest species (mean 5,076 g, against about 3,700 g for Adelie and Chinstrap).
- Males are heavier than females in all three species.
- Gentoo live only on Biscoe and Chinstrap only on Dream. Adelie live on all three islands.
