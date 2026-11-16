# Lab 4: training a model in Docker

Based on the course's [Docker Lab 1](https://github.com/raminmohammadi/MLOps/tree/main/Labs/Docker_Labs/Lab1), which trains a random forest on the Iris dataset inside a container. This version uses its own example and its own data: it **estimates an abalone's age from its shell measurements**. The original lab is kept unchanged in [`reference/`](reference/).

Counting an abalone's rings (its age) means cutting the shell, staining it and counting under a microscope. The measurements are quick to take, so a model that estimates age from them saves that work.

## The data

[Abalone](https://archive.ics.uci.edu/dataset/1/abalone), UCI Machine Learning Repository: 4,177 abalone, licensed CC BY 4.0. Nash, W., Sellers, T., Talbot, S., Cawthorn, A. and Ford, W. (1994). *Abalone* [Dataset]. https://doi.org/10.24432/C55C7W

| Column | Meaning |
|---|---|
| `sex` | M, F or I (infant) |
| `length`, `diameter`, `height` | shell size. UCI divided the millimetre values by 200 |
| `whole_weight`, `shucked_weight`, `viscera_weight`, `shell_weight` | weights. UCI divided the gram values by 200 |
| `rings` | the target. Age in years is rings + 1.5 |

`data/abalone.csv` is UCI's `abalone.data` with a header row added. `data/abalone.names` is UCI's description, unchanged. `data/new_abalone.csv` holds 5 **made-up** abalone for the predict step.

## What is different from the original lab

| | Original lab | This lab |
|---|---|---|
| Data and task | Iris, built into scikit-learn; classification | Abalone, a downloaded CSV; **regression** (age in years) |
| Data checks | None | Rows that cannot be a real abalone are dropped and logged: 2 with zero height, 5 with a part heavier than the whole animal (6 rows, one breaks both rules) |
| Model | Random forest | A scikit-learn **pipeline**: one-hot encoding of sex, then a random forest, so prediction applies the same preprocessing |
| Evaluation | "The model training was successful" | Error and R² on a held-out 20%, against a baseline that always guesses the mean age |
| Where the model goes | Inside the container, **lost when it stops** | A **mounted volume** (`outputs/`), so the model and its metrics stay on your machine |
| Settings | Hard-coded | **Environment variables**, changed at run time with `docker run -e` |
| Commands | Train only | Train, plus **predict** in the same image with another command |
| Base image | `python:3.10` | `python:3.12-slim` |
| Dependencies | Not pinned | **Pinned** versions, installed in their own layer so a code change reuses the cache |
| User | root | A normal user, `trainer` |
| Build context | Everything | A `.dockerignore` keeps outputs and the reference copy out |

## Files

| Path | Contents |
|---|---|
| `Dockerfile` | The image |
| `.dockerignore` | What stays out of the build |
| `src/train.py` | Reads the data, checks it, trains, evaluates and saves `outputs/model.joblib` and `outputs/metrics.json` |
| `src/predict.py` | Estimates the age of the abalone in a CSV with the saved model |
| `src/requirements.txt` | The pinned packages |
| `data/` | The dataset and the 5 made-up abalone |
| `outputs/metrics.json` | The metrics of the run below. `model.joblib` is not committed: training makes it |
| `reference/` | The original lab |

## Run it

From this folder, with Docker running:

```bash
# 1. Build the image
docker build -t lab4-abalone:v1 .

# 2. Train. The model and metrics land in ./outputs on your machine
docker run --rm -v "$PWD/outputs:/app/outputs" lab4-abalone:v1

# 3. Estimate the age of new abalone with the saved model
docker run --rm -v "$PWD/outputs:/app/outputs" lab4-abalone:v1 python predict.py

# 4. Change a setting without rebuilding
docker run --rm -e N_ESTIMATORS=50 -e TEST_SIZE=0.3 -v "$PWD/outputs:/app/outputs" lab4-abalone:v1

# 5. Save the image to a file and load it elsewhere (as in the original lab)
docker save lab4-abalone:v1 > lab4-abalone.tar
docker load < lab4-abalone.tar
```

Settings and their defaults: `N_ESTIMATORS=200`, `MIN_SAMPLES_LEAF=5`, `TEST_SIZE=0.2`, `RANDOM_STATE=42`, `DATA_PATH=/app/data/abalone.csv`, `OUTPUT_DIR=/app/outputs`.

## Results

Measured on 2026-11-15 with the default settings (`outputs/metrics.json`). 3,336 abalone for training, 835 for testing.

| | Model | Baseline: always the mean age |
|---|---|---|
| Mean absolute error | **1.52 years** | 2.38 years |
| Root mean squared error | 2.17 years | 3.24 years |
| R² | **0.55** | 0.00 |

76% of the test abalone are estimated within 2 years of their true age. With `N_ESTIMATORS=50` and `TEST_SIZE=0.3` the error was 1.56 years.

The error depends on age. The model pulls its estimates toward the middle, so it underestimates old abalone:

| True age (years) | Test abalone | Mean absolute error | Mean error (estimate minus true) |
|---|---|---|---|
| under 8 | 85 | 1.16 | +0.99 |
| 8 to 11 | 352 | 1.21 | +0.84 |
| 11 to 14 | 264 | 1.16 | +0.01 |
| over 14 | 134 | 3.27 | -3.01 |

So the model is useful for sorting abalone into young and adult, but it should not be trusted to say how old an old abalone is.

## Notes

- The image is 688 MB on disk (`docker images`). Most of it is scikit-learn, SciPy, NumPy and pandas.
- Docker printed that its legacy builder is deprecated because `buildx` is not installed on this machine. The build works either way.
- Tested on macOS with Docker Desktop. On Linux, a mounted folder that the container's user (uid 1000) cannot write to makes training fail; add `--user "$(id -u):$(id -g)"` to `docker run`. This was not tested on Linux.
