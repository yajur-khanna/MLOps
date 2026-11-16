"""Estimate the age of new abalone with the model that train.py saved.

Reads a CSV of measurements (the columns of the training data, without rings) and prints one estimate per abalone.
Run it in the same image with a different command:

    docker run --rm -v "$PWD/outputs:/app/outputs" lab4-abalone:v1 python predict.py
"""

import argparse
import logging
import os
from pathlib import Path

import joblib
import pandas as pd

from train import CATEGORICAL, NUMERIC

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
log = logging.getLogger("predict")


def main():
    parser = argparse.ArgumentParser(description="Estimate abalone age from shell measurements.")
    parser.add_argument("csv", nargs="?", default="data/new_abalone.csv", help="measurements, one abalone per row")
    args = parser.parse_args()

    model_path = Path(os.environ.get("OUTPUT_DIR", "outputs")) / "model.joblib"
    if not model_path.exists():
        raise SystemExit(f"no model at {model_path}: run train.py first, with the outputs folder mounted")
    model = joblib.load(model_path)

    new = pd.read_csv(args.csv)
    missing = [c for c in CATEGORICAL + NUMERIC if c not in new.columns]
    if missing:
        raise SystemExit(f"{args.csv} is missing columns: {', '.join(missing)}")
    new["estimated_age_years"] = model.predict(new[CATEGORICAL + NUMERIC]).round(1)
    log.info("estimated %d abalone from %s", len(new), args.csv)
    print(new[["sex", "length", "whole_weight", "shell_weight", "estimated_age_years"]].to_string(index=False))


if __name__ == "__main__":
    main()
