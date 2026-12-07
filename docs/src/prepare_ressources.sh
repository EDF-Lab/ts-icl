#!/usr/bin/env bash
set -e

# remove notebooks if needed
rm -f docs/src/01_get_started_forecasting.ipynb
rm -f docs/src/02_get_started_imputation.ipynb
rm -f docs/src/03_get_started_classification.ipynb

# Copy notebooks
cp notebooks/get_started_forecasting.ipynb docs/src/01_get_started_forecasting.ipynb
cp notebooks/get_started_imputation.ipynb docs/src/02_get_started_imputation.ipynb
cp notebooks/get_started_classification.ipynb docs/src/03_get_started_classification.ipynb

# Adapt paths to doc
for nb in docs/src/*.ipynb; do
  sed -i 's|\.\./docs/contents/|../contents/|g' "$nb"
done

echo "Copy and update figure paths of doc notebooks done."
