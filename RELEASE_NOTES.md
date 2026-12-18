# AbBindGym v0.2.0 — Benchmark analysis and figure reproduction

## What's new

### 1. Benchmark analysis and figure reproduction

Rebuild summary statistics and manuscript figures from the supplied tables and figure inputs using the Python and R workflow in `analysis/`. This workflow runs without model retraining.

### 2. Supervised evaluation

Use the archived training, validation and test splits for 12 supervised benchmark settings.

### 3. Zero-shot evaluation

Use separate scoring scripts for ESM3 and ESMC and the updated AbLang2 adapter for zero-shot evaluation.

### 4. Companion data

The companion data package provides supplementary tables, figure source data and summary statistics for reproducing the manuscript analyses.

## Getting started

Download `AbBindGym_Code.zip` and `AbBindGym_Data.zip` (v0.2.0). Extract both packages into the same directory and place the original [Zenodo archive](https://doi.org/10.5281/zenodo.19911284) (`AbBindGym.zip`) alongside them without extracting it. Follow the reproduction guide in `docs/reproduction.md`.
