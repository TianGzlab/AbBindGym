# Zero-Shot Evaluation

This directory contains mutation-level zero-shot scoring and metric aggregation.

Expected input layout:

```text
data/zero_shot/<dataset>/Binding_substitutions_DMS/
data/zero_shot/<dataset>/structures/        # optional for structure-aware models
```

Supported dataset roots are `BindingGYM`, `ABBind`, `AbDesign`, and `SKEMPI`.

Use a fresh output directory for each run. The [original aggregate tables](https://github.com/TianGzlab/AbBindGym/tree/d18903dfc88479ae533e6809e2ce85c8f439aab3/results/zero_shot/final_metrics)
include results from separate runs. The scripts below aggregate only the
predictions in the specified input directory. This package includes the
launchers listed below.

## Launchers

Implemented launchers in this release:

- `AIDO/run_AIDO_fitness.sh`
- `IgBert/run_IgBert_fitness.sh`
- `IgT5/run_IgT5_fitness.sh`
- `MAGE/run_mage_fitness.sh`
- `VenusPLM/run_venus_fitness.sh`
- `ablang2/run_ablang2_fitness.sh`
- `ankh/run_ankh_fitness.sh`
- `antiberty/run_antiberty_fitness.sh`
- `esm/run_esm_fitness.sh`
- `esm3/run_esm3_esmc_fitness.sh`
- `progen2/run_progen2_fitness.sh`
- `progen3/run_progen3_fitness.sh`
- `prosst/run_prosst_fitness.sh`
- `proteinglm/run_proteinglm_fitness.sh`
- `protgpt2/run_protgpt2_fitness.sh`
- `saprot/run_saprot_fitness.sh`

Some launchers require external model packages, structure files, Foldseek, or
local model caches beyond the base Python environment.

## Fixed pair inputs for IgBert and IgT5

These two adapters take one ordered pair. This constraint also applies to
their unpaired checkpoints in these scripts. IgBert uses the internal [SEP]
separator for WT or masked log-probability differences. IgT5 compares WT
and mutant encoder representations by negative mean squared difference.
The adapters cannot represent arbitrary complete complexes or remove a
silent partner. Both accept only `--focus paired` (default). Numeric 0/1
are rejected before model loading. Outputs and caches use paired_hl.
Do not count that condition twice, even when both chains carry mutations.

Point DATA_ROOT at the extracted original archive's zero_shot directory.
The launchers read the following two directories together.

```text
<dataset>/Binding_substitutions_DMS/
derived_antibody_references/IG_dataset/IG_new/<subset>/Binding_substitutions_DMS/
```

The subset for BindingGYM is BindingGYM_antibody. Other subsets use the
dataset name. Each *_HL.csv requires a uniquely identified source table.
The two WT strings must each match a unique complete source chain. Each
retained mutation, mutated sequence and measured label (rounded to nine
decimal places for matching) must occur together in the source, with no
substitution outside the selected pair. This is a multiset check. The label
is used solely to verify record correspondence. The runner does not infer
biological roles from chain length or dictionary order. The checks establish
sequence provenance, not antibody identity. An exact repeated substitution
in a single annotation counts once. Conflicting changes fail validation.

A file with any unmatched retained row is excluded in full. The 4D5 HER2
derived file loses changes on source chain A. In BindingGYM the partner
proxies 6M17, 6M0J and 7URV are checked for provenance and excluded from
native paired scoring. For 6M17 the archived H/L slots match B/E. An
exclusion is reported on stderr (single-table exit 3), with no predictions.
Batch scripts continue after exclusions and fail if nothing is eligible.
Model failures stop the batch. Check stderr for coverage.

For a custom paired CSV/TSV, use a filename without the reserved _HL suffix.
Both wildtype_sequence and mutant must be dictionaries with exactly H and L
keys. Positions are one-based by default. Include the silent chain with an
empty substitution string. For a reference row use explicit WT or provide
matching mutated_sequence. Supplied mutant sequences must agree with the
substitutions. The optional chain_id is HL. Never rename an archived table
to bypass source checks.

Run these examples in one shell at repository root. Preflight uses only
the Python standard library. Tests additionally use NumPy and pandas.

```bash
export DATA_ROOT=/path/to/AbBindGym/zero_shot
export PYTHON_BIN=python
bash zero_shot/modelzoo/IgBert/run_IgBert_fitness.sh --check-only
bash zero_shot/modelzoo/IgT5/run_IgT5_fitness.sh --check-only
ABGYM_ZENODO_ZIP=/path/to/AbBindGym.zip python -B tests/test_ig_pairs.py -v

RUN=$(mktemp -d "$PWD/../zero-shot.XXXXXXXX")
: "${RUN:?Could not create a new output directory}"
export OUTPUT_ROOT="$RUN/model_outputs" CACHE_ROOT="$RUN/logits_cache"
bash zero_shot/modelzoo/IgBert/run_IgBert_fitness.sh
```

Expected output: per-mutation CSV files under
`$RUN/model_outputs/<model>/<dataset>/`.

Expected runtime: model- and dataset-dependent; small model-family runs are
typically minutes to hours on a single NVIDIA A800 80 GB GPU. CPU execution is
not recommended for full model runners.

For AIDO, keep the structure-tokenizer codebook outside this repository and set
`AIDO_CODEBOOK_PATH`.

Aggregate generated outputs:

```bash
python zero_shot/run/calc_metric.py "$RUN/model_outputs/IgBert" \
  --output-dir "$RUN/final_metrics" \
  --label IgBert
```

For this directory layout, the script writes an aggregate metric CSV for
each dataset with valid predictions under `$RUN/final_metrics/`.

For a no-download check of the mutation parsing and metric path, run:

```bash
python examples/run_demo.py --output examples/demo_output
```

Expected output: `examples/demo_output/scores.csv` and
`examples/demo_output/metrics.csv`.

Expected runtime: less than 1 minute on CPU.
