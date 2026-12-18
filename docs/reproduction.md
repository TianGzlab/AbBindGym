# Reproducing manuscript analyses

To try the software without benchmark data, run the [synthetic demo](../README.md#synthetic-demo).
To rebuild manuscript figures from supplied summaries, follow the offline
workflow below. For model runs, see [model workflows](#model-workflows).

## Offline checks and figures

Extract `AbBindGym_Code.zip` and `AbBindGym_Data.zip` into the same empty
directory. Match the code version to `revision-data/VERSION`.
Download `AbBindGym.zip` from [Zenodo v1](https://doi.org/10.5281/zenodo.19911284)
and keep it compressed. Run the commands in this section from the directory
containing all three inputs.

```text
AbBindGym/       code
revision-data/   companion tables and figure inputs
AbBindGym.zip    original benchmark data
```

Create the [analysis environment](../analysis/environment.yml). The reference configuration uses Python 3.12 and R 4.5 on macOS arm64.
See [tested versions](../analysis/tested_versions.json) for the local check.
The analysis environment includes PyTorch and Transformers for synthetic
CPU tests. The optional test against official AbLang2 assets is skipped
when ABLANG2_WEIGHTS_DIR is unset.

```bash
micromamba create -y -f AbBindGym/analysis/environment.yml
if [ -n "${ZSH_VERSION:-}" ]; then
  eval "$(micromamba shell hook --shell zsh)"
fi
micromamba activate abbindgym-figures
python -m pip check
```

Use the same Python interpreter throughout, with assertions enabled.
Set `--fonts` to a directory containing `Arial.ttf` and `Arial Bold.ttf`
(the example uses macOS system fonts). Give `--out` a new directory name
outside both input trees.

```bash
python -B AbBindGym/analysis/reproduce.py \
  --data revision-data --archive AbBindGym.zip \
  --fonts "/System/Library/Fonts/Supplemental" --out checked
```

Once installed, the workflow runs on a CPU without network access or
model weights. It checks the public inputs and rebuilds summaries and
figures from the packaged tables and artwork.

| Output under `checked/` | Contents |
|---|---|
| `figures/` | Main Figures 1–4 and Supplementary Figures S1–S9 (13 PDFs) |
| `rebuilt/` and `source_data/` | Summary tables, panel graphics and the workbook for Fig. 4b and Fig. S9 |
| `summary.json` and `checks/` | Run status, fold sizes and comparisons with reference files |

Figure 1 uses the supplied artwork. The final Figure 3 uses the supplied
layout. Its independent redraw in `rebuilt/` computes panel e from
Table S6 (`S6_zero_shot`, Full Sequence, WT-marginals) and Table S5.
The workflow checks all
520 Fig. 2a,b values, reconstructs the 130 BindingGYM means from assay
weights and verifies the 23 model pairs, ranks and bootstrap interval.
The final
Fig. S4 uses the supplied panels a–c and panel d calculated from Table S5.
Redrawn panels a–c are in `rebuilt/`. Figure S5 uses the supplied identity
graphic. Rendering can vary with fonts, PDF libraries and graphics devices.

This workflow does not repeat model training, scoring, sequence alignment
or record-level resampling. To run only the analysis for Fig. 4b and
Fig. S9, use the same parent directory.

```bash
python -B AbBindGym/analysis/fig4b_s9/run.py --out separate --check-r
```

## Model workflows

Follow the [installation instructions](../README.md#installation). Extract
a copy of the Zenodo archive in a separate location so that its `AbBindGym/`
directory stays distinct from the code. Run the commands below from the
code directory. Replace /path/to/AbBindGym with the extracted data directory.
Model runs generally require a Linux GPU workstation or cluster and local
model weights or a Hugging Face cache.

### Public fixed splits

Use the original CSV and split JSON for the same setting. Keep the files
unchanged and preserve row order. The file
`revision-data/registry/public_baseline_and_splits.json` lists each pair
and the exact sizes of its folds, including PPB. Use the deposited indices
for benchmark comparisons.

For SAbDab, set `DATA_ROOT` to the extracted data directory. The following
CPU command uses NumPy and pandas to prepare inputs without loading a model.

```bash
DATA_ROOT=/path/to/AbBindGym
SAB="$DATA_ROOT/supervised/clustered_benchmarks/SabDab"
CSV="$SAB/csv/SabDab_with_clusters.csv"
SPLIT="$SAB/splits/Dunbar2014_SabDab_seqcluster_k5_seed314.json"
python -m supervised.common.benchmark_inputs \
  --data-path "$CSV" --splits-file "$SPLIT" --target pkd --folds 5
```

For the archived SAbDab files, the loader returns 249 rows and
`archive_pair_verified: true`. Keep rows with identical sequence
combinations separate so the split indices refer to the intended records.
Use `--target ddg` for AB-Bind and three folds for AbDesign joint-cluster
holdout. For BindingGYM, the loader reads DMS scores directly and preserves
empty fields as empty strings.

Within each fold, the training, validation and test sets must be nonempty,
disjoint and cover all rows. Separate random holdouts may share test rows.
For custom inputs, use a distinct split filename and include the
post-preprocessing fingerprint. Custom inputs use the standard row filters.
The loader rejects modified files paired with a reserved public split name.

### Supervised regression

Run this example in the same shell as the SAbDab input command.

```bash
python supervised/common/train.py \
  --data-path "$CSV" \
  --splits-file "$SPLIT" \
  --results-root results/supervised/SabDab \
  --model-name esm2_t33_650m \
  --net-name facebook/esm2_t33_650M_UR50D \
  --target pkd \
  --folds 5
```

The run writes fold-level metrics, predictions and checkpoints to
`results/supervised/SabDab/`. A dataset–model pair typically takes hours
on an NVIDIA A800 (80 GB), depending on model size, sequence lengths and
cache state. See the [supervised guide](../supervised/README.md) for other inputs.

### Zero-shot mutation scoring

To reproduce the reported summaries and figures from the supplied tables,
follow [Offline checks and figures](#offline-checks-and-figures).

For new IgBert and IgT5 scores, use the extracted original Zenodo archive.
Its `zero_shot/` directory must contain both the original dataset directories
and the `IG_new` references.
The following example uses a fixed pair of chains. For the supported
conditions, exclusions and offline tests, see the [Ig input guide](../zero_shot/README.md#fixed-pair-inputs-for-igbert-and-igt5).

```bash
export DATA_ROOT=/path/to/AbBindGym/zero_shot
export PYTHON_BIN=python
bash zero_shot/modelzoo/IgBert/run_IgBert_fitness.sh --check-only
bash zero_shot/modelzoo/IgT5/run_IgT5_fitness.sh --check-only
```

Run from the repository root in the same shell. Check the exclusions before
running with locally available weights. Supply SentencePiece for IgT5.
Each run should use a fresh output directory. Both launchers use `RUN_GPU`
if set, then `CUDA_VISIBLE_DEVICES`, and otherwise GPU 0. Each launcher
writes separate results for the standard and unpaired checkpoints.

```bash
RUN=$(mktemp -d "$PWD/../zero-shot.XXXXXXXX")
: "${RUN:?Could not create a new output directory}"
export OUTPUT_ROOT="$RUN/model_outputs" CACHE_ROOT="$RUN/logits_cache"
export DEVICE=cuda
bash zero_shot/modelzoo/IgBert/run_IgBert_fitness.sh
python zero_shot/run/calc_metric.py "$OUTPUT_ROOT/IgBert" \
  --output-dir "$RUN/final_metrics" --label IgBert
python zero_shot/run/calc_metric.py "$OUTPUT_ROOT/IgBert_unpaired" \
  --output-dir "$RUN/final_metrics" --label IgBert_unpaired

# Optional second model family
bash zero_shot/modelzoo/IgT5/run_IgT5_fitness.sh
python zero_shot/run/calc_metric.py "$OUTPUT_ROOT/IgT5" \
  --output-dir "$RUN/final_metrics" --label IgT5
python zero_shot/run/calc_metric.py "$OUTPUT_ROOT/IgT5_unpaired" \
  --output-dir "$RUN/final_metrics" --label IgT5_unpaired
```

The scoring commands use local checkpoints only. Aggregate the paired outputs
separately from any earlier focus-labelled runs. These commands do not
reconstruct the historical Full/Local comparison or guarantee its scores.
Small runs typically take minutes to hours on an NVIDIA A800 (80 GB).

### ProGen2 AbELA

The [ProGen2 AbELA guide](../progen2_AbELA/README.md#smoke-test) includes
a synthetic example. Sequence-level AbELA-Q data and generated candidates
are subject to [access restrictions](data_availability.md#controlled-access).

### Model and script versions

The [model registry](../analysis/registry/model_runtime_versions.json)
lists the identifiers for Table S3 and available checkpoint information.
Identifiers alone do not pin model weights or upstream commits. The
original ESM3 entry point is unspecified.

The [model script index](../analysis/registry/historical_model_scripts.tsv)
lists available source versions. The [additional summary scripts](../analysis/registry/analysis_scripts.tsv)
require separate inputs and run outside the offline workflow.
