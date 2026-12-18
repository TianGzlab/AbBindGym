# Supervised Evaluation

This workflow trains a regression head on frozen PLM embeddings from antibody
heavy chain, light chain, and antigen sequences.

For benchmark comparisons, use the [deposited CSV and JSON pairs](../docs/reproduction.md#public-fixed-splits).
Place them under `data/supervised/` or pass their paths directly.

## Main Entry Points

| Path | Purpose |
|---|---|
| `common/train.py` | Main frozen-backbone PLM benchmark. |
| `common/base_runner.py` | Antibody-language-model and lightweight baselines. |
| `common/evaluate_special_models.py` | Re-evaluate saved special-model checkpoints. |
| `common/greedy_balanced_kfold.py` | Shared split helper. |

Dataset-specific scripts are kept under `ABBind/`, `AbCoV/`, `AbDesign/`,
`AbELA/`, `AlphaSeq/`, `BindingGYM/`, `HER2/`, `PPB`, `SabDab`, and `SKEMPI`.
`AbELA/` is for controlled-access AbELA-Q inputs.

## Preparing other inputs

Use the following scripts to prepare new inputs. Skip this step when using
the deposited splits.

```bash
python supervised/ABBind/prepare_ABBind_split_by_cluster.py --stage all
python supervised/AbCoV/prepare_AbCoV_splits.py --stage all
python supervised/AbDesign/prepare_abdesign_elisa_splits.py
python supervised/AbELA/prepare_AbELA_split_by_cluster.py --stage all
python supervised/AlphaSeq/prepare_alphaseq_assets.py
python supervised/BindingGYM/prepare_bindinggym_assets.py
python supervised/HER2/prepare_HER2_split_by_cluster.py
python supervised/PPB/prepare_PPB_split_by_cluster.py --stage all
python supervised/SKEMPI/prepare_SKEMPI_split_by_cluster.py --stage all
```

For SAbDab, supply a processed table and split file directly. This package
includes no SAbDab preprocessing script.

## Example

```bash
python supervised/common/train.py \
  --data-path <supervised.csv> \
  --splits-file <splits.json> \
  --results-root results/supervised/SabDab \
  --model-name esm2_t33_650m \
  --net-name facebook/esm2_t33_650M_UR50D \
  --target pkd \
  --folds 5
```

Keep checkpoints, predictions and per-fold outputs private unless cleared
for release.

Expected output: fold-level metrics, predictions and checkpoints under the
selected `--results-root`.

Expected runtime: hours per dataset/model combination on an NVIDIA A800 80 GB
GPU, depending on model size, sequence lengths and cache state. CPU execution is
only suitable for very small debugging runs.

## Supervised AbLang2

Install the base dependencies, then run `python -m pip install ablang2==0.2.1`.
Extract the two files from the [official ablang2-paired archive](https://zenodo.org/records/10185169)
into a directory outside this repository. The archive SHA-256 is
`7acb23b880e3b69b3fea8b7d6cacac0fda147daafd99edc411e0ff5c61252ac5`.

```bash
export ABLANG2_WEIGHTS_DIR=/path/to/extracted/ablang2-paired
python -m pytest -q tests/test_supervised_ablang2.py
```

The directory must contain the original `model.pt` and `hparams.json`. Loading
is offline. The runner checks both hashes and the native vocabulary. The
optional feature test uses these files and skips when the variable is unset.
Install pytest to run the tests.

This implementation uses three independent calls to the same frozen
`AbRep` encoder. The native single-chain forms are `<HC>|` and `|<LC>`.
The antigen uses raw residues without chain markers. This antigen convention
belongs to the benchmark. The default 256/256/512 token budgets include
markers. Residues are truncated on the right before framing. Each branch
averages final-layer states over all non-padding tokens, including markers.
The head uses separate learned vectors for absent antibody chains. An empty
antigen yields a zero vector. These conventions specify new runs. Historical
weights and input conventions cannot be inferred from a results table.

## Special-model checkpoints and evaluation

Use a separate results directory per setting. From the repository root,
set `CSV` and `SPLIT` as in the [SAbDab example](../docs/reproduction.md#public-fixed-splits).
The example uses Bash and the AbLang2 assets above.

```bash
OUT=results/supervised/SabDab_ablang2
ARGS=(--dataset-name SabDab_with_clusters --model-key ablang2
      --data-path "$CSV" --splits-path "$SPLIT" --target-column pkd
      --max-length 512 --results-root "$OUT")
python -m supervised.common.base_runner "${ARGS[@]}"
python -m supervised.common.evaluate_special_models "${ARGS[@]}" \
  --checkpoint-root "$OUT/checkpoints"
```

Both commands verify public file pairs and check the split. Custom files
without a fingerprint cannot authenticate the initial row order. Each fold needs disjoint,
nonempty training, validation and test sets covering all rows. Use
`--target-column DMS_score` for BindingGYM and `--target-column ddg` for
AB-Bind. Use the same input files, target and length for both commands.

The runner selects the lowest validation MSE on the standardized training
scale. With checkpointing enabled, testing reloads the selected `best.pt`.
Reusing the results directory resumes from the next epoch after that best
state. The standalone evaluator verifies the model, fold, input fingerprints
and training scale before evaluating. Both paths standardize all three
partitions using training data only, then invert the predictions and test
labels once before calculating metrics. Missing or incompatible files
stop evaluation. Older special-model checkpoints without this metadata
cannot be verified. Use a new results directory for a new run. With
`--no-save-checkpoints`, the selected state is kept in memory only.

## AbCoV endpoints

Both profiles use the command-line target `pkd`. The matched public CSV and
split identify the endpoint. For custom files containing both readouts,
provide `Target_Profile` in the CSV or `meta.target_profile` in the split
JSON. Profile and source declarations must agree.

* `ic50pkd` uses quantitative IC50 in µg/mL. With a 150,000 g/mol IgG,
  multiply by 0.001 and divide by 150,000 to get the molar equivalent.
  A value of 1 µg/mL gives approximately 6.667 nM and a negative base-10
  logarithm of 8.1761 on the molar scale. The loader recomputes this
  surrogate from raw IC50 and omits KD-specific fold-error metrics.
* `pkd` (alias `directkd`) uses measured KD. The prepared table stores it
  in `Affinity_Kd_nM`. A concentration of 10 nM gives pKd 8.

Keep the deposited files unchanged. For new preparations use separate
output directories, select `--target-profile ic50pkd` or `--target-profile pkd`,
and give custom JSON files distinct names outside the reserved public names.


## Training and scoring conventions

Both supervised entry points seed Python, NumPy and PyTorch with 314.
The benchmark defaults are Adam at 0.0001, mean squared error, batches of
32, validation every epoch, at most 200 epochs and patience of 30. In
`common/train.py`, the last accumulation window includes any remaining
samples and weights each sample equally. Use distinct output directories
when changing inputs, models, tokenizers or training settings. The main
cross-validation command evaluates an existing compatible best checkpoint
for a fold. It rejects checkpoints lacking the fold identity. Start a fresh
directory for new training.

For the S5 AbDesign workflow, use the prepared transformed ELISA ratio.
The matched structure and split comparisons use a separate raw-ratio
endpoint. AbELA-Q uses the documented training transform on values
recorded in ng/mL. Apply the +3 adjustment only to the designated post hoc
outputs after inverse standardization. Neither ELISA workflow is a direct
KD measurement.

For KD readouts, including the AlphaSeq estimates, GMFE equals 10 raised
to the mean absolute pKD error. The twofold and threefold fractions use
absolute pKD thresholds of log10(2) and log10(3). Undefined fold statistics
are omitted from averages. Nonfinite predictions stop scoring. The index
in the prediction export refers to the row in the table used for splitting,
starting at zero.
