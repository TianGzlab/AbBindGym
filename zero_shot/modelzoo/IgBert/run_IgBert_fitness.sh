#!/usr/bin/env bash
set -euo pipefail
shopt -s nullglob

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../common.sh
source "$SCRIPT_DIR/../common.sh"

MODELS=(
  "Exscientia/IgBert"
  "Exscientia/IgBert_unpaired"
)
DATASETS=(BindingGYM ABBind AbDesign SKEMPI)
MODES=(wt masked)

RUNNER_DIR="$REPO_ROOT/zero_shot/modelzoo/IgBert"
PY_SCRIPT="$RUNNER_DIR/compute_fitness_multi_pdb.py"
CACHE_BASE="${CACHE_BASE:-$CACHE_ROOT/IgBert}"
RUN_GPU="$(abgym_resolve_run_gpu 0)"

# Only one supported context: the verified pair, independent of scoring rule.
if [[ $# -gt 1 || ( $# -eq 1 && "$1" != --check-only ) || "${FOCUS:-paired}" != paired ]]; then
  echo "Usage: bash $0 [--check-only] (fixed paired H/L only)" >&2
  exit 2
fi
check_only=0
if [[ $# -eq 1 ]]; then
  check_only=1
  MODELS=("${MODELS[0]}")
  MODES=(wt)
fi
ig_root="$DATA_ROOT/derived_antibody_references/IG_dataset/IG_new"
ok=0
excluded=0
for dataset in "${DATASETS[@]}"; do
  subset="$dataset"
  if [[ "$dataset" == BindingGYM ]]; then subset=BindingGYM_antibody; fi
  input_dir="$ig_root/$subset/Binding_substitutions_DMS"
  source_dir="$(abgym_dataset_input_dir "$dataset")"
  files=("$input_dir"/*_HL.csv)
  if [[ ${#files[@]} -eq 0 ]]; then
    echo "No paired references for $dataset in $input_dir" >&2
    continue
  fi
  for input_file in "${files[@]}"; do
    for model in "${MODELS[@]}"; do
      model_tag="$(abgym_model_tag "$model")"
      for mode in "${MODES[@]}"; do
        args=(--model-path "$model" --input-csv "$input_file" --source-dir "$source_dir"
              --output-dir "$OUTPUT_ROOT/$model_tag/$dataset" --focus paired
              --cache-dir "$CACHE_BASE/$model_tag/$dataset" --device "$DEVICE" --fp16-infer)
        args+=(--mode "$mode")
        if [[ $check_only == 1 ]]; then args+=(--check-only); fi
        if CUDA_VISIBLE_DEVICES="$RUN_GPU" "$PYTHON_BIN" "$PY_SCRIPT" "${args[@]}"; then
          ok=$((ok+1))
        else
          status=$?
          if [[ $status -ne 3 ]]; then exit "$status"; fi
          excluded=$((excluded+1))
          continue 3  # input exclusion is shared by all modes and checkpoints
        fi
      done
    done
  done
done
echo "Paired H/L: $ok successful invocations, $excluded excluded tables" >&2
if [[ $ok -eq 0 ]]; then echo "No eligible paired inputs" >&2; exit 3; fi
