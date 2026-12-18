#!/usr/bin/env bash
set -euo pipefail
shopt -s nullglob

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../common.sh
source "$SCRIPT_DIR/../common.sh"

MODELS=(
  "esm3_sm_open_v1"
  "esmc_300m"
  "esmc_600m"
)
DATASETS=(ABBind AbDesign SKEMPI)
MODES=(wt masked)
FOCUS_VALUES=(0 1)

RUNNER_DIR="$REPO_ROOT/zero_shot/modelzoo/esm3"
CACHE_BASE="${CACHE_BASE:-$CACHE_ROOT/esm3}"
RUN_GPU="$(abgym_resolve_run_gpu 1)"

for model in "${MODELS[@]}"; do
  case "$model" in
    esm3_sm_open_v1) PY_SCRIPT="$RUNNER_DIR/compute_fitness_multi_pdb_esm3.py" ;;
    esmc_300m|esmc_600m) PY_SCRIPT="$RUNNER_DIR/compute_fitness_multi_pdb_esmc.py" ;;
    *) printf 'Unsupported ESM model: %s\n' "$model" >&2; exit 2 ;;
  esac
  model_tag="$(abgym_model_tag "$model")"
  model_output_root="$OUTPUT_ROOT/$model_tag"
  model_cache_root="$CACHE_BASE/$model_tag"
  abgym_log_model "$model" "$model_tag"

  for dataset in "${DATASETS[@]}"; do
    input_dir="$(abgym_dataset_input_dir "$dataset")"
    output_dir="$model_output_root/$dataset"
    cache_dir="$model_cache_root/$dataset"

    abgym_collect_csvs "$input_dir" files || continue
    mkdir -p "$output_dir" "$cache_dir"
    abgym_log_dataset "$dataset" "$input_dir" "$output_dir" "${#files[@]}"

    for input_file in "${files[@]}"; do
      echo "Starting: $(basename "$input_file")"
      for mode in "${MODES[@]}"; do
        for focus in "${FOCUS_VALUES[@]}"; do
          CUDA_VISIBLE_DEVICES="$RUN_GPU" "$PYTHON_BIN" "$PY_SCRIPT" \
            --model-name "$model" \
            --input-csv "$input_file" \
            --output-dir "$output_dir" \
            --mode "$mode" \
            --focus "$focus" \
            --cache-dir "$cache_dir" \
            --device "$DEVICE" \
            --fp16-infer
        done
      done
      echo "Completed: $(basename "$input_file")"
    done
  done
done

echo "All computations completed!"
echo "Results saved to: $OUTPUT_ROOT"
