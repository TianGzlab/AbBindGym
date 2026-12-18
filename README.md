# AbBindGym

AbBindGym benchmarks protein language models for antibody–antigen binding
prediction. Use AbBindGym `v0.2.0` with companion data `v0.2.0`.

| Task | Where to start |
|---|---|
| Try the software on a CPU | [Installation](#installation) and [synthetic demo](#synthetic-demo) |
| Rebuild figures and summaries from supplied tables | [Offline checks and figures](docs/reproduction.md#offline-checks-and-figures) |
| Find benchmark inputs and access terms | [Data availability](docs/data_availability.md) |
| Use the deposited training and test splits | [Public fixed splits](docs/reproduction.md#public-fixed-splits) |
| Run a model workflow | [Zero-shot scoring](zero_shot/README.md), [supervised regression](supervised/README.md) or [ProGen2 AbELA](progen2_AbELA/README.md) |

## System requirements

The demo and tests run on a CPU. For the figure workflow, use the separate
[analysis environment](analysis/environment.yml) described in the
[reproduction guide](docs/reproduction.md).

The tested platform was Ubuntu 22.04 LTS (x86_64). For a single
650M-parameter model, allow about 24–40 GB of GPU memory, depending on
the model and input. Full benchmarks were tested on NVIDIA A800 GPUs
(80 GB) and may require a GPU cluster.

Use Python 3.10–3.12 (tested with 3.12.13), PyTorch 2.0 or later (a CUDA build for GPU runs) and
Transformers 4.38 or later in the 4.x series. See [pyproject.toml](pyproject.toml)
for all dependencies. Some structure-aware models also require Foldseek or
external structure tokenizers.

## Installation

For the demo and model workflows, unpack `AbBindGym_Code.zip` and open the
`AbBindGym/` directory. Install with `uv` or `pip`.

### Using uv

```bash
uv sync --python 3.12 --group dev
source .venv/bin/activate
```

### Using pip

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -e . pytest
```

### Optional model dependencies

Some zero-shot models require the `model-zoo` extras. Use the command that
matches your installation.

```bash
uv sync --extra model-zoo --group dev
# or
python -m pip install -e ".[model-zoo]" pytest
```

Installation typically takes 5–10 minutes on a Linux workstation with
broadband or 10–20 minutes with the extras, excluding model downloads.

## Synthetic demo

This example requires no external data or model weights.

```bash
python examples/run_demo.py --output examples/demo_output
```

The demo takes less than a minute on a CPU and writes two files to
`examples/demo_output/`. The file `scores.csv` contains five synthetic
mutations. The file `metrics.csv` reports Spearman correlation, AUC, MCC,
NDCG and AP. Compare the scores with the
[example output](examples/expected_output/demo_scores.csv).
To run the unit tests, use `python -m pytest -q`.

## Citation and license

Please cite the manuscript and [software](CITATION.cff). The
[MIT License](LICENSE) covers the AbBindGym source code.
[Data and model terms](docs/data_availability.md) apply separately.

[Repository](https://github.com/TianGzlab/AbBindGym) ·
[Submission version](https://github.com/TianGzlab/AbBindGym/releases/tag/v0.1.0-submission) ·
[Zenodo v1 data](https://doi.org/10.5281/zenodo.19911284)
