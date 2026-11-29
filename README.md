# LEAP-GBC

**LEAP with Geometry-Guided Batched Completion**

A reproducible implementation of geometry-guided Pareto archive completion. A native PlatEMO evolutionary algorithm supplies a cumulative nondominated archive; a preference-to-decision model is trained once, and geometry-guided batches are evaluated by the true objective functions. Coverage is updated from the evaluated archive. Reference Pareto fronts are used only for offline reporting.

This release contains one algorithm implementation and one execution entry point. Historical controllers, Stage A/B and Phase-1 launchers, test scripts, server transport scripts and duplicate source snapshots are excluded. See [the cleanup record](docs/CLEANUP.md), [reproduction details](docs/REPRODUCIBILITY.md) and [validation record](docs/VALIDATION.md).

## Repository

```text
run_leap_gbc.py       Run, save an EA input, complete it, or run the benchmark
leap/                Geometry, training, local refinement and exact archive merging
matlab/              Native PlatEMO bridge and logged DTLZ/RE definitions
data/                Fixed offline reference fronts and ideal/nadir points
configs/benchmark.json  The 100,000-FE, 75-group / 531-run benchmark matrix
reporting/summarize.py   Offline metrics and a Pareto-front preview
RELEASE_MANIFEST.json    SHA-256 checksums of the distributed files
```

## Installation

Use a source checkout and an editable installation so the MATLAB bridge, configuration and reference data remain together:

```bash
git clone https://github.com/Gabrielle0504/LEAP-GBC.git
cd LEAP-GBC
python -m pip install -e .
```

Python 3.11+ is required. Install a CUDA-enabled PyTorch build suitable for your machine, MATLAB Engine for Python matching your MATLAB release, and [PlatEMO](https://github.com/BIMK/PlatEMO). RE problem definitions and reference data originate from [Ryoji Tanabe’s RE benchmark suite](https://github.com/ryojitanabe/reproblems). MATLAB and PlatEMO are needed for the EA search; completion of a saved EA input needs only the Python dependencies. The historical GPU experiment used an RTX 4090 and PyTorch 2.5.1+cu124. CPU mode is available for small diagnostic runs; it does not reproduce the reported GPU timings.

Set the PlatEMO directory containing `platemo.m`:

```bash
export PLATEMO_ROOT=/path/to/PlatEMO/PlatEMO
```

PowerShell equivalent: `$env:PLATEMO_ROOT = 'C:\path\to\PlatEMO\PlatEMO'`.

## Run

Run NSGA-II followed by LEAP-GBC on three-objective DTLZ2:

```bash
python run_leap_gbc.py verify
python run_leap_gbc.py run --problem dtlz2 --n-objectives 3 --algorithm NSGAII --seed 101 --output results/dtlz2_nsga2
python -m reporting.summarize --run results/dtlz2_nsga2
```

Each output directory must be new. Every released problem and objective count uses a default total budget of 100,000 FE: 80,000 for the EA archive and 20,000 for nominal completion. The defaults are population 91, completion batches of 256, AdamW and 14 query threads. RE21 retains population 100 and uses the same 100,000-FE budget. Change `--max-fe`, `--population-size`, `--threads`, `--device` or supply an `ExperimentConfig` JSON with `--config` for a different setting.

To separate MATLAB search from GPU completion:

```bash
python run_leap_gbc.py run --problem dtlz2 --search-only --output results/ea_input
python run_leap_gbc.py complete --input results/ea_input --output results/completed
```

Copy the complete `ea_input` directory to the GPU machine. The inputs include the EA archive, full evaluation history, actual FE count and effective configuration, checked by SHA-256. `complete` trains a new model once on that input and records its checkpoint and training history.

For a pure-EA comparison with the same total budget:

```bash
python run_leap_gbc.py run --problem dtlz2 --ea-only --output results/pure_ea
```

## Formal benchmark

The unified-budget matrix contains DTLZ2 and DTLZ7 at 2–9 objectives and RE21, RE31, RE32, RE34, RE35, RE37, RE41, RE61 and RE91, using NSGA-II, NSGA-III and MOEA/D. Twenty-four groups use seeds 101–120; the remaining 51 use seed 101, for 531 runs. RE91 is the deterministic nominal variant. The CLI accepts these released problem families.

```bash
python run_leap_gbc.py benchmark --output results/benchmark --skip-completed
python run_leap_gbc.py benchmark --ea-only --output results/benchmark --skip-completed
```

For budget sensitivity experiments, `benchmark --max-fe 50000` or `benchmark --max-fe 200000` applies that total budget uniformly to every selected case. Use a different `--output` directory for each budget; each run executes its own complete 80:20 pipeline.

Use `--algorithm NSGAII` to run one backbone. Incomplete output directories are retained for inspection and must be moved aside before retrying. `--skip-completed` skips only completed runs matching the requested identity, total FE budget and checksum.

The 100,000-FE protocol is a new experimental setting. Historical runs used 91,000 FE except RE21 at 100,000 FE; their results and receipts retain those original budgets. The new 531-case matrix must be rerun to obtain results under the uniform budget. Completing a saved EA input honors its archived explicit configuration.

## Output and budget

`fronts.npz` contains `base_x/base_f`, all evaluated `model_x/model_f`, selected `gap_preferences`, and the strict-budget archive `strict_x/strict_f/strict_sources`. Source 0 denotes an EA point and source 1 denotes a model point. `summary.json` records FE, timing, software, input/model hashes and the source manifest. Training, batch and geometry diagnostics are saved separately.

Native generational EAs can finish a batch beyond their nominal 80% quota. As in the frozen experiment, the initial archive uses the nominal EA prefix; completion executes the nominal 20% quota, while the reported strict archive uses only the first `total FE - actual EA FE` model evaluations. The receipt records both matched-budget FE and actual execution FE. Every model evaluation counts, including dominated, duplicate or nonfinite proposals. See [the exact budget and metric definitions](docs/REPRODUCIBILITY.md).

Reference data, logs, trained checkpoints and result figures are never consulted by the search controller. Generated run artifacts are excluded from Git. Historical experiment outputs and manuscript figures are maintained separately from this source release.
