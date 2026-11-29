# Reproduction details

## Source and defaults

The algorithm is derived from the source frozen for the 2026-11-24 LEAP-GBC experiment. `docs/original_source_manifest.json` records the historical source hashes. The release manifest records the actual current distribution. They describe different files after orchestration cleanup and must not be used interchangeably.

The official benchmark matrix is `configs/benchmark.json`: DTLZ2/DTLZ7 with 2–9 objectives and nine RE tasks, each with NSGA-II/NSGA-III/MOEA/D. The 24 twenty-seed groups and 51 one-seed groups total 531 runs. Seeds start at 101. The total budget is 91,000 FE with population 91, except RE21 with 100,000 FE and population 100. Default DTLZ2 and DTLZ7 decision dimensions are M+9 and M+19.

The nominal split is 80:20. Completion uses a 50,000-target pool, batches of 256, geometry-only region weights equal to one, leaf size 64, support blocks of 16,384 and 14 query threads. Training uses the configuration in `leap/config.py`: a 1,024-wide model, AdamW, up to 200 main epochs with validation stopping and up to 15 fine-tuning epochs. The model is trained once on the initial archive and held fixed during completion. Thread count, device, config, model hash and source-manifest hash are recorded.

## Strict FE accounting

Native PlatEMO algorithms may complete the current offspring batch after crossing their nominal EA quota. Let B be the total budget, A the nominal EA quota, E the actual executed EA FE and F = B-A the nominal completion quota.

- Build the initial cumulative finite, objective-unique nondominated archive from EA evaluations 1 through A.
- Execute F model proposals, always calling the true objective evaluator.
- Report the strict archive after the first B-E proposals, merged with the initial archive.
- Record actual executed work E+F separately from the matched-budget count B.

For example, with B=91,000, A=72,800 and E=72,811, execute 18,200 completion evaluations and report the prefix of 18,189. Actual work is 91,011 FE. The initial population is included in the EA ledger. Diagnostic consistency evaluations check Python/MATLAB agreement outside the optimization ledger, matching the historical validation convention.

Duplicated, dominated and nonfinite model proposals consume FE. Final admission requires finite decisions/objectives, objective-vector uniqueness and nondominance; empirical direction/support diagnostics are retained for interpretation. A diagnostic flag does not independently reject an otherwise admissible archive point.

## Reference data and reporting

Search, training, target selection and archive admission never read reference Pareto fronts. `python -m reporting.summarize --run <directory>` reads `strict_f` only after optimization. It writes metrics JSON/CSV and a Pareto preview. A preview of more than three objectives is explicitly labelled as the first-three-objective projection.

HV uses the fixed ideal/nadir values and reference vector (1.1, ..., 1.1); it is exact through three objectives and uses a seeded Sobol estimate above three. The offline report's full-dimensional IGD-infinity is the maximum, over fixed reference points, of the nearest normalized Euclidean distance to the strict archive. This is distinct from the historical projected IGD-infinity routines also present in `leap/metrics.py`.

The shipped DTLZ `.dat` reference fronts have three columns. For another objective count, the reporter generates a full-dimensional fixed reference via PlatEMO `GetOptimum` with random seed 1 and saves it as `report_reference.npz`. This requires MATLAB Engine and PlatEMO on the reporting machine for the first report. Alternatively supply a fixed front and normalization files explicitly:

```bash
python -m reporting.summarize --run results/example --reference reference_Mobj.dat --ideal ideal_Mobj.dat --nadir nadir_Mobj.dat
```

Use identical references and normalization for every compared method. DTLZ fallback normalization comes from the problem definition, independently of run outcomes. RE references and their ideal/nadir files are shipped directly. RE91 is the deterministic nominal variant with disturbances fixed at (0.345, 0.192, 0, 0); its approximate reference decisions and construction receipt are in `data/RE/reference_provenance/`.

## Dependencies and scope

Run from the cloned source tree with `pip install -e .`. The source tree contains resources outside the Python package. Standalone wheel deployment is not the supported reproduction path. The historical environment used PyTorch 2.5.1+cu124 on an RTX 4090; other software/GPU versions may produce floating-point differences and different runtime. MATLAB Engine must match the installed MATLAB release. PlatEMO is an external dependency and must be cited according to its own instructions.

The portable completion input is the output of `run --search-only`: `ea_archive.npz`, `ea.json` and `experiment_config.json`. Historical server result folders use different formats and are not portable completion inputs. The public entry retrains once on the supplied EA input and saves a new checkpoint; it does not claim a byte-identical replay of a historical checkpoint. The distributed source does not include the 531 historical raw result archives.
