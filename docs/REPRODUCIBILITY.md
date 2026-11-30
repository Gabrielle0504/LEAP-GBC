# Reproduction details

## Source and defaults

The algorithm is derived from the source frozen for the 2026-11-24 LEAP-GBC experiment. `docs/original_source_manifest.json` records the historical source hashes. The release manifest records the actual current distribution. They describe different files after orchestration cleanup and must not be used interchangeably.

The official benchmark matrix is `configs/benchmark.json`: DTLZ2/DTLZ7 with 2–9 objectives and nine RE tasks, each with NSGA-II/NSGA-III/MOEA/D. The 24 twenty-seed groups and 51 one-seed groups total 531 runs. Seeds start at 101. The total budget is uniformly 100,000 FE for every problem and objective count. Population size remains 91, except RE21 with population 100. Default DTLZ2 and DTLZ7 decision dimensions are M+9 and M+19. The Python registry, CLI and MATLAB bridge accept only these released problem families.

The nominal split is 80:20: 80,000 EA FE and 20,000 completion FE under the standard budget. Completion uses a 50,000-target pool, batches of 256, geometry-only region weights equal to one, leaf size 64, support blocks of 16,384 and 14 query threads. Training uses the configuration in `leap/config.py`: a 1,024-wide model, AdamW, up to 200 main epochs with validation stopping and up to 15 fine-tuning epochs. The model is trained once on the initial archive and held fixed during completion. Thread count, device, config, model hash and source-manifest hash are recorded.

## Uniform budget and historical results

The standard default is defined by `COMPARISON_TOTAL_FE_BUDGET` in `leap/config.py`. For `run`, explicit `--max-fe` overrides the configuration JSON, which overrides that default. The benchmark launcher reads its shared budget from `configs/benchmark.json` and passes it explicitly to every case; `benchmark --max-fe` overrides that shared value for a separate sensitivity experiment. The standard has no target-count scaling rule or RE21 FE exception. The decision-dimension fallback is opt-in through an explicit `max_fe: null` in a custom configuration.

The new protocol uses 100,000 FE for the main study, with optional separate 50,000- and 200,000-FE sensitivity runs. This uniform budget is a study design choice for equal-cost method comparisons. Keep a separate output root for each budget, use paired seeds across compared methods, and execute a complete independent 80:20 search/completion pipeline at each budget. Within each problem, keep population size and other parameters fixed across budgets. `--skip-completed` rejects an existing completed run with a different FE budget instead of silently reusing it.

Historical results used 91,000 FE for all retained problems except RE21 at 100,000 FE. Those results, timing measurements and receipts remain historical; changing this release does not convert them into 100,000-FE experiments. The 75 groups and 531 case identities are retained as a schedule for new runs, not evidence that the new uniform-budget experiments have already completed. `complete` retains the explicit FE configuration of its saved input, including historical/custom budgets.

## Strict FE accounting

Native PlatEMO algorithms may complete the current offspring batch after crossing their nominal EA quota. Let B be the total budget, A the nominal EA quota, E the actual executed EA FE and F = B-A the nominal completion quota.

- Build the initial cumulative finite, objective-unique nondominated archive from EA evaluations 1 through A.
- Execute F model proposals, always calling the true objective evaluator.
- Report the strict archive after the first B-E proposals, merged with the initial archive.
- Record actual executed work E+F separately from the matched-budget count B.

For example, with B=100,000, A=80,000 and E=80,011, execute 20,000 completion evaluations and report the prefix of 19,989. Actual work is 100,011 FE. The initial population is included in the EA ledger. Diagnostic consistency evaluations check Python/MATLAB agreement outside the optimization ledger, matching the historical validation convention.

Duplicated, dominated and nonfinite model proposals consume FE. Final admission requires finite decisions/objectives, objective-vector uniqueness and nondominance; empirical direction/support diagnostics are retained for interpretation. A diagnostic flag does not independently reject an otherwise admissible archive point.

### Reading evaluation receipts

The search-stage `ea.json` with `fe_ledger_version: 2` stores the planned completion quota in `fill_budget_fe`, the strict cutoff in `strict_fill_budget_fe`, and zero in both completion counters. A completed run writes the measured `fill_executed_fe` and the prefix length `fill_used_fe` to `summary.json`. The EA prefix (`ea_archive_fe`) and the full native EA count (`ea_executed_fe`) can differ. `model_to_ea_fe_actual_ratio` uses the latter as its denominator. Unversioned search receipts are read using their original convention, where the completion fields described planned work.

`full_archive_model_survivors` counts model points in the archive after every executed proposal. `strict_archive_model_survivors` counts model points in the reported front at the strict cutoff, including points that might disappear later. Both counts are recorded in the run summary and diagnostics. Use the strict count when describing the matched-budget front.

The formal controller ranks geometric residuals and disperses each batch. Coverage gain is measured after evaluation. Geometry-only runs record zero cooldown batches and a null region-weight decay. Unavailable diagnostic thresholds are stored as JSON null with an explanation in `unavailable_diagnostics`. An undefined novelty for a nonfinite proposal carries its own reason. The three former pilot tuning fields and the former launcher fields (`plot`, `output_dir`, `skip_completed`) are accepted when reading old config files and omitted from new snapshots. The CLI uses `--output` and `benchmark --skip-completed` for those run settings.

For RE35, an exact half-integer gear count rounds to the nearest even integer in both languages, matching the [upstream Python evaluator](https://github.com/ryojitanabe/reproblems/blob/master/reproblem_python_ver/reproblem.py#L402). Earlier MATLAB runs could evaluate such decisions differently. The denominators in constraints g3 and g4 use the fourth powers of x6 and x7, respectively, in both evaluators. MATLAB releases through commit `47bf890` used sixth powers. For a comparison under the corrected definition, regenerate both the EA archives and the completion results for RE35 in a fresh output directory.

## Reference data and reporting

Search, training, target selection and archive admission never read reference Pareto fronts. `python -m reporting.summarize --run <directory>` reads `strict_f` only after optimization. It writes metrics JSON/CSV and a Pareto preview. A preview of more than three objectives is explicitly labelled as the first-three-objective projection.

HV uses the fixed ideal/nadir values and reference vector (1.1, ..., 1.1); it is exact through three objectives and uses a seeded Sobol estimate above three. The offline report's full-dimensional IGD-infinity is the maximum, over fixed reference points, of the nearest normalized Euclidean distance to the strict archive.

The shipped DTLZ `.dat` reference fronts have three columns. For another objective count, the reporter generates a full-dimensional fixed reference via PlatEMO `GetOptimum` with random seed 1 and saves it as `report_reference.npz`. This requires MATLAB Engine and PlatEMO on the reporting machine for the first report. Alternatively supply a fixed front and normalization files explicitly:

```bash
python -m reporting.summarize --run results/example --reference reference_Mobj.dat --ideal ideal_Mobj.dat --nadir nadir_Mobj.dat
```

Use identical references and normalization for every compared method. DTLZ fallback normalization comes from the problem definition, independently of run outcomes. RE references and their ideal/nadir files are shipped directly. RE91 is the deterministic nominal variant with disturbances fixed at (0.345, 0.192, 0, 0); its approximate reference decisions and construction receipt are in `data/RE/reference_provenance/`.

## Dependencies and scope

Run from the cloned source tree with `pip install -e .`. The source tree contains resources outside the Python package. Standalone wheel deployment is not the supported reproduction path. The historical environment used PyTorch 2.5.1+cu124 on an RTX 4090; other software/GPU versions may produce floating-point differences and different runtime. MATLAB Engine must match the installed MATLAB release. PlatEMO is an external dependency and must be cited according to its own instructions.

The portable completion input is the output of `run --search-only`: `ea_archive.npz`, `ea.json` and `experiment_config.json`. Historical server result folders use different formats and are not portable completion inputs. The public entry retrains once on the supplied EA input and saves a new checkpoint; it does not claim a byte-identical replay of a historical checkpoint. The distributed source does not include the 531 historical raw result archives.
