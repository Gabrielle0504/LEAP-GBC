# Release validation

Validation was performed on the isolated release before upload. Validation inputs, temporary scripts, trained models and generated figures are outside the release and are not distributed as test scripts.

| Check | Result |
|---|---|
| Python syntax/imports and CLI help | Passed |
| Editable package installation | Passed with `pip install --no-deps --no-build-isolation -e .` into a separate validation target |
| Original frozen-source checksums before promotion | All 18 manifest entries matched |
| CPU completion, three-objective DTLZ2 | Passed: 320-point synthetic EA archive, 80 true completion evaluations, 73 admitted by the strict cutoff |
| Exact comparison with the frozen controller using the same fitted model | `model_x`, `model_f`, `gap_preferences`, `strict_x`, `strict_f`, and `strict_sources` were all array-equal |
| Independent nondominated merge of the strict prefix | Matched exactly; 392 strict archive points |
| CUDA completion of the same small case | Passed with PyTorch 2.7.1+cu128 and Python 3.11.11 |
| Offline HV, full-dimensional IGD-infinity, CSV/JSON and PNG | Passed on CPU and CUDA outputs; PNG inspected |
| Seed mismatch, strict-budget mismatch and legacy controller rejection | Passed |
| Benchmark matrix | 75 groups, 24 with 20 seeds and 51 with one seed; 531 total |
| Credential patterns and historical server imports in the release | No matches |

The synthetic archive validates the completion path and its equivalence to the frozen implementation. It is not a new benchmark result. MATLAB Engine was unavailable in the validation environments, so native PlatEMO search, the 531-case sweep and on-demand MATLAB reference generation were not executed here. They require the documented external installation. These checks do not claim a rerun of the published experiment or reproduction of RTX 4090 timings.

## Verification after mainline pruning

The follow-up cleanup was checked against pre-cleanup commit `43cff2a`:

- All 25 formal problem configurations produced identical objective tensors for the same fixed decision samples; bounds and dimensions also matched.
- The 72 retained Python definitions outside the intentionally changed registry/configuration were semantically identical. Nine retained MATLAB objective/helper methods were textually identical.
- Reusing the original CPU model produced array-equal proposals, query preferences and strict-budget archives, with unchanged HV.
- Fresh CPU and CUDA training/completion runs produced array-equal saved archives compared with their respective pre-cleanup runs. The diagnostic ledger remained 400 matched FE, 407 actual FE, 80 completion evaluations and a strict prefix of 73, producing 392 archive points.
- CPU offline metrics and figure generation passed. All distributed Python modules imported successfully, and the removed problem families were rejected by configuration validation and the problem registry.
- The 75-group, 531-run matrix and remaining fixed RE reference data were preserved. Syntax checks, CLI help, release hashes and Git whitespace checks passed.

Native MATLAB/PlatEMO execution remains outside this validation because MATLAB Engine was unavailable. The MATLAB checks above compare retained source; they do not claim a complete benchmark rerun.

## Uniform 100,000-FE protocol checks

- The dataclass default, command-line fallback and benchmark metadata agree on 100,000 total FE. All 25 released problem configurations resolve to an 80,000/20,000 split under the standard settings.
- With MATLAB search and completion stubbed, the actual CLI dispatched all 531 cases with the requested common budget at 50,000, 100,000 and 200,000 FE. An altered benchmark metadata budget also propagated to every case. These checks validate orchestration, not completed optimization runs.
- Pure-EA dispatch uses the same 100,000-FE total. Explicit command-line budgets override configuration-file budgets, and configuration files override the generic default.
- A completed 91,000-FE run is rejected when resuming the 100,000-FE benchmark; a matching-budget, identity- and checksum-matching run is skipped.
- Completion of the existing 400-FE diagnostic input retained its explicit 320/80 allocation, and its freshly generated CPU arrays/checkpoint matched the pre-change output. Historical experiment inputs and results were not rewritten.
- Syntax, CLI help, release-manifest checks and Git whitespace checks passed. The newly standardized full 100,000-FE MATLAB/PlatEMO benchmark has not been executed here.

## Completion and receipt regression checks

- On the same DTLZ2 input (320 EA prefix evaluations, 327 native evaluations), all saved front arrays matched their pre-change counterparts on CPU and on CUDA. The full completion archive had 78 model survivors and the strict archive had 72. The final receipt recorded 80 executed model evaluations and a strict prefix of 73. CPU HV and full-dimensional IGD-infinity matched the previous report.
- MATLAB R2024b and Python evaluated 327 nominal RE91 decisions identically. The real completion CLI finished training, batching, strict merging and JSON serialization on a search-stage input constructed from these MATLAB evaluations. The validation harness supplied the recorded history at the EA bridge. Native NSGA-II initialization on the validation machine requires the missing Statistics and Machine Learning Toolbox.
- The RE35 half-tie check included all 11 half-integers within the gear range and their immediate floating-point neighbors. The first two objectives agreed between MATLAB and Python to within 2e-12 across 327 decisions. At commit `47bf890`, the maximum absolute third-objective difference on these decisions was 0.00949323.
- Old input configurations and unversioned receipts were replayed. New search-only and pure-EA receipts were checked, as were invalid settings, resume identity mismatches, an empty set of above-threshold gaps and a nonfinite proposal. The latter consumed one FE, produced a null novelty diagnostic and was absent from the finite strict front.

After aligning the MATLAB RE35 denominators with the fourth powers in Python, MATLAB R2024b and PyTorch were checked on those same 327 decisions and all 128 corners of the seven-variable box. Across all 455 decisions, the maximum absolute differences for g3 and g4 were 2.23e-16 and 5.56e-17 (upper bounds). All three objectives agreed within tolerance (relative 1e-7, absolute 1e-7). The first two MATLAB objectives on the original inputs were bitwise identical to the saved pre-change values. On those inputs the maximum absolute difference for the third objective decreased to 1.50e-5. This check compares evaluators; the RE35 optimization experiments require fresh runs.

## Per-seed paper tables

The CPU example produced a 392-point strict DTLZ2 archive at 400 matched and 407 actual FE. The distributed per-seed CSV contains only the column header. The reporter rejects it as empty and can be exercised with temporary synthetic paired rows. A full 20-seed historical DTLZ2/NSGA-II group matched the archived quality medians, mean algorithm times and raw paired p-values. Holm corrections depend on all comparisons in the selected report.

For an archived paired case, strict-front arrays and their run metadata were assembled into the current reporting layout. Measuring the arrays and aggregating the resulting ledger as CSV produced byte-identical CSV and LaTeX tables. Exact signed ranks were cross-checked by enumerating signs for small tied and all-zero samples. Missing groups, unpaired seeds, duplicates, mixed budgets, incompatible metric protocols, nonfinite metrics and a bad archive checksum were rejected.

A generated **validation fixture** covering the 75-group schedule produced 1,062 method/seed rows, 150 method summaries and 225 comparison rows; 153 single-seed comparison rows were descriptive. The resulting three backbone tables compiled with IEEEtran. This fixture validates reporting and table layout only.
