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
