# Release cleanup record

The GitHub release is built in an independent directory. The original working tree, manuscript and experiment outputs remain intact locally. No local historical file was destroyed.

| Original content | Release decision | Reason |
|---|---|---|
| `versions/LEAP-GBC/leap/` | Promote to `leap/` | This is the checked source used by the final benchmark. |
| Root `leap/` implementation | Exclude | Earlier submitted/Phase-1 implementation; keeping both makes the algorithm entry ambiguous. |
| `versions/LEAP-GBC/worker.py`, `protocol.py`, `release.json` | Replace orchestration with `run_leap_gbc.py` and `configs/benchmark.json` | Historical worker embeds server paths, a special RE91 replay and monkeypatch-based model injection. |
| `versions/submitted_before_phase1_20261106.*` | Exclude | Duplicate historical snapshot unrelated to the final execution path. |
| `run_leap.py`, `run_phase1_comparison.py` | Exclude | Submitted controller and historical comparison entry points. |
| `scripts/run_stage1_ratio.sh`, `run_stage1_pure_ea.sh`, `run_stage2_method.sh` | Exclude | Old experiment stages, splits and server defaults. |
| `scripts/run_leap_gbc.py` | Replace with root entry | Historical entry only replays pre-existing machine-specific archives. |
| `scripts/verify_phase1_results.py` and `tests/` including fixtures | Exclude | Test/audit scripts, as requested. Release validation is run separately and documented. |
| `scripts/generate_leap_gbc_visualization.py`, `organize_results.py` | Exclude | Depend on the historical result layout; a portable offline summary replaces them. |
| `scripts/generate_re91_nominal_reference.py` | Exclude | One-time construction utility; the fixed reference data and provenance are distributed. |
| Old `reporting/` Stage A/B, ratio, budget and Phase-1 tools | Replace with `reporting/summarize.py` | Only strict-budget offline reporting is needed by the main pipeline. |
| `data/archived_benchmarks_17ff353/`, `data/F/` | Exclude | Historical alternatives or empty folders; current benchmark reference files remain. |
| Historical audit/protocol documents and iterative figure exports | Exclude | Development records; replace with release-focused documentation. |
| `results/`, `paper/`, caches, logs and local credentials/configuration | Exclude | Local artifacts outside the executable release. |

Algorithm changes are deliberately narrow: the old runner is reduced to its three archive-finalization helpers; the batching API accepts an explicitly pretrained model instead of worker monkeypatches; default configuration selects the final geometry-guided 80:20 strategy. Geometry, model training, local refinement, candidate diagnostics and exact-neighbor logic come from the frozen source. The original file hashes are retained in `original_source_manifest.json`; `RELEASE_MANIFEST.json` describes the distributed release after cleanup.

## Mainline-only cleanup

The follow-up cleanup removes 13 unreachable Python functions, seven extra problem classes, seven MATLAB wrappers and 21 matching reference/normalization files. The retained scope is DTLZ2, DTLZ7, RE21, RE31, RE32, RE34, RE35, RE37, RE41, RE61 and RE91. Problem selection is restricted consistently in the CLI, configuration validation, Python registry and MATLAB bridge.

| File | Removed definitions |
|---|---|
| `leap/archive.py` | `merge_nondominated`, `classify_model_candidates` |
| `leap/holes.py` | `adapt_gap_preferences`, `select_boundary_probe_preferences` |
| `leap/local_refinement.py` | `interpolate_archive_decisions` |
| `leap/metrics.py` | `normalize_objectives`, `archive_hypervolume_report`, `projected_igd_infinity`, `pang_projection_references`, `pang_projected_igd_infinity`, `archive_igd_infinity_report` |
| `leap/platemo.py` | `run_platemo_algorithm`; the active timed bridge remains |
| `leap/problems.py` | `closest_value` and classes RE24, RE42, DTLZ1, DTLZ3, DTLZ4, DTLZ5, DTLZ6 |
| `matlab/logged_problems/` | `LoggedDTLZ1.m`, `LoggedDTLZ3.m`, `LoggedDTLZ4.m`, `LoggedDTLZ5.m`, `LoggedDTLZ6.m` |
| `matlab/re_problems/` | `RE24.m`, `RE42.m`; matching shared-base methods/cases and the unused `nearest` helper |
| `data/` | The Pareto-front, ideal-point and nadir-point files for the seven removed problem families |

The active model, geometry controller, local refinement, validation, exact-neighbor logic and strict-budget archive construction are retained. The cumulative-evaluation logger and seed reset remain necessary for reproducible EA inputs.
