"""Run native PlatEMO search and geometry-guided batched archive completion."""
from __future__ import annotations

import argparse
from dataclasses import asdict, fields
import json
from pathlib import Path
import platform
import time

from leap.config import COMPARISON_TOTAL_FE_BUDGET, SUPPORTED_PROBLEMS
from leap.io import ROOT, file_hash, read, write


def configuration(path=None, **overrides):
    from leap.config import ExperimentConfig
    values = read(path) if path else {}
    allowed = {item.name for item in fields(ExperimentConfig)}
    unknown = values.keys() - allowed
    if unknown:
        raise ValueError(f"Unknown configuration fields: {sorted(unknown)}")
    values.update({k: v for k, v in overrides.items() if v is not None})
    for key in ("algorithms", "problems", "algorithm_parameters"):
        if key in values:
            values[key] = tuple(values[key])
    return ExperimentConfig(**values).validate()


def problem_for(name, objectives, dimensions=None):
    from leap.problems import get_problem
    kwargs = {"n_obj": objectives} if name.lower().startswith("dtlz") else {}
    if dimensions is not None:
        kwargs["n_dim"] = dimensions
    return get_problem(name, **kwargs)


def check_device(device, threads):
    import torch
    if threads < 1:
        raise ValueError("threads must be positive")
    torch.set_num_threads(threads)
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Install CUDA-enabled PyTorch, or use --device cpu for a small diagnostic run.")


def new_output(path):
    path = Path(path).resolve()
    path.mkdir(parents=True, exist_ok=False)
    return path


def save_arrays(path, **arrays):
    import numpy as np
    np.savez_compressed(path, **arrays)


def search(config, problem_name, algorithm, output, *, ea_only=False):
    """Save the cumulative nondominated EA prefix and the actual FE ledger."""
    import torch
    import numpy as np
    import matlab.engine
    from leap.archive import standardize_base_result
    from leap.platemo import start_matlab_with_retry, run_platemo_algorithm_timed, validate_problem_consistency

    problem = problem_for(problem_name, config.n_objectives)
    total, nominal, fill = config.resolve_evaluation_budgets(problem.n_dim)
    if ea_only:
        nominal, fill = total, 0
    engine = start_matlab_with_retry(matlab.engine)
    try:
        engine.addpath(str(ROOT / "matlab"), nargout=0)
        started = time.perf_counter()
        _, _, _, hx, hf, fe, _ = run_platemo_algorithm_timed(
            engine, algorithm, problem_name.upper(), config.resolve_population_size(problem.n_dim),
            nominal, problem.n_obj, problem.n_dim, config.platemo_root, config.seed,
            config.algorithm_parameters,
        )
        seconds = time.perf_counter() - started
    finally:
        engine.quit()
    if not len(fe) or not np.array_equal(fe, np.arange(1, len(fe) + 1)) or len(fe) < nominal:
        raise ValueError("PlatEMO must return a contiguous, complete true-evaluation history")
    actual = int(fe[-1])
    strict_fill = total - actual
    if not ea_only and not 0 < strict_fill <= fill:
        raise ValueError("The native EA overshoot leaves no strict completion budget; increase --max-fe")
    prefix = fe <= nominal
    base_x, base_f = standardize_base_result(hx[prefix], hf[prefix])
    validate_problem_consistency(base_x, base_f, problem, config.device,
        config.consistency_sample_size, config.consistency_relative_tolerance, config.consistency_absolute_tolerance)
    save_arrays(output / "ea_archive.npz", base_x=base_x, base_f=base_f,
                history_x=hx, history_f=hf, history_fe=fe)
    write(output / "experiment_config.json", asdict(config))
    receipt = {"problem": problem_name.lower(), "algorithm": algorithm, "seed": config.seed,
        "objectives": problem.n_obj, "dimensions": problem.n_dim, "total_fe": total,
        "ea_archive_fe": nominal, "ea_executed_fe": actual, "fill_executed_fe": fill,
        "fill_used_fe": 0 if ea_only else strict_fill, "ea_seconds": seconds,
        "archive_sha256": file_hash(output / "ea_archive.npz"), "ea_only": ea_only}
    write(output / "ea.json", receipt)
    if ea_only:
        save_arrays(output / "fronts.npz", base_x=base_x, base_f=base_f,
                    strict_x=base_x, strict_f=base_f, strict_sources=np.zeros(len(base_f), dtype=int))
        write(output / "summary.json", {**receipt, "method": "Pure EA", "matched_fe": total,
            "actual_total_fe": actual, "algorithm_seconds": seconds,
            "front_sha256": file_hash(output / "fronts.npz")})
    return receipt


def complete(input_dir, output, *, device=None, threads=14):
    """Train once on the EA archive, then use the frozen geometry-only controller."""
    import torch
    import numpy as np
    from leap.archive import objectives_to_preferences
    from leap.batched_completion import complete_front_batched
    from leap.execution import CompletionExecution
    from leap.modeling import train_model, synchronize
    from leap.platemo import validate_problem_consistency

    input_dir = Path(input_dir).resolve()
    receipt = read(input_dir / "ea.json")
    if receipt["ea_only"]:
        raise ValueError("A pure-EA baseline cannot be used as an 80% completion input")
    if file_hash(input_dir / "ea_archive.npz") != receipt["archive_sha256"]:
        raise ValueError("EA archive checksum mismatch")
    config = configuration(input_dir / "experiment_config.json", device=device)
    check_device(config.device, threads)
    problem = problem_for(receipt["problem"], receipt["objectives"], receipt["dimensions"])
    budget = config.resolve_evaluation_budgets(problem.n_dim)
    if budget != (receipt["total_fe"], receipt["ea_archive_fe"], receipt["fill_executed_fe"]):
        raise ValueError("EA receipt and effective configuration use different FE budgets")
    if config.seed != receipt["seed"]:
        raise ValueError("EA receipt and effective configuration use different seeds")
    strict = receipt["total_fe"] - receipt["ea_executed_fe"]
    if strict != receipt["fill_used_fe"] or not 0 < strict <= budget[2]:
        raise ValueError("Invalid strict-budget completion prefix")
    with np.load(input_dir / "ea_archive.npz", allow_pickle=False) as data:
        base_x, base_f = data["base_x"].copy(), data["base_f"].copy()
    if (base_x.ndim != 2 or base_f.shape != (len(base_x), problem.n_obj)
            or base_x.shape[1] != problem.n_dim or not len(base_x)
            or not np.isfinite(base_x).all() or not np.isfinite(base_f).all()):
        raise ValueError("Invalid EA decision/objective matrices")
    validate_problem_consistency(base_x, base_f, problem, config.device,
        config.consistency_sample_size, config.consistency_relative_tolerance, config.consistency_absolute_tolerance)
    lower, upper = (np.asarray(t.cpu(), dtype=float) for t in (problem.lbound, problem.ubound))
    preferences, _, _ = objectives_to_preferences(base_f)
    model, _, history = train_model(base_x, preferences, lower, upper, problem.n_obj, config, config.seed)
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, output / "model.pt")
    write(output / "training.json", history)
    options = CompletionExecution(remove_duplicate_query=True, reuse_neighbors=True,
        reuse_archive=True, query_workers=threads, support_block_size=16384,
        skip_overwritten_pool_query=True, reuse_support_neighbors_for_goals=True,
        compact_objective_coverage=True, reuse_final_preference_neighbors=True,
        support_leafsize=64, simplify_geometry_bookkeeping=True)
    class CountedProblem:
        n_obj = problem.n_obj
        fe = 0
        def evaluate(self, values):
            self.fe += len(values)
            return problem.evaluate(values)
    counted = CountedProblem()
    synchronize(config.device)
    started = time.perf_counter()
    result = complete_front_batched(base_x, base_f, lower, upper, counted,
        *budget[:2], budget[1], budget[2], config, np.random.default_rng(config.seed), config.seed,
        mechanism_mode="geometry_only", execution=options, strict_fill_fe=strict,
        fitted_model=model, training_history=history)
    synchronize(config.device)
    elapsed = time.perf_counter() - started
    if counted.fe != budget[2] or len(result["model_f"]) != budget[2]:
        raise ValueError("Unexpected true completion FE count")
    arrays = {key: result[key] for key in ("model_x", "model_f", "gap_preferences")}
    arrays.update({f"strict_{key}": result[f"strict_completed_{key}"] for key in ("x", "f", "sources")})
    if not len(arrays["strict_f"]) or not np.isfinite(arrays["strict_f"]).all():
        raise ValueError("Strict-budget output must be finite and nonempty")
    save_arrays(output / "fronts.npz", base_x=base_x, base_f=base_f, **arrays)
    write(output / "batch_history.json", result["gap_info"]["batch_history"])
    write(output / "diagnostics.json", result["gap_info"])
    write(output / "experiment_config.json", asdict(config))
    summary = {**receipt, "method": "LEAP-GBC", "matched_fe": budget[0],
        "actual_total_fe": receipt["ea_executed_fe"] + counted.fe,
        "training_seconds": history["training_time_seconds"], "completion_seconds": elapsed,
        "algorithm_seconds": receipt["ea_seconds"] + history["training_time_seconds"] + elapsed,
        "strict_points": len(arrays["strict_f"]), "device": config.device,
        "torch": torch.__version__, "python": platform.python_version(), "threads": threads,
        "source_manifest_sha256": file_hash(ROOT / "RELEASE_MANIFEST.json"),
        "front_sha256": file_hash(output / "fronts.npz"), "model_sha256": file_hash(output / "model.pt")}
    write(output / "summary.json", summary)
    return summary


def verify():
    manifest = read(ROOT / "RELEASE_MANIFEST.json")
    for name, digest in manifest["files"].items():
        path = (ROOT / name).resolve()
        if not path.is_relative_to(ROOT) or file_hash(path) != digest:
            raise ValueError(f"Release file checksum mismatch: {name}")
    print(f"Verified {len(manifest['files'])} release files.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="action", required=True)
    modes.add_parser("verify", help="Verify the release source and reference-data hashes")
    run = modes.add_parser("run", help="Run native EA search followed by LEAP-GBC")
    run.add_argument("--problem", type=str.lower, choices=SUPPORTED_PROBLEMS, default="dtlz2")
    run.add_argument("--algorithm", choices=("NSGAII", "NSGAIII", "MOEAD"), default="NSGAII")
    run.add_argument("--n-objectives", type=int, default=None)
    run.add_argument("--max-fe", type=int)
    run.add_argument("--population-size", type=int)
    run.add_argument("--seed", type=int, default=None)
    run.add_argument("--config", type=Path)
    run.add_argument("--platemo-root")
    run.add_argument("--ea-only", action="store_true")
    run.add_argument("--search-only", action="store_true", help="Save the 80%% EA prefix for later completion")
    replay = modes.add_parser("complete", help="Complete a portable EA input produced by run --search-only")
    replay.add_argument("--input", type=Path, required=True)
    suite = modes.add_parser("benchmark", help="Run the 531-case benchmark with a shared FE budget")
    suite.add_argument("--platemo-root")
    suite.add_argument("--ea-only", action="store_true")
    suite.add_argument("--max-fe", type=int, help="Override the shared total FE budget for a separate sensitivity experiment")
    suite.add_argument("--algorithm", choices=("NSGAII", "NSGAIII", "MOEAD"))
    suite.add_argument("--skip-completed", action="store_true")
    for sub in (run, replay, suite):
        sub.add_argument("--output", type=Path, required=True)
        sub.add_argument("--device", choices=("cpu", "cuda"), default=None)
        sub.add_argument("--threads", type=int, default=14)
    args = parser.parse_args(argv)
    if args.action == "verify":
        verify()
        return
    if args.action == "complete":
        print(json.dumps(complete(args.input, new_output(args.output), device=args.device, threads=args.threads), indent=2))
        return
    if args.action == "benchmark":
        matrix = read(ROOT / "configs/benchmark.json")
        total_fe = args.max_fe if args.max_fe is not None else matrix["total_fe"]
        if not isinstance(total_fe, int) or total_fe <= 0:
            parser.error("The benchmark FE budget must be a positive integer")
        for group, count in sorted(matrix["groups"].items()):
            problem, algorithm = group.split("__")
            if args.algorithm and algorithm != args.algorithm:
                continue
            name, objectives = problem.split("_")
            for seed in range(matrix["seed"], matrix["seed"] + count):
                folder = args.output / ("EA" if args.ea_only else "LEAP-GBC") / group / f"seed_{seed}"
                if args.skip_completed and (folder / "summary.json").is_file():
                    saved = read(folder / "summary.json")
                    if saved["seed"] != seed or saved["algorithm"] != algorithm or saved["problem"] != name.lower():
                        raise ValueError(f"Completed run identity mismatch: {folder}")
                    if saved.get("matched_fe") != total_fe:
                        raise ValueError(f"Completed run FE budget differs from {total_fe}: {folder}; choose a new output directory")
                    if file_hash(folder / "fronts.npz") != saved["front_sha256"]:
                        raise ValueError(f"Completed run checksum mismatch: {folder}")
                    continue
                call = ["run", "--problem", name.lower(), "--n-objectives", objectives.removesuffix("obj"),
                    "--algorithm", algorithm, "--seed", str(seed), "--max-fe", str(total_fe),
                    "--population-size", str(matrix["RE21_population_size"] if name.lower() == "re21" else matrix["population_size"]),
                    "--output", str(folder),
                    "--threads", str(args.threads)]
                if args.platemo_root:
                    call.extend(["--platemo-root", args.platemo_root])
                if args.device:
                    call.extend(["--device", args.device])
                if args.ea_only:
                    call.append("--ea-only")
                main(call)
        return
    if args.ea_only and args.search_only:
        parser.error("Choose --ea-only or --search-only")
    configured = read(args.config) if args.config else {}
    config = configuration(args.config, algorithms=(args.algorithm,), problems=(args.problem,),
        n_objectives=args.n_objectives, seed=args.seed, runs=1, device=args.device, ea_only=False,
        max_fe=args.max_fe if args.max_fe is not None else configured.get("max_fe", COMPARISON_TOTAL_FE_BUDGET),
        population_size=args.population_size if args.population_size is not None else configured.get("population_size", 100 if args.problem.lower() == "re21" else 91),
        platemo_root=args.platemo_root)
    check_device(config.device, args.threads)
    if not config.platemo_root or not Path(config.platemo_root).is_dir():
        parser.error("Set --platemo-root or PLATEMO_ROOT to an installed PlatEMO directory")
    problem_for(args.problem, config.n_objectives)
    # Validate the MATLAB dependency before creating an output directory.
    try:
        import matlab.engine
    except ImportError as error:
        raise RuntimeError("Install MATLAB Engine for Python for your MATLAB release") from error
    output = new_output(args.output)
    receipt = search(config, args.problem, args.algorithm, output, ea_only=args.ea_only)
    if not args.ea_only and not args.search_only:
        receipt = complete(output, output, device=config.device, threads=args.threads)
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
