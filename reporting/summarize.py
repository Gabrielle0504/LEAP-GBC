"""Report strict-budget archives; reference data are used only offline."""
from __future__ import annotations
import argparse
import csv
import hashlib
import os
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree
from leap.io import ROOT, file_hash, read, write
from leap.metrics import hypervolume, load_benchmark_reference_front, resolve_normalization_points
from leap.problems import get_problem


def measure(run, reference=None, ideal=None, nadir=None, platemo_root=None, reference_cache=None):
    """Compute strict-front metrics without rendering; batch callers share generated references."""
    receipt = read(run / "summary.json")
    config = read(run / "experiment_config.json")
    if file_hash(run / "fronts.npz") != receipt["front_sha256"]:
        raise ValueError(f"Run archive checksum mismatch: {run}")
    with np.load(run / "fronts.npz", allow_pickle=False) as data:
        front = data["strict_f"].copy()
    if front.ndim != 2 or not len(front) or not np.isfinite(front).all():
        raise ValueError(f"Invalid strict front: {run}")
    m = front.shape[1]
    if receipt["objectives"] != m or ("strict_points" in receipt and receipt["strict_points"] != len(front)):
        raise ValueError(f"Front and receipt disagree: {run}")
    name = receipt["problem"]
    problem = get_problem(name, n_obj=m) if name.startswith("dtlz") else get_problem(name)
    if reference:
        ref = np.loadtxt(reference, ndmin=2)
    elif (run / "report_reference.npz").is_file():
        with np.load(run / "report_reference.npz", allow_pickle=False) as data:
            ref = data["reference"].copy()
    else:
        try:
            ref = load_benchmark_reference_front(name, m)[0]
        except (ValueError, FileNotFoundError):
            if not name.startswith("dtlz"):
                raise
            location = platemo_root or os.environ.get("PLATEMO_ROOT") or config["platemo_root"]
            sample_count = config["igd_infinity_reference_samples"]
            key = (name, m, receipt["dimensions"], sample_count, location)
            if reference_cache is not None and key in reference_cache:
                ref = reference_cache[key]
            else:
                import matlab.engine
                from leap.platemo import reference_front, start_matlab_with_retry
                engine = start_matlab_with_retry(matlab.engine)
                try:
                    engine.addpath(str(ROOT / "matlab"), nargout=0)
                    ref = reference_front(engine, name, m, receipt["dimensions"], sample_count, location)
                finally:
                    engine.quit()
                if reference_cache is None:
                    np.savez_compressed(run / "report_reference.npz", reference=ref)
                else:
                    reference_cache[key] = ref
    if (ideal is None) != (nadir is None):
        raise ValueError("Provide both --ideal and --nadir")
    if ideal is None:
        lo, hi, normalization = resolve_normalization_points(name, problem, m)
    else:
        lo, hi = np.loadtxt(ideal).reshape(-1), np.loadtxt(nadir).reshape(-1)
        normalization = "user_supplied_fixed_reference_files"
    if (ref.ndim != 2 or ref.shape[1] != m or not len(ref) or not np.isfinite(ref).all()
            or lo.shape != (m,) or hi.shape != (m,) or not np.isfinite(lo).all()
            or not np.isfinite(hi).all() or np.any(hi <= lo)):
        raise ValueError("Reference, ideal and nadir must match the objective dimension and be finite")
    normalized = (front - lo) / (hi - lo)
    reference_normalized = (ref - lo) / (hi - lo)
    hv, estimator = hypervolume(normalized, np.full(m, config["hypervolume_reference_value"]),
        config["hypervolume_monte_carlo_samples"], config["hypervolume_seed"])
    distances = cKDTree(normalized).query(reference_normalized)[0]
    # Hash the actual numerical protocol, independent of file paths and OS endianness.
    digest = hashlib.sha256()
    for array in (lo, hi, ref, [config["hypervolume_reference_value"]]):
        digest.update(np.asarray(array, dtype="<f8").tobytes())
    if m > 3:
        digest.update(np.asarray([config["hypervolume_monte_carlo_samples"],
                                  config["hypervolume_seed"]], dtype="<i8").tobytes())
    metrics = {"method": receipt["method"], "problem": name, "objectives": m,
        "algorithm": receipt["algorithm"], "seed": receipt["seed"],
        "matched_fe": receipt["matched_fe"], "actual_total_fe": receipt["actual_total_fe"],
        "points": len(front), "hypervolume": hv, "hypervolume_estimator": estimator,
        "full_dimensional_igd_infinity": float(distances.max()),
        "reference_points": len(ref), "normalization": normalization,
        "algorithm_seconds": receipt["algorithm_seconds"], "front_sha256": receipt["front_sha256"],
        "metric_protocol_sha256": digest.hexdigest()}
    return metrics


def summarize(run, reference=None, ideal=None, nadir=None, platemo_root=None):
    metrics = measure(run, reference, ideal, nadir, platemo_root)
    write(run / "metrics.json", metrics)
    name, m = metrics["problem"], metrics["objectives"]
    with np.load(run / "fronts.npz", allow_pickle=False) as data:
        front, base, sources = data["strict_f"], data["base_f"], data["strict_sources"]
    fig = plt.figure(figsize=(7, 5))
    ax = fig.add_subplot(111, projection="3d" if m >= 3 else None)
    for values, color, label in [(base, "#3976c6", "EA archive"),
            (front[sources == 1], "#d85645", "LEAP-GBC retained")]:
        if len(values):
            ax.scatter(*values[:, :min(m, 3)].T, s=7, alpha=0.7, color=color, label=label)
    ax.set_xlabel("f1"); ax.set_ylabel("f2")
    if m >= 3:
        ax.set_zlabel("f3")
    ax.set_title(f"{name.upper()} / {metrics['algorithm']} / seed {metrics['seed']}" +
        (f"\nFirst 3 of {m} objectives" if m > 3 else ""))
    ax.legend()
    fig.savefig(run / "pareto_front.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--reference", type=Path, help="Fixed full-dimensional reference PF (.dat)")
    parser.add_argument("--ideal", type=Path)
    parser.add_argument("--nadir", type=Path)
    parser.add_argument("--platemo-root", help="PlatEMO directory for generating an uncached DTLZ reference")
    args = parser.parse_args()
    metrics = summarize(args.run, args.reference, args.ideal, args.nadir, args.platemo_root)
    with (args.run / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(metrics))
        writer.writeheader(); writer.writerow(metrics)
    print(metrics)


if __name__ == "__main__":
    main()
