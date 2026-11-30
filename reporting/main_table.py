"""Build paired quality and timing tables from strict-front run metrics."""
import argparse
import csv
import math
import re
import warnings
from collections import defaultdict
from pathlib import Path
from statistics import mean, median
from tempfile import TemporaryDirectory

import numpy as np
from scipy.stats import rankdata

from leap.io import ROOT, read

GBC = "LEAP-GBC"
# Positive orientation means larger is better.
QUALITY = {"hypervolume": 1, "full_dimensional_igd_infinity": -1, "points": 1}
COLUMNS = ("problem", "objectives", "algorithm", "seed", "method", "matched_fe",
           "actual_total_fe", *QUALITY, "algorithm_seconds", "reference_points",
           "normalization", "hypervolume_estimator")
OPTIONAL = ("front_sha256", "metric_protocol_sha256")


def csv_rows(paths):
    for path in paths:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            missing = set(COLUMNS) - set(reader.fieldnames or [])
            if missing:
                raise ValueError(f"{path}: missing columns {sorted(missing)}")
            for i, row in enumerate(reader, 2):
                yield row, f"{path} (row {i})"


def run_rows(root, platemo_root):
    from reporting.summarize import measure

    cache = {}
    for receipt in sorted(root.rglob("summary.json")):
        entry = read(receipt)
        actual_ea, actual_fill = entry["ea_executed_fe"], entry["fill_executed_fe"]
        if (entry["matched_fe"] != entry["total_fe"]
                or entry["actual_total_fe"] != actual_ea + actual_fill):
            raise ValueError(f"{receipt}: inconsistent total or actual FE")
        if entry["method"] == GBC and not (
            entry["ea_archive_fe"] == entry["matched_fe"] * 80 // 100
            and entry["ea_archive_fe"] + actual_fill == entry["matched_fe"]
            and actual_ea + entry["fill_used_fe"] == entry["matched_fe"]
            and 0 < entry["fill_used_fe"] <= actual_fill
        ):
            raise ValueError(f"{receipt}: inconsistent completion FE ledger")
        if entry["method"] == "Pure EA" and not (
            actual_fill == entry["fill_used_fe"] == 0
            and entry["ea_archive_fe"] == entry["matched_fe"]
        ):
            raise ValueError(f"{receipt}: inconsistent pure-EA ledger")
        yield measure(receipt.parent, platemo_root=platemo_root, reference_cache=cache), str(receipt)


def checked_row(raw, location, budget):
    try:
        row = {k: raw[k] for k in COLUMNS}
        for k in ("objectives", "seed", "matched_fe", "actual_total_fe", "points", "reference_points"):
            row[k] = int(str(row[k]))
        for k in ("hypervolume", "full_dimensional_igd_infinity", "algorithm_seconds"):
            row[k] = float(row[k])
            if not math.isfinite(row[k]) or row[k] < 0:
                raise ValueError(f"invalid {k}")
        if row["matched_fe"] != budget or row["actual_total_fe"] < budget:
            raise ValueError(f"expected {budget} matched FE, got {row['matched_fe']} matched / {row['actual_total_fe']} actual")
        if min(row["points"], row["reference_points"]) < 1 or row["objectives"] < 2:
            raise ValueError("invalid archive size, reference count or objective count")
        row["problem"] = row["problem"].strip().lower()
        row["algorithm"] = row["algorithm"].strip().upper()
        row["method"] = row["method"].strip()
        row["normalization"] = row["normalization"].strip().replace("\\", "/")
        if not row["normalization"] or not row["hypervolume_estimator"]:
            raise ValueError("missing normalization or HV estimator")
        for k in OPTIONAL:
            row[k] = raw.get(k, "")
            if row[k] and not re.fullmatch(r"[0-9a-f]{64}", row[k]):
                raise ValueError(f"invalid {k}")
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        raise ValueError(f"{location}: {exc}") from exc
    return row


def signed_rank(gains):
    """Exact two-sided signed-rank test, dropping zeros and using midranks for ties."""
    values = np.asarray([d for d in gains if d != 0])
    if not len(values):
        return 1.0, 0
    ranks = np.rint(2 * rankdata(abs(values))).astype(int)
    observed = int(ranks[values > 0].sum())
    total = int(ranks.sum())
    ways = [1] + [0] * total
    end = 0
    for rank in ranks.tolist():
        for k in range(end, -1, -1):
            ways[k + rank] += ways[k]
        end += rank
    signed = 2 * observed - total
    tail = sum(n for k, n in enumerate(ways) if abs(2 * k - total) >= abs(signed))
    return tail / (2 ** len(values)), int(np.sign(signed))


def expected_cases(matrix):
    cases = {}
    for key, count in matrix["groups"].items():
        instance, ea = key.split("__")
        problem, objectives = instance.split("_")
        cases[problem.lower(), int(objectives.removesuffix("obj")), ea] = set(
            range(matrix["seed"], matrix["seed"] + count))
    return cases


def summarize_rows(inputs, matrix, methods, budget, subset):
    expected = expected_cases(matrix)
    groups = defaultdict(lambda: defaultdict(dict))
    protocols = {}
    for raw, location in inputs:
        row = checked_row(raw, location, budget)
        key = (row["problem"], row["objectives"], row["algorithm"])
        seed, method = row["seed"], row["method"]
        if key not in expected or seed not in expected[key]:
            raise ValueError(f"{location}: unexpected benchmark case {key}, seed {seed}")
        if method not in methods:
            raise ValueError(f"{location}: unexpected method {method!r}; check --baselines")
        if seed in groups[key][method]:
            raise ValueError(f"{location}: duplicate {key}, {method}, seed {seed}")
        # All backbones and methods on the same instance must share a metric protocol.
        protocol = (row["reference_points"], row["hypervolume_estimator"],
                    row["metric_protocol_sha256"] or row["normalization"])
        if protocols.setdefault(key[:2], protocol) != protocol:
            raise ValueError(f"{location}: incompatible reference or HV protocol for {key[:2]}")
        groups[key][method][seed] = row

    if not groups:
        raise ValueError("No per-seed results found")
    if not subset and set(expected) != set(groups):
        raise ValueError(f"Missing {len(set(expected) - set(groups))} scheduled groups")
    ledger, summaries, tests = [], [], []
    for key, data in sorted(groups.items()):
        if set(data) != set(methods):
            raise ValueError(f"{key}: missing methods {sorted(set(methods) - set(data))}")
        seeds = sorted(data[GBC])
        if not subset and set(seeds) != expected[key]:
            raise ValueError(f"{key}: expected seeds {sorted(expected[key])}; got {seeds}")
        info = dict(zip(("problem", "objectives", "algorithm"), key),
                    matched_fe=budget, n=len(seeds))
        for method in methods:
            if set(data[method]) != set(seeds):
                raise ValueError(f"{key}: seed sets differ for {GBC} and {method}")
            rows = [data[method][s] for s in seeds]
            ledger.extend(rows)
            summaries.append({**info, "method": method,
                              **{f"median_{k}": median(r[k] for r in rows) for k in QUALITY},
                              "mean_algorithm_seconds": mean(r["algorithm_seconds"] for r in rows)})
        for baseline in methods[1:]:
            for metric, orientation in QUALITY.items():
                delta = np.round([data[GBC][s][metric] - data[baseline][s][metric] for s in seeds], 12)
                gains = delta * orientation
                p, direction = signed_rank(gains) if len(seeds) > 1 else (None, None)
                tests.append({**info, "baseline": baseline, "metric": metric,
                              "median_delta_gbc_minus_baseline": median(delta),
                              "better_seeds": int(sum(gains > 0)), "tied_seeds": int(sum(gains == 0)),
                              "worse_seeds": int(sum(gains < 0)), "signed_rank_direction": direction,
                              "p": p, "p_holm": None, "result": "descriptive" if p is None else "="})
    for metric in QUALITY:
        family = sorted((t for t in tests if t["metric"] == metric and t["p"] is not None),
                        key=lambda t: t["p"])
        adjusted = 0.0
        for i, test in enumerate(family):
            adjusted = min(1.0, max(adjusted, (len(family) - i) * test["p"]))
            test["p_holm"] = adjusted
            if adjusted <= 0.05:
                test["result"] = "+" if test["signed_rank_direction"] > 0 else "-"
    if any(not r["metric_protocol_sha256"] for r in ledger):
        warnings.warn("Some CSVs lack protocol hashes. Verify their reference fronts, normalization and HV settings from the original runs.")
    return ledger, summaries, tests


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def latex_tables(summaries, methods, subset):
    """One two-column IEEEtran table per backbone, with no extra LaTeX packages."""
    output = []
    for ea in sorted({r["algorithm"] for r in summaries}):
        panel = [r for r in summaries if r["algorithm"] == ea]
        budget = panel[0]["matched_fe"]
        instances = defaultdict(dict)
        for r in panel:
            instances[r["problem"], r["objectives"]][r["method"]] = r
        metrics = ("median_hypervolume", "median_full_dimensional_igd_infinity",
                   "median_points", "mean_algorithm_seconds")
        titles = (r"HV $\uparrow$", r"IGD$_\infty$ $\downarrow$", "Points", "Time (s)")
        n = len(methods)
        columns = "lrr" + "r" * (4*n)
        scope = "Subset: " if subset else ""
        output.extend([r"\begin{table*}[t]", r"\centering\scriptsize\setlength{\tabcolsep}{3pt}",
                       rf"\caption{{{scope}{ea} at {budget:,} matched FE. Quality and size are medians; time is the arithmetic mean.}}",
                       rf"\begin{{tabular}}{{{columns}}}", r"\hline",
                       "Problem & $M$ & $n$ & " + " & ".join(rf"\multicolumn{{{n}}}{{c}}{{{t}}}" for t in titles) + r" \\",
                       " & & & " + " & ".join(methods * 4) + r" \\ \hline"])
        for (problem, m), by_method in instances.items():
            cells = [f"{by_method[method][k]:.6g}" for k in metrics for method in methods]
            output.append(" & ".join([problem.upper(), str(m), str(by_method[GBC]["n"]), *cells]) + r" \\")
        output.extend([r"\hline", r"\end{tabular}", r"\end{table*}", ""])
    return "\n".join(output)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--runs", type=Path, help="Root containing per-run summary.json and fronts.npz")
    source.add_argument("--csv", type=Path, nargs="+", help="One or more metrics.csv or per_seed.csv files")
    parser.add_argument("--output", type=Path, required=True, help="New directory for the report")
    parser.add_argument("--baselines", nargs="+", default=["Pure EA"], help="Exact comparator names in the input")
    parser.add_argument("--budget", type=int, help="Expected matched FE (default: benchmark.json)")
    parser.add_argument("--subset", action="store_true", help="Allow a balanced subset of scheduled groups and seeds")
    parser.add_argument("--platemo-root", help="PlatEMO directory for uncached DTLZ references in --runs mode")
    args = parser.parse_args(argv)
    methods = [GBC, *args.baselines]
    if len(set(methods)) != len(methods) or any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 .()/+-]*", m) for m in methods):
        parser.error("method names must be distinct and contain plain text")
    matrix = read(ROOT / "configs/benchmark.json")
    budget = matrix["total_fe"] if args.budget is None else args.budget
    if budget < 1 or args.output.exists():
        parser.error("--budget must be positive and --output must be a new directory")
    try:
        inputs = csv_rows(args.csv) if args.csv else run_rows(args.runs, args.platemo_root)
        ledger, table, tests = summarize_rows(inputs, matrix, methods, budget, args.subset)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.output.parent) as temp:
            stage = Path(temp) / "report"
            stage.mkdir()
            write_csv(stage / "per_seed.csv", ledger)
            write_csv(stage / "main_table.csv", table)
            write_csv(stage / "paired_tests.csv", tests)
            (stage / "main_table.tex").write_text(latex_tables(table, methods, args.subset), encoding="utf-8")
            stage.rename(args.output)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(2, f"main_table: {exc}\n")
    print(f"{len(ledger)} method/seed rows, {len(table)} method summaries, {len(tests)} paired comparisons -> {args.output}")


if __name__ == "__main__":
    main()
