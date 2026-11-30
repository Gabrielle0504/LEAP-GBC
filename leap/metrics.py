"""Fair, reusable quality metrics for saved multi-objective archives."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import qmc

from .archive import nondominated_indices


def _as_vector(value: Any, n_objectives: int, name: str) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    vector = np.asarray(value, dtype=float).reshape(-1)
    if len(vector) != n_objectives or not np.isfinite(vector).all():
        raise ValueError(f"{name} must contain {n_objectives} finite values")
    return vector


def resolve_normalization_points(
    problem_name: str,
    problem: Any,
    n_objectives: int,
    project_root: Path | None = None,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Resolve fixed benchmark ideal/nadir points without using run outcomes."""
    root = project_root or Path(__file__).resolve().parents[1]
    family = "RE" if problem_name.lower().startswith("re") else "DTLZ_WFG"
    directory = root / "data" / family / "ideal_nadir_points"
    suffix = problem_name.upper() if family == "RE" else problem_name.lower()
    ideal_path = directory / f"ideal_point_{suffix}.dat"
    nadir_path = directory / f"nadir_point_{suffix}.dat"

    if ideal_path.exists() and nadir_path.exists():
        ideal = np.loadtxt(ideal_path, dtype=float).reshape(-1)
        nadir = np.loadtxt(nadir_path, dtype=float).reshape(-1)
        if len(ideal) == n_objectives and len(nadir) == n_objectives:
            source = f"benchmark_files:{ideal_path.relative_to(root)}|{nadir_path.relative_to(root)}"
            _validate_normalization(ideal, nadir)
            return ideal, nadir, source

    ideal_value = getattr(problem, "ideal_point", np.zeros(n_objectives, dtype=float))
    nadir_value = getattr(problem, "nadir_point", None)
    if nadir_value is None:
        raise ValueError(f"No fixed nadir point is defined for {problem_name}")
    ideal = _as_vector(ideal_value, n_objectives, "ideal point")
    nadir = _as_vector(nadir_value, n_objectives, "nadir point")
    _validate_normalization(ideal, nadir)
    return ideal, nadir, "problem_definition"


def load_benchmark_reference_front(
    problem_name: str,
    n_objectives: int,
    project_root: Path | None = None,
) -> tuple[np.ndarray, str]:
    """Load a fixed full-dimensional reference PF shipped with the project."""
    root = project_root or Path(__file__).resolve().parents[1]
    family = "RE" if problem_name.lower().startswith("re") else "DTLZ_WFG"
    suffix = problem_name.upper() if family == "RE" else problem_name.lower()
    path = root / "data" / family / "ParetoFront" / f"{suffix}.dat"
    if not path.is_file():
        raise FileNotFoundError(f"No benchmark reference PF exists for {problem_name}: {path}")
    values = np.asarray(np.loadtxt(path, dtype=float), dtype=float)
    if values.ndim == 1:
        values = values.reshape(1, -1)
    if values.ndim != 2 or values.shape[1] != n_objectives:
        raise ValueError(
            f"Reference PF for {problem_name} must have {n_objectives} columns, "
            f"got {values.shape}"
        )
    values = np.unique(values[np.isfinite(values).all(axis=1)], axis=0)
    if not len(values):
        raise ValueError(f"Reference PF for {problem_name} contains no finite rows")
    return values, f"benchmark_file:{path.relative_to(root).as_posix()}"


def _validate_normalization(ideal: np.ndarray, nadir: np.ndarray) -> None:
    if not np.isfinite(ideal).all() or not np.isfinite(nadir).all():
        raise ValueError("HV normalization points must be finite")
    if np.any(nadir <= ideal):
        raise ValueError("Every HV nadir component must be greater than its ideal component")


def _prepare_hv_points(points: np.ndarray, reference: np.ndarray) -> np.ndarray:
    values = np.asarray(points, dtype=float)
    reference = np.asarray(reference, dtype=float).reshape(-1)
    if values.ndim != 2 or values.shape[1] != len(reference):
        raise ValueError("points and reference dimensions do not match")
    if not np.isfinite(reference).all() or np.any(reference <= 0):
        raise ValueError("reference must contain positive finite values")
    values = values[np.isfinite(values).all(axis=1)]
    if not len(values):
        return np.empty((0, len(reference)), dtype=float)
    # The external ideal is the lower boundary of the normalized HV box.
    values = np.maximum(values, 0.0)
    values = values[np.all(values < reference, axis=1)]
    if not len(values):
        return np.empty((0, len(reference)), dtype=float)
    values = np.unique(values, axis=0)
    return values[nondominated_indices(values)]


def _exact_hypervolume_3d(points: np.ndarray, reference: np.ndarray) -> float:
    """Sweep objective 3 with an exact logarithmic-time active 2-D frontier."""
    order = np.lexsort((points[:, 1], points[:, 0], points[:, 2]))
    ordered = points[order]
    x_coordinates = np.unique(ordered[:, 0])
    active_y = np.full(len(x_coordinates), np.inf)
    fenwick = np.zeros(len(x_coordinates) + 1, dtype=int)

    def add(index: int, delta: int) -> None:
        cursor = index + 1
        while cursor < len(fenwick):
            fenwick[cursor] += delta
            cursor += cursor & -cursor

    def prefix_count(end: int) -> int:
        total = 0
        cursor = end
        while cursor > 0:
            total += int(fenwick[cursor])
            cursor -= cursor & -cursor
        return total

    def kth(order_index: int) -> int:
        if order_index <= 0 or order_index > prefix_count(len(x_coordinates)):
            return -1
        index = 0
        bit = 1 << (len(fenwick).bit_length() - 1)
        while bit:
            candidate = index + bit
            if candidate < len(fenwick) and fenwick[candidate] < order_index:
                index = candidate
                order_index -= int(fenwick[candidate])
            bit >>= 1
        return index

    def predecessor(index: int) -> int:
        count = prefix_count(index)
        return kth(count) if count else -1

    def successor(index: int) -> int:
        before = prefix_count(index)
        total = prefix_count(len(x_coordinates))
        return kth(before + 1) if before < total else -1

    def next_active(index: int) -> int:
        through = prefix_count(index + 1)
        total = prefix_count(len(x_coordinates))
        return kth(through + 1) if through < total else -1

    def contribution(index: int, next_index: int) -> float:
        next_x = reference[0] if next_index < 0 else x_coordinates[next_index]
        return float((next_x - x_coordinates[index]) * (reference[1] - active_y[index]))

    area = 0.0
    volume = 0.0
    start = 0

    while start < len(ordered):
        level = ordered[start, 2]
        end = start + 1
        while end < len(ordered) and ordered[end, 2] == level:
            end += 1

        for x_value, y_value in ordered[start:end, :2]:
            position = int(np.searchsorted(x_coordinates, x_value))
            previous = predecessor(position)
            if previous >= 0 and active_y[previous] <= y_value:
                continue
            if np.isfinite(active_y[position]) and active_y[position] <= y_value:
                continue
            first = successor(position)
            if previous >= 0:
                area -= contribution(previous, first)
            removed: list[int] = []
            cursor = first
            while cursor >= 0 and active_y[cursor] >= y_value:
                following = next_active(cursor)
                area -= contribution(cursor, following)
                removed.append(cursor)
                cursor = following
            for index in removed:
                add(index, -1)
                active_y[index] = np.inf
            if np.isfinite(active_y[position]):
                # An active point at the same x coordinate was included above.
                add(position, -1)
                active_y[position] = np.inf
            active_y[position] = float(y_value)
            add(position, 1)
            following = next_active(position)
            if previous >= 0:
                area += contribution(previous, position)
            area += contribution(position, following)

        next_level = ordered[end, 2] if end < len(ordered) else reference[2]
        volume += area * (next_level - level)
        start = end
    return float(volume)


def _exact_hypervolume(points: np.ndarray, reference: np.ndarray) -> float:
    if not len(points):
        return 0.0
    if points.shape[1] == 1:
        return float(reference[0] - np.min(points[:, 0]))
    if points.shape[1] == 2:
        ordered = points[np.argsort(points[:, 0], kind="stable")]
        area = 0.0
        previous_y = reference[1]
        for x_value, y_value in ordered:
            if y_value < previous_y:
                area += (reference[0] - x_value) * (previous_y - y_value)
                previous_y = y_value
        return float(area)
    if points.shape[1] == 3:
        return _exact_hypervolume_3d(points, reference)
    levels = np.unique(points[:, -1])
    boundaries = np.concatenate((levels, [reference[-1]]))
    volume = 0.0
    for index, level in enumerate(levels):
        width = boundaries[index + 1] - level
        if width <= 0:
            continue
        active = points[points[:, -1] <= level, :-1]
        volume += _exact_hypervolume(active, reference[:-1]) * width
    return float(volume)


def hypervolume(
    normalized_objectives: np.ndarray,
    reference: np.ndarray,
    monte_carlo_samples: int = 131072,
    seed: int = 2026,
) -> tuple[float, str]:
    """Return minimization HV; exact through 3-D and Sobol-estimated above 3-D."""
    reference = np.asarray(reference, dtype=float).reshape(-1)
    points = _prepare_hv_points(normalized_objectives, reference)
    if len(reference) <= 3:
        method = "exact_sweep" if len(reference) > 1 else "exact_interval"
        return _exact_hypervolume(points, reference), method
    if not len(points):
        return 0.0, "sobol_qmc"
    if monte_carlo_samples <= 0:
        raise ValueError("monte_carlo_samples must be positive")

    sampler = qmc.Sobol(d=len(reference), scramble=True, seed=seed)
    exponent = int(np.ceil(np.log2(monte_carlo_samples)))
    samples = sampler.random_base2(exponent)[:monte_carlo_samples] * reference
    dominated_count = 0
    for start in range(0, len(samples), 4096):
        sample_chunk = samples[start : start + 4096]
        dominated = np.zeros(len(sample_chunk), dtype=bool)
        for point_start in range(0, len(points), 256):
            pending = np.flatnonzero(~dominated)
            if not len(pending):
                break
            point_chunk = points[point_start : point_start + 256]
            dominated[pending] = np.any(
                np.all(point_chunk[:, None, :] <= sample_chunk[pending][None, :, :], axis=2),
                axis=0,
            )
        dominated_count += int(np.count_nonzero(dominated))
    box_volume = float(np.prod(reference))
    return box_volume * dominated_count / len(samples), "sobol_qmc"
