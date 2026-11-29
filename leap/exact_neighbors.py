"""Exact preference-space distances from initial neighbors and the final archive."""
from __future__ import annotations

from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree


def final_preference_distances(
    queries, initial_distances, initial_ids, initial_count, surviving_initial_ids,
    complete_preferences, added_preferences, workers=1, block_size=262144, *, tree_factory=cKDTree,
):
    """Reuse the minimum over surviving initial points when it is known.

    An initial closest distance bounds every surviving old point from below.
    If its representative was deleted, an addition no farther away certifies
    the answer. Other deletions need an exact query on the final archive.
    """
    if len(queries) != len(initial_distances) or len(queries) != len(initial_ids):
        raise ValueError("The initial neighbor cache must follow the full candidate array")
    if not len(complete_preferences) or block_size < 1:
        raise ValueError("Expected a nonempty final archive and a positive block size")
    alive = np.zeros(initial_count, dtype=bool)
    alive[surviving_initial_ids] = True
    new_tree = tree_factory(added_preferences) if len(added_preferences) else None
    full_tree = None
    distances = np.empty(len(queries), dtype=np.float64)
    survived_count = certified_deleted = repair_count = 0
    addition_seconds = repair_seconds = 0.0

    for start in range(0, len(queries), block_size):
        stop = min(start + block_size, len(queries))
        view = queries[start:stop]
        old_distance = initial_distances[start:stop]
        survived = alive[initial_ids[start:stop]]
        if new_tree is None:
            new_distance = np.full(len(view), np.inf)
        else:
            tick = perf_counter()
            new_distance = new_tree.query(view, k=1, workers=workers)[0]
            addition_seconds += perf_counter() - tick
        output = distances[start:stop]
        np.minimum(old_distance, new_distance, out=output)
        repair = ~survived & (new_distance > old_distance)
        repaired = int(np.count_nonzero(repair))
        if repaired:
            if full_tree is None:
                full_tree = tree_factory(complete_preferences)
            tick = perf_counter()
            output[repair] = full_tree.query(view[repair], k=1, workers=workers if repaired >= 2048 else 1)[0]
            repair_seconds += perf_counter() - tick
        retained = int(np.count_nonzero(survived))
        survived_count += retained
        repair_count += repaired
        certified_deleted += len(view) - retained - repaired

    details = {
        "candidate_rows": len(queries), "initial_archive_rows": initial_count,
        "retained_initial_rows": len(surviving_initial_ids), "retained_new_rows": len(added_preferences),
        "initial_nearest_survived_rows": survived_count, "deletion_certified_by_addition_rows": certified_deleted,
        "full_archive_fallback_rows": repair_count,
        "addition_query_seconds": addition_seconds, "fallback_seconds": repair_seconds,
        "block_size": block_size,
    }
    return distances, details
