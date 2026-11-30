"""Candidate diagnostics and exact archive finalization for LEAP-GBC."""
from __future__ import annotations
import time
import numpy as np
from scipy.spatial import cKDTree
from .archive import EPS, merge_and_classify_candidates
from .candidate_validation import validate_empirical_candidates
from .holes import build_gap_records

def _empty_training_history(seed: int) -> dict:
    return {
        "epoch": [],
        "train_loss": [],
        "validation_loss": [],
        "best_epoch": None,
        "best_validation_loss": None,
        "train_loss_at_best_epoch": None,
        "generalization_gap_at_best_epoch": None,
        "epochs_trained": 0,
        "main_training_early_stopped": False,
        "main_training_stop_reason": "training_not_required",
        "early_stopping_rule": "no model query was selected",
        "interpretation": "training was skipped because no model query was selected",
        "training_time_seconds": 0.0,
        "train_samples": 0,
        "validation_samples": 0,
        "split_strategy": "not_applicable",
        "split_seed": seed,
        "parameter_count": 0,
    }

def _merge_completion_archive(
    base_x: np.ndarray,
    base_f: np.ndarray,
    model_x: np.ndarray,
    model_f: np.ndarray,
    validation: dict,
    surviving_original_indices=None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Merge every true-evaluated proposal while retaining validation diagnostics."""
    completed_x, completed_f, sources, archive_statuses = (
        merge_and_classify_candidates(
            base_x, base_f, model_x, model_f,
            surviving_original_indices=surviving_original_indices,
        )
    )
    eligible = np.asarray(validation["eligible"], dtype=bool)
    if len(eligible) != len(model_f):
        raise ValueError("Candidate validation and model evaluation counts differ")
    diagnostic_statuses = np.asarray(validation["statuses"], dtype=object).copy()
    diagnostic_statuses[eligible] = archive_statuses[eligible]
    retained = archive_statuses == "model_nondominated"
    return (
        completed_x,
        completed_f,
        sources,
        archive_statuses,
        diagnostic_statuses,
        retained,
    )

def _finalize_completion(
    *,
    base_x,
    base_f,
    model_x,
    model_f,
    total_fe_budget,
    ea_fe_budget,
    ea_archive_fe,
    ea_executed_fe,
    model_fe_budget,
    config,
    observed,
    empirical_ideal,
    empirical_nadir,
    gap_preferences,
    gap_info,
    gap_details,
    training,
    refinement,
    generation_seconds,
    pilot_validation_seconds,
    hole_seconds,
    started,
    surviving_original_indices=None,
    query_workers=1,
    include_gap_records=True,
) -> dict:
    """Finalize the full completion archive and report its empirical diagnostics."""
    if len(model_f) != model_fe_budget:
        raise RuntimeError("Model evaluations do not match their nominal allocation")
    if ea_archive_fe + len(model_f) != total_fe_budget:
        raise RuntimeError("EA archive prefix and nominal completion do not match the budget")

    gap_info.update(
        {
            "training_archive_definition": "cumulative_nondominated_front_of_ea_prefix",
            "training_archive_size": len(base_f),
            "exhaust_model_fe_budget": config.exhaust_model_fe_budget,
            "common_total_fe_budget": total_fe_budget,
            "ea_only_baseline_fe_budget": total_fe_budget,
            "ea_fe_budget": ea_fe_budget,
            "ea_archive_fe": ea_archive_fe,
            "ea_executed_fe": ea_executed_fe,
            "model_fe_budget": model_fe_budget,
            "fill_executed_fe": len(model_f),
            "model_to_ea_fe_budget_ratio": model_fe_budget / ea_fe_budget,
            "model_to_ea_fe_actual_ratio": len(model_f) / ea_executed_fe if ea_executed_fe else None,
            "local_refinement": refinement,
        }
    )
    validation_started = time.perf_counter()
    validation = validate_empirical_candidates(
        base_f,
        gap_preferences,
        model_x,
        model_f,
        empirical_ideal,
        empirical_nadir,
        gap_info["normal_spacing"],
        config.direction_match_factor,
        config.local_front_neighbors,
        config.local_front_error_quantile,
        config.local_front_min_neighbors,
        config.local_front_ridge,
        config.local_front_calibration_samples,
    )
    validation_seconds = (
        pilot_validation_seconds + time.perf_counter() - validation_started
    )
    merge_started = time.perf_counter()
    (
        completed_x,
        completed_f,
        sources,
        archive_statuses,
        hole_statuses,
        accepted,
    ) = _merge_completion_archive(
        base_x, base_f, model_x, model_f, validation, surviving_original_indices,
    )
    eligible = np.asarray(validation["eligible"], dtype=bool)
    query_phases = np.asarray(
        gap_details.get("query_phases", ["hole_fill"] * len(model_f)), dtype=object
    )
    boundary_probe_mask = query_phases == "boundary_probe"
    queried_holes = np.asarray(
        gap_details.get("selected_above_threshold", np.ones(len(model_f), dtype=bool)),
        dtype=bool,
    )
    verified_hole_mask = (
        ~boundary_probe_mask & queried_holes & eligible & accepted
    )
    verified_hole_x = model_x[verified_hole_mask]
    verified_hole_f = model_f[verified_hole_mask]
    verified_keys = {tuple(row) for row in verified_hole_f}
    completed_verified_hole = np.asarray(
        [
            bool(source == 1 and tuple(row) in verified_keys)
            for row, source in zip(completed_f, sources)
        ],
        dtype=bool,
    )
    boundary_survivor_f = model_f[boundary_probe_mask & accepted]
    boundary_keys = {tuple(row) for row in boundary_survivor_f}
    completed_boundary_probe = np.asarray(
        [
            bool(source == 1 and tuple(row) in boundary_keys)
            for row, source in zip(completed_f, sources)
        ],
        dtype=bool,
    )
    positive = np.maximum((completed_f - empirical_ideal) / np.where(
        empirical_nadir - empirical_ideal > EPS,
        empirical_nadir - empirical_ideal, 1.0), 0.0)
    totals = positive.sum(axis=1, keepdims=True)
    coverage_preferences = np.divide(
        positive, totals, out=np.full_like(positive, 1.0 / base_f.shape[1]),
        where=totals > EPS,
    )
    exact_diagnostic_stats = None
    if len(gap_details["candidate_preferences"]):
        if "initial_nearest_ids" in gap_details:
            from .exact_neighbors import final_preference_distances

            if surviving_original_indices is None:
                raise ValueError("Missing original IDs for final preference reuse")
            ids = np.sort(np.asarray(surviving_original_indices, dtype=np.int64))
            old = sources == 0
            if not np.array_equal(old, ids < len(observed)):
                raise ValueError("Final archive does not match the original ID ledger")
            if not np.array_equal(coverage_preferences[old], observed[ids[old]]):
                raise ValueError("Initial and final preferences differ for an unchanged EA row")
            gap_details["final_distances"], exact_diagnostic_stats = final_preference_distances(
                gap_details["candidate_preferences"], gap_details["initial_distances"],
                gap_details["initial_nearest_ids"], len(observed), ids[old],
                coverage_preferences, coverage_preferences[~old], query_workers,
                tree_factory=cKDTree,
            )
        else:
            gap_details["final_distances"] = cKDTree(coverage_preferences).query(
                gap_details["candidate_preferences"], k=1, workers=query_workers
            )[0]
        gap_info["final_max_gap"] = float(gap_details["final_distances"].max())
    else:
        gap_info["final_max_gap"] = 0.0
    gap_info.update(
        {
            "direction_match_limit": validation["direction_limit"],
            "coverage_improving_model_candidates": int(
                np.count_nonzero(validation["coverage_improvement"] > EPS)
            ),
            "local_front_error_limit": validation["front_error_limit"],
            "local_front_fit_error_limit": validation["local_fit_error_limit"],
            "local_front_branch_disagreement_limit": validation[
                "branch_disagreement_limit"
            ],
            "local_front_calibration_samples": validation["calibration_samples"],
            "empirically_valid_model_candidates": int(np.count_nonzero(validation["eligible"])),
            "full_archive_model_survivors": int(np.count_nonzero(accepted)),
            "successful_hole_queries": int(
                np.count_nonzero(verified_hole_mask)
            ),
            "boundary_probe_archive_survivors": int(
                np.count_nonzero(boundary_probe_mask & accepted)
            ),
            "boundary_probe_dominated": int(
                np.count_nonzero(
                    boundary_probe_mask
                    & ~accepted
                    & eligible
                    & (archive_statuses == "model_dominated")
                )
            ),
            "boundary_probe_direction_mismatch": int(
                np.count_nonzero(
                    boundary_probe_mask
                    & ~accepted
                    & (hole_statuses == "model_direction_mismatch")
                )
            ),
            "boundary_probe_unsupported_topology": int(
                np.count_nonzero(
                    boundary_probe_mask
                    & ~accepted
                    & (hole_statuses == "model_unsupported_topology")
                )
            ),
            "boundary_probe_off_empirical_front": int(
                np.count_nonzero(
                    boundary_probe_mask
                    & ~accepted
                    & (hole_statuses == "model_off_empirical_front")
                )
            ),
            "boundary_probe_rejected": int(
                np.count_nonzero(boundary_probe_mask & ~accepted)
            ),
            "boundary_probe_other_rejection": int(
                np.count_nonzero(
                    boundary_probe_mask
                    & ~accepted
                    & ~(
                        (hole_statuses == "model_direction_mismatch")
                        | (hole_statuses == "model_unsupported_topology")
                        | (hole_statuses == "model_off_empirical_front")
                        | (
                            eligible
                            & (archive_statuses == "model_dominated")
                        )
                    )
                )
            ),
            "boundary_probe_discovery_rate": float(
                np.mean(accepted[boundary_probe_mask])
                if np.any(boundary_probe_mask)
                else 0.0
            ),
            "unsupported_topology_model_candidates": int(
                np.count_nonzero(hole_statuses == "model_unsupported_topology")
            ),
            "off_empirical_front_model_candidates": int(
                np.count_nonzero(hole_statuses == "model_off_empirical_front")
            ),
            "archive_admission_rule": "finite_objective_unique_nondominated",
            "hole_diagnostics_do_not_reject_archive_solutions": True,
            "candidate_validation_reference_pf_used": False,
        }
    )
    records = None
    if include_gap_records:
        records = build_gap_records(gap_details, gap_info, hole_statuses, validation, archive_statuses)
    # Internal unbounded thresholds are useful in comparisons. JSON uses null for
    # diagnostics that could not be calibrated, while numerical outputs stay strict.
    unavailable = {}
    for key in ("normal_spacing", "gap_threshold", "direction_match_limit",
                "local_front_error_limit", "local_front_fit_error_limit",
                "local_front_branch_disagreement_limit"):
        if not np.isfinite(gap_info[key]):
            gap_info[key] = None
            unavailable[key] = "insufficient finite calibration or spacing measurements"
    if gap_info.get("extreme_gap_limit") is None:
        unavailable["extreme_gap_limit"] = "no candidate beyond the gap threshold"
    if unavailable:
        gap_info["unavailable_diagnostics"] = unavailable
    merge_seconds = time.perf_counter() - merge_started
    return {
        **({"_exact_experiment_stats": {"final_preference_cache": exact_diagnostic_stats}}
           if exact_diagnostic_stats is not None else {}),
        "observed_preferences": observed,
        "gap_preferences": gap_preferences,
        "gap_info": gap_info,
        **({"gap_records": records} if include_gap_records else {}),
        "model_x": model_x,
        "model_f": model_f,
        "verified_hole_x": verified_hole_x,
        "verified_hole_f": verified_hole_f,
        "completed_x": completed_x,
        "completed_f": completed_f,
        "completed_sources": sources,
        "completed_verified_hole": completed_verified_hole,
        "completed_boundary_probe": completed_boundary_probe,
        "training_history": training,
        "completion_stage_times": {
            "hole_detection": hole_seconds,
            "model_training": training["training_time_seconds"],
            "model_generation_and_true_evaluation": generation_seconds,
            "model_local_refinement": refinement.get("seconds", 0.0),
            "candidate_validation": validation_seconds,
            "merge_filter_and_classification": merge_seconds,
            "completion_internal_total": time.perf_counter() - started,
        },
    }
