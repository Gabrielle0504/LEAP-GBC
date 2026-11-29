"""Optional exact-computation controls for the isolated efficiency experiment."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CompletionExecution:
    remove_duplicate_query: bool = True
    reuse_neighbors: bool = True
    reuse_archive: bool = True
    query_workers: int = 1
    support_block_size: int = 16384
    skip_overwritten_pool_query: bool = False
    reuse_support_neighbors_for_goals: bool = False
    compact_objective_coverage: bool = False
    reuse_final_preference_neighbors: bool = False
    support_leafsize: int | None = None
    simplify_geometry_bookkeeping: bool = False

    def validate(self):
        if self.query_workers < 1 or self.support_block_size < 1:
            raise ValueError("Query workers and support block size must be positive")
        if self.reuse_final_preference_neighbors and not self.reuse_archive:
            raise ValueError("Final preference reuse requires the tracked archive IDs")
        if self.support_leafsize is not None and (self.support_leafsize < 1 or not self.reuse_neighbors):
            raise ValueError("A support leaf size requires the shared neighborhood")
        return self
