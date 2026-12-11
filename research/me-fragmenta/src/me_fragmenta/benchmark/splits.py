from __future__ import annotations

from .dataset import LabeledJoin, PoolFragment


def document_level_split(
    fragments: list[PoolFragment],
    joins: list[LabeledJoin],
    *,
    test_catalog_ids: set[str],
) -> tuple[list[LabeledJoin], list[LabeledJoin], set[int]]:
    """
    Split joins by source papyrus (catalog_id) to avoid cross-split leakage.
    Returns (train_joins, test_joins, test_fragment_global_ids).
    """
    train_joins: list[LabeledJoin] = []
    test_joins: list[LabeledJoin] = []
    for join in joins:
        if join.source_catalog_id in test_catalog_ids:
            test_joins.append(join)
        else:
            train_joins.append(join)

    test_fragment_ids = {
        frag.global_id
        for frag in fragments
        if frag.source_catalog_id in test_catalog_ids
    }
    return train_joins, test_joins, test_fragment_ids
