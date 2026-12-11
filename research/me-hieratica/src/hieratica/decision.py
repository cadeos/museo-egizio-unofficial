"""Class-aware Gardiner decision and hybrid IDM gating for Hieratica v3."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .data import TabinDataset
    from .matcher import MatchConfig


def multiscale_ssd(
    query_vectors: dict[int, np.ndarray],
    instance_indices: np.ndarray,
    dataset: TabinDataset,
    scales: tuple[int, ...],
) -> np.ndarray:
    """Sum of per-scale SSD for each candidate instance."""
    if instance_indices.size == 0:
        return np.empty(0, dtype=np.float64)
    total = np.zeros(instance_indices.shape[0], dtype=np.float64)
    for scale in scales:
        diff = dataset.pixels[scale][instance_indices] - query_vectors[scale]
        total += np.sum(diff * diff, axis=1)
    return total


def _class_frequency_penalty(
    code: str,
    class_counts: dict[str, int],
    *,
    strength: float,
) -> float:
    if strength <= 0.0 or not class_counts:
        return 0.0
    freq = float(class_counts.get(code, 1))
    median = float(np.median(list(class_counts.values())))
    if median <= 0.0:
        return 0.0
    return strength * np.log1p(freq / median)


def msmf_low_confidence(
    dataset: TabinDataset,
    ranked: np.ndarray,
    fused_scores: np.ndarray,
    margin: float,
) -> bool:
    """True when MSMF top-2 are different Gardiner codes with tiny score gap."""
    if ranked.size < 2:
        return False
    if str(dataset.sign_codes[ranked[0]]) == str(dataset.sign_codes[ranked[1]]):
        return False
    return float(abs(fused_scores[0] - fused_scores[1])) < margin


def is_decision_uncertain(
    dataset: TabinDataset,
    ranked: np.ndarray,
    fused_scores: np.ndarray,
    *,
    margin: float,
    min_unique_top5: int = 3,
) -> bool:
    """True when MSMF ranking suggests ambiguous Gardiner decision."""
    if ranked.size < 2:
        return False
    code_a = str(dataset.sign_codes[ranked[0]])
    code_b = str(dataset.sign_codes[ranked[1]])
    if code_a != code_b and float(abs(fused_scores[0] - fused_scores[1])) < margin:
        return True
    top_n = min(5, ranked.size)
    unique_top = np.unique(dataset.sign_codes[ranked[:top_n]])
    return int(unique_top.size) >= min_unique_top5


def _prototype_score_for_class(
    query_vectors: dict[int, np.ndarray],
    code_indices: np.ndarray,
    dataset: TabinDataset,
    scales: tuple[int, ...],
    fused_scores: np.ndarray,
    pool_mask: np.ndarray,
) -> float:
    weights = np.exp(fused_scores[pool_mask] - fused_scores[pool_mask][0])
    weights = weights / weights.sum()
    score = 0.0
    for scale in scales:
        vectors = dataset.pixels[scale][code_indices]
        prototype = np.average(vectors, axis=0, weights=weights)
        diff = prototype - query_vectors[scale]
        score += float(np.sum(diff * diff))
    return score


def _softmin_score(instance_scores: np.ndarray, top_k: int) -> float:
    if instance_scores.size == 0:
        return np.inf
    k = min(top_k, instance_scores.size)
    best = np.partition(instance_scores, k - 1)[:k]
    if k == 1:
        return float(best[0])
    tau = max(float(np.std(best)), 1.0)
    weights = np.exp(-best / tau)
    denom = float(np.sum(weights))
    if denom <= 0.0:
        return float(np.min(best))
    return float(np.sum(best * weights) / denom)


def first_class_rank(dataset: TabinDataset, ranked: np.ndarray, code: str) -> int:
    matches = np.flatnonzero(dataset.sign_codes[ranked] == code)
    return int(matches[0]) if matches.size else ranked.size + 1


def idm_top1_class(
    dataset: TabinDataset,
    query_index: int,
    ranked: np.ndarray,
    pool: int,
    scales: tuple[int, ...] = (20,),
) -> str:
    from .idm import multiscale_idm_pseudo_scores

    head = ranked[: min(pool, ranked.size)]
    if head.size == 0:
        return str(dataset.sign_codes[ranked[0]])
    scores = multiscale_idm_pseudo_scores(
        dataset, query_index, head, tuple(scales)
    )
    return str(dataset.sign_codes[head[int(np.argmin(scores))]])


def scale_nearest_codes(
    query_vectors: dict[int, np.ndarray],
    dataset: TabinDataset,
    ranked: np.ndarray,
    scales: tuple[int, ...],
    *,
    pool: int,
) -> dict[int, str]:
    """Per-scale Gardiner code of nearest neighbour in MSMF pool."""
    head = ranked[: min(pool, ranked.size)]
    out: dict[int, str] = {}
    for scale in scales:
        scores = multiscale_ssd(
            {scale: query_vectors[scale]}, head, dataset, (scale,)
        )
        out[scale] = str(dataset.sign_codes[head[int(np.argmin(scores))]])
    return out


def _vote_winner(
    votes: dict[str, float],
    dataset: TabinDataset,
    ranked: np.ndarray,
) -> str:
    return max(
        votes,
        key=lambda code: (votes[code], -first_class_rank(dataset, ranked, code)),
    )


def stacked_meta_predict(
    query_vectors: dict[int, np.ndarray],
    dataset: TabinDataset,
    ranked: np.ndarray,
    fused_scores: np.ndarray,
    cfg: MatchConfig,
    *,
    query_index: int,
    plus_predict_fn,
    idm_pred: str | None = None,
) -> str:
    """Weighted vote across MSMF-NN, prototype, IDM when MSMF is ambiguous."""
    plus_pred = plus_predict_fn(
        query_vectors, dataset, ranked, fused_scores, cfg.scales
    )
    low_conf = msmf_low_confidence(
        dataset, ranked, fused_scores, cfg.decision_margin
    )
    uncertain = is_decision_uncertain(
        dataset,
        ranked,
        fused_scores,
        margin=cfg.decision_margin,
        min_unique_top5=cfg.decision_min_unique_top5,
    )
    if not low_conf and not uncertain:
        return plus_pred

    nn_pred = str(dataset.sign_codes[ranked[0]])
    idm_choice = idm_pred or idm_top1_class(
        dataset, query_index, ranked, cfg.hybrid_idm_pool, tuple(cfg.idm_scales)
    )
    if nn_pred == plus_pred == idm_choice:
        return plus_pred

    scale_codes = scale_nearest_codes(
        query_vectors, dataset, ranked, cfg.scales, pool=cfg.decision_pool
    )
    scale_values = list(scale_codes.values())
    scale_majority = max(set(scale_values), key=scale_values.count)
    scale_agree = len(set(scale_values)) == 1

    votes: dict[str, float] = {}

    def add(code: str, weight: float) -> None:
        votes[str(code)] = votes.get(str(code), 0.0) + weight

    add(idm_choice, 2.0)
    add(plus_pred, 1.2)
    add(nn_pred, 0.8)
    if scale_agree:
        add(scale_majority, 1.0)
    elif scale_values.count(scale_majority) >= 2:
        add(scale_majority, 0.5)

    top_weight = max(votes.values())
    leaders = [c for c, w in votes.items() if w >= top_weight - 0.25]
    if len(leaders) == 1:
        return leaders[0]

    if cfg.use_chamfer_decision:
        from .morphology import chamfer_best_class

        pool_n = min(cfg.chamfer_pool, ranked.size)
        pool = ranked[:pool_n]
        query_grid = dataset.binary_grids_20[query_index]
        chamfer_pred = chamfer_best_class(
            query_grid,
            pool,
            dataset.binary_grids_20[pool],
            dataset.sign_codes,
            classes=tuple(leaders),
        )
        if chamfer_pred in leaders:
            return chamfer_pred

    return _vote_winner(votes, dataset, ranked)


def predict_from_ranked_pool(
    query_vectors: dict[int, np.ndarray],
    dataset: TabinDataset,
    ranked: np.ndarray,
    cfg: MatchConfig,
    *,
    query_index: int,
    pool: int | None = None,
) -> str:
    """Prototype / multi-prototype decision on a (possibly boosted) ranking."""
    pool_n = min(pool or cfg.decision_pool, ranked.size)
    pool_arr = ranked[:pool_n]
    position_scores = -np.arange(pool_n, dtype=np.float64)
    if cfg.multi_prototype_k > 1:
        return multi_prototype_predict(
            query_vectors,
            dataset,
            pool_arr,
            position_scores,
            cfg,
            query_index=query_index,
        )
    return _prototype_predict_codes(
        query_vectors,
        dataset,
        pool_arr,
        position_scores,
        cfg.scales,
        weighted=False,
    )


def _class_medoid_indices(
    instance_indices: np.ndarray,
    dataset: TabinDataset,
    k: int,
) -> np.ndarray:
    if instance_indices.size <= k:
        return instance_indices
    vectors = dataset.pixels[20][instance_indices]
    diff = vectors[:, None, :] - vectors[None, :, :]
    pairwise = np.sum(diff * diff, axis=2)
    medoid_local = int(np.argmin(pairwise.sum(axis=1)))
    medoids = [instance_indices[medoid_local]]
    if k < 2:
        return np.array(medoids, dtype=instance_indices.dtype)
    dist_to_first = pairwise[medoid_local]
    second_local = int(np.argmax(dist_to_first))
    if second_local != medoid_local:
        medoids.append(instance_indices[second_local])
    return np.array(medoids[:k], dtype=instance_indices.dtype)


def _prototype_predict_codes(
    query_vectors: dict[int, np.ndarray],
    dataset: TabinDataset,
    pool: np.ndarray,
    pool_scores: np.ndarray,
    scales: tuple[int, ...],
    *,
    weighted: bool,
) -> str:
    candidate_codes = dataset.sign_codes[pool]
    unique_codes = np.unique(candidate_codes)
    best_code = str(candidate_codes[0])
    best_score = np.inf
    for code in unique_codes:
        mask = candidate_codes == code
        code_indices = pool[mask]
        if weighted:
            weights = np.exp(pool_scores[mask] - pool_scores[mask][0])
            weights = weights / weights.sum()
        else:
            weights = np.full(code_indices.shape[0], 1.0 / code_indices.shape[0])
        score = 0.0
        for scale in scales:
            vectors = dataset.pixels[scale][code_indices]
            prototype = np.average(vectors, axis=0, weights=weights)
            diff = prototype - query_vectors[scale]
            score += float(np.sum(diff * diff))
        if score < best_score:
            best_score = score
            best_code = str(code)
    return best_code


def multi_prototype_predict(
    query_vectors: dict[int, np.ndarray],
    dataset: TabinDataset,
    pool: np.ndarray,
    pool_scores: np.ndarray,
    cfg: MatchConfig,
    *,
    query_index: int | None = None,
) -> str:
    """Blend centroid prototype with 1–k medoids per Gardiner class."""
    k = max(1, int(cfg.multi_prototype_k))
    pool_codes = dataset.sign_codes[pool]
    unique_codes = np.unique(pool_codes)
    best_code = str(pool_codes[0])
    best_score = np.inf
    query_topo = None
    if cfg.use_topology_decision and query_index is not None:
        from .morphology import topology_signature

        query_topo = topology_signature(dataset.binary_grids_20[query_index])
    for code in unique_codes:
        code = str(code)
        mask = pool_codes == code
        code_indices = pool[mask]
        mask_scores = pool_scores[mask]
        centroid_score = 0.0
        weights = np.exp(mask_scores - mask_scores[0])
        weights = weights / weights.sum()
        for scale in cfg.scales:
            vectors = dataset.pixels[scale][code_indices]
            prototype = np.average(vectors, axis=0, weights=weights)
            diff = prototype - query_vectors[scale]
            centroid_score += float(np.sum(diff * diff))
        class_score = centroid_score
        if k > 1 and code_indices.size >= 3:
            medoids = _class_medoid_indices(code_indices, dataset, k)
            for medoid in medoids:
                score = 0.0
                for scale in cfg.scales:
                    diff = dataset.pixels[scale][medoid] - query_vectors[scale]
                    score += float(np.sum(diff * diff))
                class_score = min(class_score, score)
        if query_topo is not None:
            from .morphology import topology_distance, topology_signature

            rep = code_indices[0]
            class_score += 0.01 * topology_distance(
                query_topo,
                topology_signature(dataset.binary_grids_20[int(rep)]),
            )
        if class_score < best_score:
            best_score = class_score
            best_code = code
    return best_code


def ensemble_plus_idm_predict(
    query_vectors: dict[int, np.ndarray],
    dataset: TabinDataset,
    ranked: np.ndarray,
    fused_scores: np.ndarray,
    cfg: MatchConfig,
    *,
    query_index: int,
    plus_predict_fn,
) -> str:
    """PLUS prototype + conditional IDM with MSMF rank tiebreak on disagreement."""
    if cfg.use_meta_stacking:
        return stacked_meta_predict(
            query_vectors,
            dataset,
            ranked,
            fused_scores,
            cfg,
            query_index=query_index,
            plus_predict_fn=plus_predict_fn,
        )
    plus_pred = plus_predict_fn(
        query_vectors, dataset, ranked, fused_scores, cfg.scales
    )
    idm_pred = idm_top1_class(
        dataset, query_index, ranked, cfg.hybrid_idm_pool, tuple(cfg.idm_scales)
    )
    if plus_pred == idm_pred:
        return plus_pred
    if msmf_low_confidence(
        dataset, ranked, fused_scores, cfg.decision_margin
    ):
        return idm_pred
    if first_class_rank(dataset, ranked, idm_pred) < first_class_rank(
        dataset, ranked, plus_pred
    ):
        return idm_pred
    return plus_pred


def class_aware_predict(
    query_vectors: dict[int, np.ndarray],
    dataset: TabinDataset,
    ranked: np.ndarray,
    fused_scores: np.ndarray,
    cfg: MatchConfig,
    *,
    query_index: int,
    class_counts: dict[str, int] | None = None,
) -> str:
    """Fused class-level decision: prototype + soft-min + optional IDM."""
    pool_n = min(cfg.decision_pool, ranked.size)
    pool = ranked[:pool_n]
    pool_scores = fused_scores[:pool_n]
    pool_codes = dataset.sign_codes[pool]
    unique_codes = np.unique(pool_codes)

    idm_by_class: dict[str, float] = {}
    if cfg.use_hybrid_idm_gate and is_decision_uncertain(
        dataset,
        ranked,
        fused_scores,
        margin=cfg.decision_margin,
        min_unique_top5=cfg.decision_min_unique_top5,
    ):
        idm_by_class = _idm_best_per_class(
            dataset, query_index, pool, cfg.hybrid_idm_pool
        )

    best_code = str(pool_codes[0])
    best_score = np.inf

    for code in unique_codes:
        code = str(code)
        mask = pool_codes == code
        code_indices = pool[mask]
        proto = _prototype_score_for_class(
            query_vectors,
            code_indices,
            dataset,
            cfg.scales,
            pool_scores,
            mask,
        )
        inst_ssd = multiscale_ssd(query_vectors, code_indices, dataset, cfg.scales)
        softmin = _softmin_score(inst_ssd, cfg.class_top_k)

        idm = idm_by_class.get(code)
        fused = (
            cfg.fusion_proto_weight * proto
            + cfg.fusion_softmin_weight * softmin
        )
        if idm is not None:
            fused += cfg.fusion_idm_weight * idm
        if class_counts is not None:
            fused += _class_frequency_penalty(
                code, class_counts, strength=cfg.class_freq_penalty
            )

        if fused < best_score:
            best_score = fused
            best_code = code

    return best_code


def _idm_best_per_class(
    dataset: TabinDataset,
    query_index: int,
    pool: np.ndarray,
    idm_pool_limit: int,
) -> dict[str, float]:
    from .idm import idm_scores_grids

    shortlist = pool[: min(idm_pool_limit, pool.size)]
    if shortlist.size == 0:
        return {}
    query_grid = dataset.binary_grids_20[query_index]
    idm_scores = idm_scores_grids(query_grid, dataset.binary_grids_20[shortlist])
    codes = dataset.sign_codes[shortlist]
    out: dict[str, float] = {}
    for code in np.unique(codes):
        code = str(code)
        mask = codes == code
        out[code] = float(np.min(idm_scores[mask]))
    return out
