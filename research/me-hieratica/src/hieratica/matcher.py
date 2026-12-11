from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum

import numpy as np

from .data import TabinDataset
from .decision import ensemble_plus_idm_predict, predict_from_ranked_pool
from .fft import DEFAULT_FFT_THRESHOLD, fft_pass_mask_cached
from .retrieval_boost import fuse_msmf_idm_head, resolve_retrieval_depth

DEFAULT_ASPECT_TOLERANCE = 0.15
DEFAULT_SCALES = (16, 20, 25)
DEFAULT_RRF_K = 40.0
DEFAULT_PROTOTYPE_POOL = 20


class MatcherMode(str, Enum):
    SSD_BASELINE = "ssd_baseline"
    PAPYRUS_IDM = "papyrus_idm"
    PAPYRUS_IDM_FFT = "papyrus_idm_fft"
    PLUS = "plus"
    PLUS_V2 = "plus_v2"
    PLUS_FFT = "plus_fft"
    PLUS_IDM = "plus_idm"
    PLUS_IDM_PR = "plus_idm_pr"
    PLUS_ADAPTIVE_IDM = "plus_adaptive_idm"
    PLUS_RET_IDM = "plus_ret_idm"
    PLUS_V3 = "plus_v3"
    PLUS_V4 = "plus_v4"


@dataclass(frozen=True)
class MatchConfig:
    aspect_tolerance: float = DEFAULT_ASPECT_TOLERANCE
    scales: tuple[int, ...] = DEFAULT_SCALES
    prototype_pool: int = DEFAULT_PROTOTYPE_POOL
    rrf_k: float = DEFAULT_RRF_K
    idm_rerank_pool: int = 30
    idm_retrieval_depth: int = 500
    fft_threshold: float = DEFAULT_FFT_THRESHOLD
    use_fft: bool = False
    normalize_scales: bool = False
    weighted_prototype: bool = False
    adaptive_prototype: bool = False
    # v3 class-aware decision
    decision_pool: int = 40
    class_top_k: int = 3
    hybrid_idm_pool: int = 35
    decision_margin: float = 0.002
    decision_min_unique_top5: int = 3
    class_freq_penalty: float = 0.08
    fusion_proto_weight: float = 0.45
    fusion_softmin_weight: float = 0.40
    fusion_idm_weight: float = 0.15
    use_hybrid_idm_gate: bool = True
    # Retrieval boost: 0 = pure IDM order; >0 = RRF(MSMF, IDM) with this IDM weight
    retrieval_idm_weight: float = 3.0
    # P1 meta-decision stacking (experimental)
    use_meta_stacking: bool = False
    use_post_retrieval_decision: bool = False
    # P2 adaptive retrieval + graph rerank (off by default: +0.2pp ret, ~+15s/500)
    adaptive_retrieval_depth: bool = False
    idm_retrieval_depth_deep: int = 750
    retrieval_idm_margin: float = 8.0
    retrieval_graph_rerank_k: int = 0
    # P3 morphology tie-break on uncertain stacked votes
    use_chamfer_decision: bool = False
    chamfer_pool: int = 25
    # P5 multi-prototype + light topology (experimental)
    multi_prototype_k: int = 1
    use_topology_decision: bool = False
    # v4 multi-scale IDM: resolutions RRF-fused for retrieval boost + decision gate.
    # (20,) reproduces single-scale v3; (16, 20, 25) is the multi-scale variant.
    idm_scales: tuple[int, ...] = (20,)


@dataclass(frozen=True)
class MatchResult:
    predicted_sign_code: str
    ranked_indices: np.ndarray
    ranked_scores: np.ndarray


def _aspect_mask(
    query_aspect: float,
    aspects: np.ndarray,
    tolerance: float,
) -> np.ndarray:
    return np.abs(aspects - query_aspect) <= tolerance


def _aspect_candidate_indices(
    dataset: TabinDataset,
    query_index: int,
    tolerance: float,
    *,
    extra_mask: np.ndarray | None = None,
) -> np.ndarray:
    query_aspect = float(dataset.aspect_ratios[query_index])
    lo = query_aspect - tolerance
    hi = query_aspect + tolerance
    left = int(np.searchsorted(dataset.aspect_sorted_ratios, lo, side="left"))
    right = int(np.searchsorted(dataset.aspect_sorted_ratios, hi, side="right"))
    candidates = dataset.aspect_sorted_indices[left:right]
    candidates = candidates[candidates != query_index]
    if extra_mask is not None:
        candidates = candidates[extra_mask[candidates]]
    return candidates


def _candidate_indices(
    dataset: TabinDataset,
    query_index: int,
    cfg: MatchConfig,
    *,
    extra_mask: np.ndarray | None = None,
) -> np.ndarray:
    aspect_indices = _aspect_candidate_indices(
        dataset, query_index, cfg.aspect_tolerance, extra_mask=extra_mask
    )

    if cfg.use_fft:
        if aspect_indices.size == 0:
            return aspect_indices
        q_real = dataset.fft_real_20[query_index]
        q_imag = dataset.fft_imag_20[query_index]
        fft_mask = fft_pass_mask_cached(
            q_real,
            q_imag,
            dataset.fft_real_20[aspect_indices],
            dataset.fft_imag_20[aspect_indices],
            threshold=cfg.fft_threshold,
        )
        fft_indices = aspect_indices[fft_mask]
        if fft_indices.size > 0:
            return fft_indices
        return aspect_indices

    return aspect_indices


def _ssd_scores(query: np.ndarray, candidates: np.ndarray) -> np.ndarray:
    diff = candidates - query
    return np.sum(diff * diff, axis=1)


def _rank_from_scores(scores: np.ndarray) -> np.ndarray:
    order = np.argsort(scores)
    ranks = np.empty_like(order)
    ranks[order] = np.arange(len(scores))
    return ranks


def _reciprocal_rank_fusion(rankings: list[np.ndarray], k: float) -> np.ndarray:
    fused = np.zeros(len(rankings[0]), dtype=np.float64)
    for ranks in rankings:
        fused += 1.0 / (k + ranks + 1.0)
    return -fused


def _scale_ssd_rankings(
    query_vectors: dict[int, np.ndarray],
    candidate_indices: np.ndarray,
    dataset: TabinDataset,
    scales: tuple[int, ...],
    *,
    normalize: bool,
) -> list[np.ndarray]:
    rankings: list[np.ndarray] = []
    for scale in scales:
        vectors = dataset.pixels[scale][candidate_indices]
        scores = _ssd_scores(query_vectors[scale], vectors)
        if normalize and scores.size > 1:
            mu = float(scores.mean())
            sigma = float(scores.std())
            if sigma > 1e-6:
                scores = (scores - mu) / sigma
        rankings.append(_rank_from_scores(scores))
    return rankings


def _msmf_fused_scores(
    query_vectors: dict[int, np.ndarray],
    candidate_indices: np.ndarray,
    dataset: TabinDataset,
    cfg: MatchConfig,
) -> np.ndarray:
    n = candidate_indices.size
    fused = np.zeros(n, dtype=np.float64)
    k = cfg.rrf_k
    for scale in cfg.scales:
        scores = _ssd_scores(query_vectors[scale], dataset.pixels[scale][candidate_indices])
        if cfg.normalize_scales and n > 1:
            sigma = float(scores.std())
            if sigma > 1e-6:
                scores = (scores - float(scores.mean())) / sigma
        order = np.argsort(scores)
        ranks = np.empty(n, dtype=np.float64)
        ranks[order] = np.arange(n, dtype=np.float64)
        fused += 1.0 / (k + ranks + 1.0)
    return -fused


def _msmf_rank(
    query_vectors: dict[int, np.ndarray],
    candidate_indices: np.ndarray,
    dataset: TabinDataset,
    cfg: MatchConfig,
) -> tuple[np.ndarray, np.ndarray]:
    fused = _msmf_fused_scores(query_vectors, candidate_indices, dataset, cfg)
    order = np.argsort(fused)
    return candidate_indices[order], fused[order]


def _prototype_predict(
    query_vectors: dict[int, np.ndarray],
    dataset: TabinDataset,
    candidate_indices: np.ndarray,
    fused_scores: np.ndarray,
    scales: tuple[int, ...],
    *,
    limit: int,
    weighted: bool,
) -> str:
    top = candidate_indices[:limit]
    top_scores = fused_scores[:limit]
    candidate_codes = dataset.sign_codes[top]
    unique_codes = np.unique(candidate_codes)
    best_code = str(candidate_codes[0])
    best_score = np.inf

    for code in unique_codes:
        mask = candidate_codes == code
        code_indices = top[mask]
        if weighted:
            weights = np.exp(top_scores[mask] - top_scores[0])
            weights = weights / weights.sum()
        else:
            weights = np.full(code_indices.shape[0], 1.0 / code_indices.shape[0])

        score = 0.0
        for scale in scales:
            vectors = dataset.pixels[scale][code_indices]
            prototype = np.average(vectors, axis=0, weights=weights)
            score += float(_ssd_scores(query_vectors[scale], prototype[None])[0])
        if score < best_score:
            best_score = score
            best_code = str(code)
    return best_code


def _prototype_predict_from_pool(
    query_vectors: dict[int, np.ndarray],
    dataset: TabinDataset,
    pool_indices: np.ndarray,
    cfg: MatchConfig,
) -> str:
    if pool_indices.size == 0:
        raise ValueError("Empty prototype pool")
    dummy_scores = np.arange(pool_indices.size, dtype=np.float64)
    return _prototype_predict(
        query_vectors,
        dataset,
        pool_indices,
        dummy_scores,
        cfg.scales,
        limit=pool_indices.size,
        weighted=False,
    )


def _should_rerank(
    dataset: TabinDataset,
    ranked: np.ndarray,
    fused_scores: np.ndarray,
) -> bool:
    if ranked.size < 2:
        return False
    code_a = str(dataset.sign_codes[ranked[0]])
    code_b = str(dataset.sign_codes[ranked[1]])
    if code_a == code_b:
        return False
    gap = float(abs(fused_scores[0] - fused_scores[1]))
    return gap < 0.002


def _resolve_fft(mode: MatcherMode, cfg: MatchConfig) -> MatchConfig:
    if mode in (MatcherMode.PLUS_FFT, MatcherMode.PAPYRUS_IDM_FFT):
        cfg = replace(cfg, use_fft=True)
    if mode is MatcherMode.SSD_BASELINE:
        cfg = replace(cfg, use_fft=False)
    if mode is MatcherMode.PLUS_V4 and tuple(cfg.idm_scales) == (20,):
        cfg = replace(cfg, idm_scales=(16, 20, 25))
    return cfg


def match_sign(
    dataset: TabinDataset,
    query_index: int,
    *,
    mode: MatcherMode = MatcherMode.PLUS,
    config: MatchConfig | None = None,
    extra_mask: np.ndarray | None = None,
) -> MatchResult:
    cfg = _resolve_fft(mode, config or MatchConfig())
    candidate_indices = _candidate_indices(
        dataset, query_index, cfg, extra_mask=extra_mask
    )
    if candidate_indices.size == 0:
        mask = np.ones(dataset.size, dtype=bool)
        mask[query_index] = False
        if extra_mask is not None:
            mask &= extra_mask
        candidate_indices = np.flatnonzero(mask)
    if candidate_indices.size == 0:
        raise ValueError(f"No candidates for index {query_index}")
    return _match_on_candidates(
        dataset, query_index, candidate_indices, mode=mode, config=cfg
    )


def _match_on_candidates(
    dataset: TabinDataset,
    query_index: int,
    candidate_indices: np.ndarray,
    *,
    mode: MatcherMode,
    config: MatchConfig,
) -> MatchResult:
    query_vectors = {scale: dataset.pixels[scale][query_index] for scale in config.scales}

    if mode is MatcherMode.SSD_BASELINE:
        scores = _ssd_scores(query_vectors[20], dataset.pixels[20][candidate_indices])
        order = np.argsort(scores)
        ranked = candidate_indices[order]
        return MatchResult(
            str(dataset.sign_codes[ranked[0]]), ranked, scores[order]
        )

    if mode in (MatcherMode.PAPYRUS_IDM, MatcherMode.PAPYRUS_IDM_FFT):
        from .idm import idm_scores_grids

        query_grid = dataset.binary_grids_20[query_index]
        cand_grids = dataset.binary_grids_20[candidate_indices]
        scores = idm_scores_grids(query_grid, cand_grids)
        order = np.argsort(scores)
        ranked = candidate_indices[order]
        return MatchResult(
            str(dataset.sign_codes[ranked[0]]), ranked, scores[order]
        )

    if mode is MatcherMode.PLUS_IDM:
        return _match_plus_idm(
            dataset, query_index, candidate_indices, query_vectors, config
        )

    if mode is MatcherMode.PLUS_IDM_PR:
        return _match_plus_idm_pr(
            dataset, query_index, candidate_indices, query_vectors, config
        )

    if mode is MatcherMode.PLUS_ADAPTIVE_IDM:
        return _match_plus_adaptive_idm(
            dataset, query_index, candidate_indices, query_vectors, config
        )

    if mode is MatcherMode.PLUS_RET_IDM:
        return _match_plus_ret_idm(
            dataset, query_index, candidate_indices, query_vectors, config
        )

    if mode is MatcherMode.PLUS_V2:
        ranked, ranked_scores = _msmf_rank(
            query_vectors, candidate_indices, dataset, config
        )
        return _apply_retrieval_idm_boost(
            dataset, query_index, query_vectors, ranked, ranked_scores, config
        )

    if mode in (
        MatcherMode.PLUS,
        MatcherMode.PLUS_FFT,
        MatcherMode.PLUS_V3,
        MatcherMode.PLUS_V4,
    ):
        return _match_plus_v3(
            dataset, query_index, candidate_indices, query_vectors, config
        )

    ranked, ranked_scores = _msmf_rank(
        query_vectors, candidate_indices, dataset, config
    )

    if config.adaptive_prototype and not _should_rerank(
        dataset, ranked, ranked_scores
    ):
        predicted = str(dataset.sign_codes[ranked[0]])
    else:
        predicted = _prototype_predict(
            query_vectors,
            dataset,
            ranked,
            ranked_scores,
            config.scales,
            limit=config.prototype_pool,
            weighted=config.weighted_prototype,
        )
    return MatchResult(predicted, ranked, ranked_scores)


def _match_plus_idm(
    dataset: TabinDataset,
    query_index: int,
    candidate_indices: np.ndarray,
    query_vectors: dict[int, np.ndarray],
    cfg: MatchConfig,
) -> MatchResult:
    from .idm import idm_scores

    ranked, ranked_scores = _msmf_rank(
        query_vectors, candidate_indices, dataset, cfg
    )
    shortlist = ranked[: cfg.idm_rerank_pool]
    idm_order = np.argsort(
        idm_scores(query_vectors[20], dataset.pixels[20][shortlist])
    )
    best = shortlist[idm_order[0]]
    predicted = str(dataset.sign_codes[best])
    return MatchResult(predicted, ranked, ranked_scores)


def _match_plus_v3(
    dataset: TabinDataset,
    query_index: int,
    candidate_indices: np.ndarray,
    query_vectors: dict[int, np.ndarray],
    cfg: MatchConfig,
) -> MatchResult:
    """MSMF-PR v3: stacked decision + adaptive retrieval IDM boost."""
    from .decision import multi_prototype_predict

    ranked, ranked_scores = _msmf_rank(
        query_vectors, candidate_indices, dataset, cfg
    )

    def _plus_predict(qv, ds, ranked_arr, scores, scales):
        pool_n = min(cfg.prototype_pool, ranked_arr.size)
        pool = ranked_arr[:pool_n]
        pool_scores = scores[:pool_n]
        if cfg.multi_prototype_k > 1:
            return multi_prototype_predict(
                qv, ds, pool, pool_scores, cfg, query_index=query_index
            )
        return _prototype_predict(
            qv,
            ds,
            ranked_arr,
            scores,
            scales,
            limit=cfg.prototype_pool,
            weighted=cfg.weighted_prototype,
        )

    predicted = ensemble_plus_idm_predict(
        query_vectors,
        dataset,
        ranked,
        ranked_scores,
        cfg,
        query_index=query_index,
        plus_predict_fn=_plus_predict,
    )
    if cfg.idm_retrieval_depth > 0:
        return _apply_retrieval_idm_boost_with_prediction(
            dataset, query_index, query_vectors, ranked, ranked_scores, cfg, predicted
        )
    return MatchResult(predicted, ranked, ranked_scores)


def _apply_retrieval_idm_boost_with_prediction(
    dataset: TabinDataset,
    query_index: int,
    query_vectors: dict[int, np.ndarray],
    ranked: np.ndarray,
    ranked_scores: np.ndarray,
    cfg: MatchConfig,
    predicted: str,
) -> MatchResult:
    from .decision import is_decision_uncertain, msmf_low_confidence
    from .idm import multiscale_idm_pseudo_scores

    shallow = min(int(cfg.idm_retrieval_depth), ranked.size)
    if shallow <= 0:
        return MatchResult(predicted, ranked, ranked_scores)

    msmf_uncertain = is_decision_uncertain(
        dataset,
        ranked,
        ranked_scores,
        margin=cfg.decision_margin,
        min_unique_top5=cfg.decision_min_unique_top5,
    )
    deep_cap = min(int(cfg.idm_retrieval_depth_deep), ranked.size)

    scales = tuple(cfg.idm_scales)
    head = ranked[:shallow]
    idm_scores_arr = multiscale_idm_pseudo_scores(
        dataset, query_index, head, scales, rrf_k=cfg.rrf_k
    )

    depth = resolve_retrieval_depth(
        shallow=shallow,
        deep=deep_cap,
        adaptive=cfg.adaptive_retrieval_depth,
        idm_margin=cfg.retrieval_idm_margin,
        idm_scores_head=idm_scores_arr[: min(25, idm_scores_arr.size)],
        msmf_uncertain=msmf_uncertain,
    )
    if depth > shallow:
        extra = ranked[shallow:depth]
        idm_extra = multiscale_idm_pseudo_scores(
            dataset, query_index, extra, scales, rrf_k=cfg.rrf_k
        )
        head = np.concatenate([head, extra])
        idm_scores_arr = np.concatenate([idm_scores_arr, idm_extra])

    head_ordered = fuse_msmf_idm_head(
        head,
        idm_scores_arr,
        rrf_k=cfg.rrf_k,
        retrieval_idm_weight=cfg.retrieval_idm_weight,
        graph_rerank_k=cfg.retrieval_graph_rerank_k,
    )
    boosted = np.concatenate([head_ordered, ranked[depth:]])
    final_pred = predicted
    if cfg.use_post_retrieval_decision and (
        msmf_uncertain
        or msmf_low_confidence(dataset, ranked, ranked_scores, cfg.decision_margin)
    ):
        post_pred = predict_from_ranked_pool(
            query_vectors,
            dataset,
            boosted,
            cfg,
            query_index=query_index,
        )
        if post_pred != predicted:
            final_pred = post_pred
    return MatchResult(final_pred, boosted, ranked_scores)


def _apply_retrieval_idm_boost(
    dataset: TabinDataset,
    query_index: int,
    query_vectors: dict[int, np.ndarray],
    ranked: np.ndarray,
    ranked_scores: np.ndarray,
    cfg: MatchConfig,
) -> MatchResult:
    from .idm import idm_scores_grids

    predicted = _prototype_predict(
        query_vectors,
        dataset,
        ranked,
        ranked_scores,
        cfg.scales,
        limit=cfg.prototype_pool,
        weighted=cfg.weighted_prototype,
    )
    return _apply_retrieval_idm_boost_with_prediction(
        dataset, query_index, query_vectors, ranked, ranked_scores, cfg, predicted
    )


def _match_plus_ret_idm(
    dataset: TabinDataset,
    query_index: int,
    candidate_indices: np.ndarray,
    query_vectors: dict[int, np.ndarray],
    cfg: MatchConfig,
) -> MatchResult:
    """MSMF prototype prediction + IDM rerank of the retrieval shortlist."""
    ranked, ranked_scores = _msmf_rank(
        query_vectors, candidate_indices, dataset, cfg
    )
    return _apply_retrieval_idm_boost(
        dataset, query_index, query_vectors, ranked, ranked_scores, cfg
    )


def _match_plus_adaptive_idm(
    dataset: TabinDataset,
    query_index: int,
    candidate_indices: np.ndarray,
    query_vectors: dict[int, np.ndarray],
    cfg: MatchConfig,
) -> MatchResult:
    """Run IDM+prototype rerank only when MSMF top-2 Gardiner codes disagree."""
    from .idm import idm_scores

    ranked, ranked_scores = _msmf_rank(
        query_vectors, candidate_indices, dataset, cfg
    )
    if _should_rerank(dataset, ranked, ranked_scores):
        shortlist = ranked[: cfg.idm_rerank_pool]
        idm_scores_arr = idm_scores(
            query_vectors[20], dataset.pixels[20][shortlist]
        )
        idm_order = np.argsort(idm_scores_arr)
        idm_pool = shortlist[idm_order[: cfg.prototype_pool]]
        predicted = _prototype_predict_from_pool(
            query_vectors, dataset, idm_pool, cfg
        )
    elif cfg.adaptive_prototype:
        predicted = str(dataset.sign_codes[ranked[0]])
    else:
        predicted = _prototype_predict(
            query_vectors,
            dataset,
            ranked,
            ranked_scores,
            cfg.scales,
            limit=cfg.prototype_pool,
            weighted=cfg.weighted_prototype,
        )
    return MatchResult(predicted, ranked, ranked_scores)


def _match_plus_idm_pr(
    dataset: TabinDataset,
    query_index: int,
    candidate_indices: np.ndarray,
    query_vectors: dict[int, np.ndarray],
    cfg: MatchConfig,
) -> MatchResult:
    """MSMF shortlist → IDM rerank → Gardiner prototype decision."""
    from .idm import idm_scores

    ranked, ranked_scores = _msmf_rank(
        query_vectors, candidate_indices, dataset, cfg
    )
    shortlist = ranked[: cfg.idm_rerank_pool]
    idm_scores_arr = idm_scores(
        query_vectors[20], dataset.pixels[20][shortlist]
    )
    idm_order = np.argsort(idm_scores_arr)
    idm_pool = shortlist[idm_order[: cfg.prototype_pool]]
    predicted = _prototype_predict_from_pool(
        query_vectors, dataset, idm_pool, cfg
    )
    return MatchResult(predicted, ranked, ranked_scores)
