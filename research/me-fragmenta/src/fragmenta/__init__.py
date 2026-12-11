"""Fragmenta: coarse-to-fine papyrus fragment retrieval."""

from .index import (
    DESCRIPTOR_DIM,
    PROFILE_FLAT,
    PROFILE_LEN,
    CandidateStats,
    EdgeLSHIndex,
    SideAwareIndex,
    adaptive_candidates_per_fragment,
)
from .matcher import FragmentMatcher, Match, MatchRun, border_profiles, fragment_descriptor, load_rgba

__all__ = [
    "CandidateStats",
    "DESCRIPTOR_DIM",
    "EdgeLSHIndex",
    "FragmentMatcher",
    "Match",
    "MatchRun",
    "PROFILE_FLAT",
    "PROFILE_LEN",
    "SideAwareIndex",
    "adaptive_candidates_per_fragment",
    "border_profiles",
    "fragment_descriptor",
    "load_rgba",
]

__version__ = "0.6.0"
