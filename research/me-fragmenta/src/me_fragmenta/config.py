from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    """Runtime configuration (env-overridable)."""

    data_root: Path = Path("data")
    base_url_tpop: str = "https://collezionepapiri.museoegizio.it"
    locale_tpop: str = "en-GB"

    idp_data_repo: str = "papyri/idp.data"
    idp_data_branch: str = "master"
    idp_data_apis_path: str = "APIS/michigan/xml"

    min_interval_seconds: float = 1.0
    max_interval_jitter_seconds: float = 0.5
    max_requests_per_minute: int = 20
    max_requests_per_hour: int = 300

    http_timeout_seconds: float = 120.0
    user_agent: str = (
        "MuseoEgizio-fragmenta/0.1 (+research POC; polite access)"
    )

    @classmethod
    def from_env(cls, data_root: Path | None = None) -> Settings:
        root = data_root or Path(
            os.getenv("FRAGMENTA_DATA_ROOT", os.getenv("PAPYRUS_JOIN_DATA_ROOT", "data"))
        )
        return cls(
            data_root=root,
            base_url_tpop=os.getenv("TPOP_BASE_URL", cls.base_url_tpop),
            locale_tpop=os.getenv("TPOP_LOCALE", cls.locale_tpop),
            idp_data_repo=os.getenv("IDP_DATA_REPO", cls.idp_data_repo),
            idp_data_branch=os.getenv("IDP_DATA_BRANCH", cls.idp_data_branch),
            min_interval_seconds=float(
                os.getenv("PJ_MIN_INTERVAL_SECONDS", cls.min_interval_seconds)
            ),
            max_interval_jitter_seconds=float(
                os.getenv(
                    "PJ_MAX_INTERVAL_JITTER_SECONDS",
                    cls.max_interval_jitter_seconds,
                )
            ),
            max_requests_per_minute=int(
                os.getenv("PJ_MAX_REQUESTS_PER_MINUTE", cls.max_requests_per_minute)
            ),
            max_requests_per_hour=int(
                os.getenv("PJ_MAX_REQUESTS_PER_HOUR", cls.max_requests_per_hour)
            ),
            http_timeout_seconds=float(
                os.getenv("PJ_HTTP_TIMEOUT_SECONDS", cls.http_timeout_seconds)
            ),
            user_agent=os.getenv("PJ_USER_AGENT", cls.user_agent),
        )
