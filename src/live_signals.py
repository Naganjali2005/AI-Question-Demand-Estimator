"""Automatic live demand signal collectors using free, open, unauthenticated APIs.

Zero user uploads, zero API keys, zero CAPTCHA/anti-bot bypassing:
1. Google Autocomplete / Suggest API (gl=in) — real Indian search autocomplete
   breadth, Google suggest relevance score, and related question variants.
2. Wikimedia Search + Monthly Pageviews REST API — real monthly human pageviews
   for NLP-extracted topic concepts (log10-scaled to 0-100).

Results are cached locally in JSON (24h TTL) for speed and polite API usage.
"""

from __future__ import annotations

import math
import re
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote

import numpy as np
import requests

from config import (
    LIVE_CACHE_TTL_HOURS,
    LIVE_HTTP_TIMEOUT_SECONDS,
    LIVE_HTTP_USER_AGENT,
    LIVE_SIGNALS_CACHE_PATH,
    LIVE_SUGGEST_COUNTRY,
    LIVE_SUGGEST_LANGUAGE,
    WIKIMEDIA_MAX_LOG10_VIEWS,
    WIKIMEDIA_MONTHS_WINDOW,
)
from src.nlp_processor import ENGLISH_STOPWORDS, ProcessedQuestion
from src.utils import clean_whitespace, safe_read_json, safe_write_json

# Purely domain-agnostic modifiers stripped when selecting Wikipedia concept titles
_GENERIC_TOPIC_MODIFIERS = frozenset(
    {
        "best", "top", "good", "better", "worst", "under", "below", "above",
        "within", "around", "budget", "price", "cost", "cheap", "affordable",
        "india", "indian", "vs", "versus", "compare", "compared", "comparison",
        "buy", "buying", "recommend", "recommended", "worth", "review", "reviews",
        "start", "new", "home", "online", "market", "model", "latest", "free",
    }
)


@dataclass
class GoogleSuggestSignal:
    query: str
    available: bool
    score_0_100: float = 0.0
    suggestion_count: int = 0
    top_relevance: int = 0
    mean_relevance: float = 0.0
    suggestions: list[str] = field(default_factory=list)
    question_suggestions: list[str] = field(default_factory=list)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "available": self.available,
            "score_0_100": self.score_0_100,
            "suggestion_count": self.suggestion_count,
            "top_relevance": self.top_relevance,
            "mean_relevance": self.mean_relevance,
            "suggestions": self.suggestions,
            "question_suggestions": self.question_suggestions,
            "error": self.error,
        }


@dataclass
class WikimediaTopicSignal:
    concepts_queried: list[str]
    available: bool
    score_0_100: float = 0.0
    avg_monthly_views: float = 0.0
    articles: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "concepts_queried": self.concepts_queried,
            "available": self.available,
            "score_0_100": self.score_0_100,
            "avg_monthly_views": self.avg_monthly_views,
            "articles": self.articles,
            "error": self.error,
        }


def _extract_topic_concepts(pq: ProcessedQuestion, max_concepts: int = 2) -> list[str]:
    """Select concise domain-agnostic topic phrases from a ProcessedQuestion for Wikipedia lookup."""
    concepts: list[str] = []
    seen: set[str] = set()

    def _add(term: str) -> None:
        cleaned = clean_whitespace(re.sub(r"[^\w\s\-]", " ", term)).lower()
        if not cleaned or cleaned in seen:
            return
        words = [w for w in cleaned.split() if w not in ENGLISH_STOPWORDS and w not in _GENERIC_TOPIC_MODIFIERS and not w.isdigit()]
        if not words:
            return
        phrase = " ".join(words[:3])
        if phrase and phrase not in seen and len(phrase) >= 2:
            seen.add(phrase)
            concepts.append(phrase)

    # For comparisons ("A vs B"), prioritize both compared entities
    if pq.is_comparison and " vs " in pq.primary_query_candidate:
        parts = pq.primary_query_candidate.split(" vs ", 1)
        _add(parts[0])
        _add(parts[1])
        if concepts:
            return concepts[:max_concepts]

    # Prefer multi-word non-generic noun phrases / entities first, then keywords
    for kw in pq.extracted_keywords:
        if len(concepts) >= max_concepts:
            break
        _add(kw)

    if not concepts:
        _add(pq.primary_query_candidate)

    # Also keep single core fallback concept if nothing survived
    if not concepts and pq.normalized_question:
        words = [w for w in pq.normalized_question.split() if w not in ENGLISH_STOPWORDS and not w.isdigit()]
        if words:
            concepts.append(words[0])

    return concepts[:max_concepts]


def _last_n_complete_months(n_months: int = WIKIMEDIA_MONTHS_WINDOW) -> tuple[str, str]:
    """Return (start_yyyymmdd00, end_yyyymmdd00) covering the last N completed calendar months."""
    today = datetime.now(timezone.utc).date()
    first_of_this_month = today.replace(day=1)
    end_date = first_of_this_month - timedelta(days=1)
    start_year = end_date.year
    start_month = end_date.month - (n_months - 1)
    while start_month <= 0:
        start_month += 12
        start_year -= 1
    start_str = f"{start_year:04d}{start_month:02d}0100"
    end_str = f"{end_date.year:04d}{end_date.month:02d}{end_date.day:02d}00"
    return start_str, end_str


class LiveSignalCollector:
    """Fetches and caches live public demand proxies from Google Suggest and Wikimedia."""

    def __init__(
        self,
        cache_path: Path | str = LIVE_SIGNALS_CACHE_PATH,
        ttl_hours: float = LIVE_CACHE_TTL_HOURS,
        timeout: int = LIVE_HTTP_TIMEOUT_SECONDS,
        country: str = LIVE_SUGGEST_COUNTRY,
        language: str = LIVE_SUGGEST_LANGUAGE,
    ) -> None:
        self.cache_path = Path(cache_path)
        self.ttl_seconds = ttl_hours * 3600.0
        self.timeout = timeout
        self.country = country
        self.language = language
        self._lock = threading.Lock()
        self._thread_local = threading.local()
        self._cache: dict[str, Any] = self._load_cache()

    def _get_session(self) -> requests.Session:
        session = getattr(self._thread_local, "session", None)
        if session is None:
            session = requests.Session()
            session.headers.update({"User-Agent": LIVE_HTTP_USER_AGENT})
            self._thread_local.session = session
        return session

    def _load_cache(self) -> dict[str, Any]:
        data = safe_read_json(self.cache_path, default={})
        if not isinstance(data, dict):
            return {"suggest": {}, "wikimedia": {}}
        data.setdefault("suggest", {})
        data.setdefault("wikimedia", {})
        return data

    def _save_cache(self) -> None:
        with self._lock:
            try:
                safe_write_json(self._cache, self.cache_path)
            except Exception:
                pass

    def _cache_get(self, bucket: str, key: str, allow_stale: bool = False) -> dict[str, Any] | None:
        with self._lock:
            entry = self._cache.get(bucket, {}).get(key)
            if not isinstance(entry, dict):
                return None
            ts = entry.get("cached_at", 0.0)
            if not allow_stale and (time.time() - float(ts)) > self.ttl_seconds:
                return None
            return entry.get("payload")

    def _cache_set(self, bucket: str, key: str, payload: dict[str, Any]) -> None:
        with self._lock:
            self._cache.setdefault(bucket, {})[key] = {
                "cached_at": time.time(),
                "payload": payload,
            }

    def fetch_google_suggest(self, query: str, persist_cache: bool = True) -> GoogleSuggestSignal:
        """Query Google Autocomplete Suggest (India) with stale-cache fallback."""
        q = clean_whitespace(query)
        if not q:
            return GoogleSuggestSignal(query="", available=False, error="Empty query")

        cache_key = f"{self.country}|{self.language}|{q.lower()}"
        cached = self._cache_get("suggest", cache_key)
        if cached is not None:
            return GoogleSuggestSignal(**cached)

        url = "https://suggestqueries.google.com/complete/search"
        try:
            resp = self._get_session().get(
                url,
                params={
                    "client": "chrome",
                    "gl": self.country,
                    "hl": self.language,
                    "q": q,
                },
                timeout=self.timeout,
            )
            resp.raise_for_status()
            data = resp.json()
            suggestions = [str(s) for s in (data[1] if len(data) > 1 and isinstance(data[1], list) else [])]
            meta = data[4] if len(data) > 4 and isinstance(data[4], dict) else {}
            rel_raw = meta.get("google:suggestrelevance", [])
            relevances = [int(x) for x in rel_raw if isinstance(x, (int, float))]

            s_count = len(suggestions)
            top_rel = max(relevances) if relevances else (550 if s_count >= 5 else 0)
            mean_rel = float(np.mean(relevances)) if relevances else (float(top_rel) if top_rel else 0.0)

            # Calibrated 0-95 autocomplete demand score (avoids artificial 100.0 saturation):
            # - Breadth (30%): completions count vs typical Chrome max of 15
            # - Mean relevance (40%): average google:suggestrelevance across ALL returned items
            #   (much better discriminator than top_rel, which easily spikes to 1250)
            # - Query-precision (30%): fraction of suggestions extending/containing the exact phrase
            breadth_norm = min(1.0, s_count / 15.0)
            rel_norm = float(np.clip((mean_rel - 500.0) / 350.0, 0.0, 1.0)) if mean_rel > 0 else 0.0
            q_low = q.lower()
            exact_frac = (
                sum(1 for s in suggestions if q_low in s.lower()) / s_count
                if s_count > 0
                else 0.0
            )
            # Smooth log-like damping on exact_frac so generic broad queries still score fairly
            score = round(
                float(np.clip((0.30 * breadth_norm + 0.40 * rel_norm + 0.30 * exact_frac) * 95.0, 0.0, 95.0)),
                2,
            )

            # Pull related question-style suggestions cleanly
            q_suggestions = [
                s for s in suggestions if any(w in s.lower() for w in ("which", "what", "how", "best", "vs", "under", "for "))
            ][:6]

            sig = GoogleSuggestSignal(
                query=q,
                available=True,
                score_0_100=score,
                suggestion_count=s_count,
                top_relevance=int(top_rel),
                mean_relevance=round(mean_rel, 1),
                suggestions=suggestions[:10],
                question_suggestions=q_suggestions,
            )
            self._cache_set("suggest", cache_key, sig.to_dict())
            if persist_cache:
                self._save_cache()
            return sig
        except Exception as exc:
            stale = self._cache_get("suggest", cache_key, allow_stale=True)
            if stale is not None:
                stale_sig = GoogleSuggestSignal(**stale)
                stale_sig.error = f"Using stale cache ({type(exc).__name__})"
                return stale_sig
            return GoogleSuggestSignal(
                query=q,
                available=False,
                error=f"{type(exc).__name__}: {exc}",
            )

    def _fetch_single_wiki_article(self, concept: str) -> dict[str, Any] | None:
        cache_key = f"article|{concept.lower()}"
        cached = self._cache_get("wikimedia", cache_key)
        if cached is not None:
            return cached if cached.get("title") else None

        try:
            # 1. Resolve canonical Wikipedia title
            search_resp = self._get_session().get(
                "https://en.wikipedia.org/w/api.php",
                params={
                    "action": "query",
                    "list": "search",
                    "srsearch": concept,
                    "srlimit": 1,
                    "format": "json",
                },
                timeout=self.timeout,
            )
            search_resp.raise_for_status()
            hits = search_resp.json().get("query", {}).get("search", [])
            if not hits:
                self._cache_set("wikimedia", cache_key, {"title": None})
                return None

            title = str(hits[0]["title"])
            encoded_title = quote(title.replace(" ", "_"), safe="")
            start_str, end_str = _last_n_complete_months(WIKIMEDIA_MONTHS_WINDOW)

            # 2. Fetch real monthly human pageviews
            pv_url = (
                "https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/"
                f"en.wikipedia/all-access/user/{encoded_title}/monthly/{start_str}/{end_str}"
            )
            pv_resp = self._get_session().get(pv_url, timeout=self.timeout)
            if pv_resp.status_code == 404:
                payload = {"concept": concept, "title": title, "avg_monthly_views": 0.0, "months": []}
                self._cache_set("wikimedia", cache_key, payload)
                return payload
            pv_resp.raise_for_status()
            items = pv_resp.json().get("items", [])
            monthly = [
                {"month": str(it.get("timestamp", ""))[:6], "views": int(it.get("views", 0))}
                for it in items
            ]
            avg_views = float(np.mean([m["views"] for m in monthly])) if monthly else 0.0
            payload = {
                "concept": concept,
                "title": title,
                "avg_monthly_views": round(avg_views, 1),
                "months": monthly,
            }
            self._cache_set("wikimedia", cache_key, payload)
            return payload
        except Exception:
            stale = self._cache_get("wikimedia", cache_key, allow_stale=True)
            if stale is not None:
                return stale if stale.get("title") else None
            raise

    def fetch_wikimedia_topic_demand(
        self, pq: ProcessedQuestion, persist_cache: bool = True
    ) -> WikimediaTopicSignal:
        """Fetch real monthly Wikipedia pageviews for the question's core NLP concepts."""
        concepts = _extract_topic_concepts(pq, max_concepts=2)
        if not concepts:
            return WikimediaTopicSignal(concepts_queried=[], available=False, error="No topic concepts extracted")

        articles: list[dict[str, Any]] = []
        errors: list[str] = []
        for concept in concepts:
            try:
                art = self._fetch_single_wiki_article(concept)
                if art is not None:
                    articles.append(art)
            except Exception as exc:
                errors.append(f"{concept}: {type(exc).__name__}")

        if persist_cache:
            self._save_cache()

        if not articles:
            return WikimediaTopicSignal(
                concepts_queried=concepts,
                available=False if errors else True,
                score_0_100=0.0,
                avg_monthly_views=0.0,
                articles=[],
                error="; ".join(errors) if errors else None,
            )

        views_list = [float(a.get("avg_monthly_views", 0.0)) for a in articles]
        # Mean avoids letting a 2-concept query double a 1-concept query
        avg_views = float(np.mean(views_list))
        if avg_views <= 0:
            score = 0.0
        else:
            # log10 scale: 10->16.7, 100->33.3, 1k->50.0, 10k->66.7, 100k->83.3, 1M+->95.0
            raw_score = (math.log10(max(1.0, avg_views)) / WIKIMEDIA_MAX_LOG10_VIEWS) * 95.0
            # Apply a gentle specificity discount when a question adds extra constraints
            # (e.g. a price/budget limit) that a broad Wikipedia article does not directly measure.
            specificity_factor = 1.0
            if pq.has_currency_or_budget:
                specificity_factor *= 0.80
            score = round(float(np.clip(raw_score * specificity_factor, 0.0, 95.0)), 2)

        return WikimediaTopicSignal(
            concepts_queried=concepts,
            available=True,
            score_0_100=score,
            avg_monthly_views=round(avg_views, 1),
            articles=articles,
            error="; ".join(errors) if errors else None,
        )
