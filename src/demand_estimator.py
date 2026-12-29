"""Composite Relative AI Question Demand Estimator.

Combines up to FIVE indirect demand signals on a transparent 0-100 scale:
1. Google Autocomplete / Suggest India (live, unauthenticated — ZERO manual work!)
2. Wikimedia Monthly Pageviews API (live, unauthenticated — ZERO manual work!)
3. WildChat-1M India semantic prompt frequency (streamed locally from Hugging Face)
4. Google Trends relative search interest (auto-loaded from CSV if present)
5. Ahrefs keyword generator explicit ordinal tier score (optional CSV enrichment)

Zero hardcoded product names, brands, keywords, or questions.
Weights automatically re-normalize when any signal source is unavailable.
Reports relative demand index (0-100), tier, relative share (%), and confidence score.
"""

from __future__ import annotations

import json
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from config import (
    CONFIDENCE_LABELS,
    DEFAULT_SIGNAL_WEIGHTS,
    DEMAND_TIERS,
    MAX_CONFIDENCE_SCORE,
    WILDCHAT_RATE_SATURATION_PER_1K,
)
from src.ahrefs_loader import AhrefsLoadResult
from src.live_signals import GoogleSuggestSignal, LiveSignalCollector, WikimediaTopicSignal
from src.nlp_processor import ProcessedQuestion, QuestionNLPProcessor
from src.semantic_matcher import SemanticMatcher
from src.trends_loader import TrendsLoadResult
from src.utils import classify_by_thresholds


@dataclass
class DemandEstimationOutput:
    """Complete result bundle returned by the estimator."""

    results_df: pd.DataFrame
    effective_weights: dict[str, float]
    configured_weights: dict[str, float]
    signal_availability: dict[str, bool]
    nlp_backend: str
    similarity_backend: str
    notes: list[str] = field(default_factory=list)


def _normalize_weights(
    configured: dict[str, float],
    availability: dict[str, bool],
) -> dict[str, float]:
    active = {k: max(0.0, float(v)) for k, v in configured.items() if availability.get(k, False)}
    total = sum(active.values())
    if total <= 0:
        return {k: 0.0 for k in configured}
    return {k: round(active.get(k, 0.0) / total, 4) for k in configured}


def _score_wildchat_frequency(
    rate_per_1k: float,
    mean_match_sim: float,
    saturation_rate: float = WILDCHAT_RATE_SATURATION_PER_1K,
) -> float:
    """Log-scaled 0-100 score balancing prompt frequency and semantic closeness."""
    if rate_per_1k <= 0:
        return 0.0
    freq_component = min(1.0, math.log1p(rate_per_1k) / math.log1p(saturation_rate))
    sim_component = float(np.clip(mean_match_sim, 0.0, 1.0))
    return round(float((0.75 * freq_component + 0.25 * sim_component) * 100.0), 2)


def _build_explanation(
    row: dict[str, Any],
    effective_weights: dict[str, float],
    availability: dict[str, bool],
) -> str:
    parts: list[str] = []
    if availability.get("google_suggest"):
        parts.append(
            f"Google Suggest IN ({row['suggest_count']} completions, top rel={row['suggest_top_relevance']}) "
            f"→ {row['google_suggest_score']:.1f}/100 (w={effective_weights.get('google_suggest', 0):.0%})"
        )
    if availability.get("wikimedia"):
        parts.append(
            f"Wikimedia ({row['wiki_avg_monthly_views']:,.0f} avg views/mo) "
            f"→ {row['wikimedia_score']:.1f}/100 (w={effective_weights.get('wikimedia', 0):.0%})"
        )
    if availability.get("trends"):
        if row["trends_matched_keyword"]:
            parts.append(
                f"Trends matched '{row['trends_matched_keyword']}' (sim={row['trends_similarity']:.2f}) "
                f"→ {row['trends_score']:.1f}/100 (w={effective_weights.get('trends', 0):.0%})"
            )
        else:
            parts.append(
                f"Trends unmatched (best sim={row['trends_similarity']:.2f}) → 0.0/100"
            )
    if availability.get("ahrefs"):
        if row["ahrefs_matched_keyword"]:
            parts.append(
                f"Ahrefs matched '{row['ahrefs_matched_keyword']}' [{row['ahrefs_volume_raw']}, "
                f"tier {row['ahrefs_ordinal_tier']}] → {row['ahrefs_score']:.1f}/100 (w={effective_weights.get('ahrefs', 0):.0%})"
            )
        else:
            parts.append(
                f"Ahrefs unmatched (best sim={row['ahrefs_similarity']:.2f}) → 0.0/100"
            )
    if availability.get("wildchat"):
        parts.append(
            f"WildChat India ({row['wildchat_match_count']} match(es), {row['wildchat_rate_per_1k']:.2f}/1k) "
            f"→ {row['wildchat_score']:.1f}/100 (w={effective_weights.get('wildchat', 0):.0%})"
        )
    return " | ".join(parts)


class DemandEstimator:
    """Orchestrates NLP processing, live collection, semantic matching, and weighted scoring."""

    def __init__(
        self,
        nlp_processor: QuestionNLPProcessor | None = None,
        matcher: SemanticMatcher | None = None,
        live_collector: LiveSignalCollector | None = None,
    ) -> None:
        self.nlp = nlp_processor or QuestionNLPProcessor()
        self.matcher = matcher or SemanticMatcher()
        self.live_collector = live_collector or LiveSignalCollector()

    def estimate(
        self,
        questions: list[str],
        question_ids: list[str] | None = None,
        trends_result: TrendsLoadResult | None = None,
        ahrefs_result: AhrefsLoadResult | None = None,
        wildchat_df: pd.DataFrame | None = None,
        weights: dict[str, float] | None = None,
        enable_live_signals: bool = True,
        use_relative_trends: bool = False,
        keyword_sim_threshold: float | None = None,
        prompt_sim_threshold: float | None = None,
        wildchat_saturation_per_1k: float = WILDCHAT_RATE_SATURATION_PER_1K,
    ) -> DemandEstimationOutput:
        configured = dict(DEFAULT_SIGNAL_WEIGHTS)
        if weights:
            configured.update(weights)

        has_trends = trends_result is not None and not trends_result.summary_df.empty
        has_ahrefs = ahrefs_result is not None and not ahrefs_result.primary_summary_df.empty
        has_wildchat = wildchat_df is not None and not wildchat_df.empty and "prompt" in wildchat_df.columns

        processed: list[ProcessedQuestion] = self.nlp.process_batch(questions)
        if not processed:
            availability = {
                "google_suggest": False,
                "wikimedia": False,
                "trends": has_trends,
                "ahrefs": has_ahrefs,
                "wildchat": has_wildchat,
            }
            return DemandEstimationOutput(
                results_df=pd.DataFrame(),
                effective_weights=_normalize_weights(configured, availability),
                configured_weights=configured,
                signal_availability=availability,
                nlp_backend=self.nlp.backend_name,
                similarity_backend=self.matcher.backend_name,
                notes=["No valid non-empty questions provided."],
            )

        q_ids = (
            question_ids[: len(processed)]
            if question_ids and len(question_ids) >= len(processed)
            else [f"Q{i+1}" for i in range(len(processed))]
        )
        query_candidates = [p.primary_query_candidate for p in processed]
        norm_questions = [p.normalized_question for p in processed]

        # 0. Automatic LIVE public signals (Google Suggest India + Wikimedia Pageviews)
        suggest_signals: list[GoogleSuggestSignal] = []
        wiki_signals: list[WikimediaTopicSignal] = []
        has_suggest = False
        has_wiki = False
        notes: list[str] = []

        if enable_live_signals:
            max_workers = min(6, max(1, len(processed)))

            def _fetch_pair(pq: ProcessedQuestion) -> tuple[GoogleSuggestSignal, WikimediaTopicSignal]:
                gs = self.live_collector.fetch_google_suggest(
                    pq.primary_query_candidate, persist_cache=False
                )
                ws = self.live_collector.fetch_wikimedia_topic_demand(pq, persist_cache=False)
                return gs, ws

            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                fetched = list(pool.map(_fetch_pair, processed))
            self.live_collector._save_cache()
            suggest_signals = [pair[0] for pair in fetched]
            wiki_signals = [pair[1] for pair in fetched]
            has_suggest = any(s.available for s in suggest_signals)
            has_wiki = any(w.available for w in wiki_signals)
            if not has_suggest:
                notes.append("Live Google Suggest India was unreachable (offline or rate-limited); re-normalized.")
            if not has_wiki:
                notes.append("Live Wikimedia Pageviews API was unreachable; re-normalized.")
        else:
            suggest_signals = [GoogleSuggestSignal(query=p.primary_query_candidate, available=False) for p in processed]
            wiki_signals = [WikimediaTopicSignal(concepts_queried=[], available=False) for p in processed]

        availability = {
            "google_suggest": has_suggest,
            "wikimedia": has_wiki,
            "trends": has_trends,
            "ahrefs": has_ahrefs,
            "wildchat": has_wildchat,
        }
        effective = _normalize_weights(configured, availability)

        if not has_ahrefs:
            notes.append(
                "Optional Ahrefs CSV not loaded — automatically using live signals + available local data (zero upload required)."
            )
        if not has_trends:
            notes.append("Google Trends CSV not loaded; remaining signals re-normalized.")
        if not has_wildchat:
            notes.append("WildChat India not loaded; stream from the WildChat tab to enable AI prompt frequency.")

        kw_thresh = (
            self.matcher.default_keyword_threshold
            if keyword_sim_threshold is None
            else float(keyword_sim_threshold)
        )
        pr_thresh = (
            self.matcher.default_prompt_threshold
            if prompt_sim_threshold is None
            else float(prompt_sim_threshold)
        )

        # 1. Google Trends semantic matching
        trends_matches: list[dict[str, Any]] = []
        if has_trends:
            t_keywords = trends_result.summary_df["keyword"].astype(str).tolist()
            trends_matches = self.matcher.match_best(query_candidates, t_keywords, threshold=kw_thresh)

        # 2. Ahrefs matching
        ahrefs_matches: list[dict[str, Any]] = []
        if has_ahrefs:
            a_keywords = ahrefs_result.primary_summary_df["primary_keyword"].astype(str).tolist()
            ahrefs_matches = self.matcher.match_best(query_candidates, a_keywords, threshold=kw_thresh)

        # 3. WildChat India semantic prompt frequency matching
        wc_matches: list[dict[str, Any]] = []
        if has_wildchat:
            prompts = wildchat_df["prompt"].dropna().astype(str).tolist()
            wc_matches = self.matcher.match_prompts(norm_questions, prompts, threshold=pr_thresh, top_k=5)

        rows: list[dict[str, Any]] = []
        total_signals_possible = 5.0
        avail_count = sum(1 for v in availability.values() if v)
        base_availability_conf = (avail_count / total_signals_possible) * 100.0

        for idx, pq in enumerate(processed):
            qid = q_ids[idx]
            gs = suggest_signals[idx]
            ws = wiki_signals[idx]

            # --- Trends signal ---
            t_score = 0.0
            t_matched_kw = None
            t_sim = 0.0
            t_mean = 0.0
            t_recent = 0.0
            t_nonzero_pct = 0.0
            t_momentum = 0.0
            if has_trends:
                m = trends_matches[idx]
                t_sim = m["similarity"]
                if m["is_match"] and m["matched_index"] is not None:
                    t_row = trends_result.summary_df.iloc[m["matched_index"]]
                    t_matched_kw = str(t_row["keyword"])
                    base_t = float(
                        t_row["relative_trends_score"] if use_relative_trends else t_row["raw_composite_score"]
                    )
                    sim_factor = min(1.0, 0.70 + 0.30 * t_sim)
                    t_score = round(base_t * sim_factor, 2)
                    t_mean = float(t_row["mean_interest"])
                    t_recent = float(t_row["recent_mean_interest"])
                    t_nonzero_pct = float(t_row["nonzero_days_pct"])
                    t_momentum = float(t_row["momentum_ratio"])

            # --- Ahrefs ordinal signal ---
            a_score = 0.0
            a_matched_kw = None
            a_sim = 0.0
            a_vol_raw = None
            a_ord_tier = 0.0
            a_ord_band = "Unmatched"
            a_rel_count = 0
            a_max_rel_tier = 0.0
            if has_ahrefs:
                m = ahrefs_matches[idx]
                a_sim = m["similarity"]
                if m["is_match"] and m["matched_index"] is not None:
                    a_row = ahrefs_result.primary_summary_df.iloc[m["matched_index"]]
                    a_matched_kw = str(a_row["primary_keyword"])
                    sim_factor = min(1.0, 0.70 + 0.30 * a_sim)
                    a_score = round(float(a_row["composite_ahrefs_score"]) * sim_factor, 2)
                    a_vol_raw = a_row["volume_raw"]
                    a_ord_tier = float(a_row["ordinal_tier"])
                    a_ord_band = str(a_row["ordinal_band"])
                    a_rel_count = int(a_row["related_keyword_count"])
                    a_max_rel_tier = float(a_row["max_related_tier"])

            # --- WildChat India signal ---
            wc_score = 0.0
            wc_count = 0
            wc_rate = 0.0
            wc_top_sim = 0.0
            wc_mean_sim = 0.0
            wc_examples: list[dict[str, Any]] = []
            if has_wildchat:
                wm = wc_matches[idx]
                wc_count = int(wm["match_count"])
                wc_rate = float(wm["rate_per_1k"])
                wc_top_sim = float(wm["top_similarity"])
                wc_mean_sim = float(wm["mean_match_similarity"])
                wc_examples = wm["sample_matches"]
                wc_score = _score_wildchat_frequency(
                    wc_rate, wc_mean_sim, saturation_rate=wildchat_saturation_per_1k
                )

            # --- Per-row effective weights (so unmatched Trends on cross-domain questions
            #     doesn't artificially penalize live Suggest + Wikimedia scores!) ---
            row_avail = {
                "google_suggest": gs.available,
                "wikimedia": ws.available,
                "trends": has_trends and (t_matched_kw is not None),
                "ahrefs": has_ahrefs and (a_matched_kw is not None),
                "wildchat": has_wildchat,
            }
            # If a CSV exists and has zero matches on a question from a brand-new domain,
            # automatically re-normalize over the signals that actually cover this question!
            if enable_live_signals and (gs.available or ws.available):
                row_weights = _normalize_weights(configured, row_avail)
            else:
                row_weights = effective

            demand_index = (
                row_weights.get("google_suggest", 0.0) * gs.score_0_100
                + row_weights.get("wikimedia", 0.0) * ws.score_0_100
                + row_weights.get("trends", 0.0) * t_score
                + row_weights.get("ahrefs", 0.0) * a_score
                + row_weights.get("wildchat", 0.0) * wc_score
            )
            demand_index = round(float(np.clip(demand_index, 0.0, 100.0)), 2)

            # --- Realistic Confidence Score (strictly capped at MAX_CONFIDENCE_SCORE = 85%) ---
            # Indirect proxies can NEVER guarantee 100% certainty about private AI prompt counts.
            # Combines 3 transparent pillars:
            #   1. Evidence coverage (40%): share of active signals that returned substantive data
            #   2. Proxy match quality (35%): how directly each signal measures the exact question
            #   3. Inter-signal agreement (25%): 1 - std(active_scores)/50 (contradicting signals lower confidence!)
            active_signal_values: list[float] = []
            substantive_hits = 0.0
            quality_terms: list[float] = []

            if gs.available:
                active_signal_values.append(float(gs.score_0_100))
                substantive_hits += 1.0 if gs.suggestion_count >= 3 else 0.4
                quality_terms.append(0.72 if gs.suggestion_count >= 5 else (0.45 if gs.suggestion_count > 0 else 0.15))

            if ws.available:
                active_signal_values.append(float(ws.score_0_100))
                substantive_hits += 0.7 if ws.articles else 0.2
                # Broad topic Wikipedia views are a weaker proxy when the question adds budget/comparison constraints
                wiki_q = 0.55 if ws.articles else 0.10
                if pq.has_currency_or_budget:
                    wiki_q *= 0.80
                quality_terms.append(wiki_q)

            if has_trends and t_matched_kw is not None:
                active_signal_values.append(float(t_score))
                substantive_hits += 1.0
                quality_terms.append(float(t_sim))
            elif has_trends:
                quality_terms.append(0.25)

            if has_ahrefs and a_matched_kw is not None:
                active_signal_values.append(float(a_score))
                substantive_hits += 1.0
                quality_terms.append(float(a_sim) * 0.90)  # Ordinal band, not exact volume

            if has_wildchat:
                if wc_count > 0:
                    active_signal_values.append(float(wc_score))
                    substantive_hits += 1.0
                    quality_terms.append(min(0.90, float(wc_mean_sim)))
                else:
                    # 0 matches in an 856-prompt sample is informative absence, not full evidence
                    substantive_hits += 0.25
                    quality_terms.append(0.20)

            coverage_pct = (substantive_hits / total_signals_possible) * 100.0
            avg_quality_pct = (sum(quality_terms) / len(quality_terms)) * 100.0 if quality_terms else 0.0
            if len(active_signal_values) >= 2:
                spread = float(np.std(active_signal_values))
                agreement_pct = float(np.clip((1.0 - spread / 50.0) * 100.0, 15.0, 95.0))
            elif len(active_signal_values) == 1:
                agreement_pct = 40.0  # Single signal cannot cross-validate itself
            else:
                agreement_pct = 0.0

            raw_confidence = 0.40 * coverage_pct + 0.35 * avg_quality_pct + 0.25 * agreement_pct
            confidence = round(float(np.clip(raw_confidence, 0.0, MAX_CONFIDENCE_SCORE)), 1)
            conf_note = (
                f"Coverage {coverage_pct:.0f}% · Match quality {avg_quality_pct:.0f}% · "
                f"Signal agreement {agreement_pct:.0f}% (capped at {MAX_CONFIDENCE_SCORE:.0f}% — indirect proxies)"
            )

            row_dict: dict[str, Any] = {
                "question_id": qid,
                "question": pq.original_question,
                "normalized_question": pq.normalized_question,
                "primary_query_candidate": pq.primary_query_candidate,
                "intent": pq.intent,
                "extracted_keywords": ", ".join(pq.extracted_keywords),
                "demand_index": demand_index,
                "demand_tier": classify_by_thresholds(demand_index, DEMAND_TIERS),
                "confidence_score": confidence,
                "confidence_label": classify_by_thresholds(confidence, CONFIDENCE_LABELS),
                "confidence_breakdown": conf_note,
                "google_suggest_score": gs.score_0_100,
                "suggest_count": gs.suggestion_count,
                "suggest_top_relevance": gs.top_relevance,
                "suggest_mean_relevance": gs.mean_relevance,
                "suggest_list_json": json.dumps(gs.suggestions, ensure_ascii=False),
                "suggest_questions_json": json.dumps(gs.question_suggestions, ensure_ascii=False),
                "wikimedia_score": ws.score_0_100,
                "wiki_avg_monthly_views": ws.avg_monthly_views,
                "wiki_concepts": ", ".join(ws.concepts_queried),
                "wiki_articles_json": json.dumps(ws.articles, ensure_ascii=False),
                "trends_score": t_score,
                "trends_matched_keyword": t_matched_kw,
                "trends_similarity": round(t_sim, 3),
                "trends_mean": round(t_mean, 2),
                "trends_recent": round(t_recent, 2),
                "trends_nonzero_pct": round(t_nonzero_pct, 2),
                "trends_momentum": round(t_momentum, 2),
                "ahrefs_score": a_score,
                "ahrefs_matched_keyword": a_matched_kw,
                "ahrefs_similarity": round(a_sim, 3),
                "ahrefs_volume_raw": a_vol_raw,
                "ahrefs_ordinal_tier": a_ord_tier,
                "ahrefs_ordinal_band": a_ord_band,
                "ahrefs_related_count": a_rel_count,
                "ahrefs_max_related_tier": a_max_rel_tier,
                "wildchat_score": wc_score,
                "wildchat_match_count": wc_count,
                "wildchat_rate_per_1k": wc_rate,
                "wildchat_top_similarity": round(wc_top_sim, 3),
                "wildchat_sample_matches_json": json.dumps(wc_examples, ensure_ascii=False),
                "effective_weights_json": json.dumps(row_weights),
            }
            row_dict["explanation"] = _build_explanation(row_dict, row_weights, row_avail)
            rows.append(row_dict)

        results_df = pd.DataFrame(rows)
        total_demand = float(results_df["demand_index"].sum())
        if total_demand > 0:
            results_df["relative_share_pct"] = (
                (results_df["demand_index"] / total_demand) * 100.0
            ).round(2)
        else:
            results_df["relative_share_pct"] = 0.0

        results_df = results_df.sort_values("demand_index", ascending=False).reset_index(drop=True)
        results_df.insert(0, "rank", range(1, len(results_df) + 1))

        return DemandEstimationOutput(
            results_df=results_df,
            effective_weights=effective,
            configured_weights=configured,
            signal_availability=availability,
            nlp_backend=self.nlp.backend_name,
            similarity_backend=self.matcher.backend_name,
            notes=notes,
        )
