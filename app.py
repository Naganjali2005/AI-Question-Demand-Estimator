"""Clean, user-friendly Streamlit dashboard for the Generalized AI Question Demand Estimator.

Zero manual file uploads required: type any questions from any domain and click Estimate.
Live signals (Google India Autocomplete + Wikimedia Monthly Pageviews) run automatically
alongside local WildChat-1M India prompts and preloaded search data.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st

from config import (
    DEFAULT_AHREFS_KEYWORDS_PATH,
    DEFAULT_AHREFS_PRIMARY_PATH,
    DEFAULT_SAMPLE_QUESTIONS_PATH,
    DEFAULT_SIGNAL_WEIGHTS,
    DEFAULT_TRENDS_PATH,
    DEFAULT_WILDCHAT_META_PATH,
    DEFAULT_WILDCHAT_PATH,
    EVALUATION_LOG_PATH,
    MAX_CONFIDENCE_SCORE,
    PROCESSED_RESULTS_PATH,
    SAMPLE_DATA_DIR,
    TRENDS_LT_ONE_VALUE,
    WILDCHAT_MAX_SAMPLE_SIZE,
)
from src.ahrefs_loader import AhrefsLoadResult, load_ahrefs_data
from src.demand_estimator import DemandEstimator
from src.nlp_processor import QuestionNLPProcessor
from src.semantic_matcher import SemanticMatcher
from src.trends_loader import TrendsLoadResult, load_google_trends_csv
from src.utils import safe_read_json, safe_write_csv, safe_write_json
from src.wildchat_streamer import load_local_wildchat_csv, stream_wildchat_india

st.set_page_config(
    page_title="AI Question Demand Estimator",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Clean modern card styling
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2.5rem; max-width: 1180px; }
    div[data-testid="stMetric"] {
        background: rgba(128, 128, 128, 0.06);
        border: 1px solid rgba(128, 128, 128, 0.16);
        border-radius: 12px;
        padding: 0.9rem 1.1rem;
    }
    .subtle-pill {
        display: inline-block;
        padding: 0.2rem 0.6rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        background: rgba(22, 163, 74, 0.12);
        color: #15803d;
        margin-right: 0.35rem;
    }
    .subtle-pill-muted {
        display: inline-block;
        padding: 0.2rem 0.6rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        background: rgba(100, 116, 139, 0.12);
        color: #475569;
        margin-right: 0.35rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

WEIGHT_PRESETS: dict[str, dict[str, float]] = {
    "Balanced (Recommended)": dict(DEFAULT_SIGNAL_WEIGHTS),
    "Search-Heavy": {
        "google_suggest": 0.32,
        "wikimedia": 0.10,
        "trends": 0.35,
        "ahrefs": 0.15,
        "wildchat": 0.08,
    },
    "AI-Chat Focus": {
        "google_suggest": 0.22,
        "wikimedia": 0.13,
        "trends": 0.15,
        "ahrefs": 0.10,
        "wildchat": 0.40,
    },
}


@st.cache_resource(show_spinner=False)
def get_nlp_processor() -> QuestionNLPProcessor:
    return QuestionNLPProcessor()


@st.cache_resource(show_spinner=False)
def get_semantic_matcher() -> SemanticMatcher:
    return SemanticMatcher(prefer_embeddings=True)


def _load_trends_safe(path: Path) -> TrendsLoadResult | None:
    if not path.exists():
        return None
    try:
        return load_google_trends_csv(path, lt_one_proxy=TRENDS_LT_ONE_VALUE)
    except Exception:
        return None


def _load_ahrefs_safe() -> AhrefsLoadResult | None:
    kw_ok = DEFAULT_AHREFS_KEYWORDS_PATH.exists()
    prim_ok = DEFAULT_AHREFS_PRIMARY_PATH.exists()
    if not kw_ok and not prim_ok:
        return None
    try:
        return load_ahrefs_data(
            keywords_source=DEFAULT_AHREFS_KEYWORDS_PATH if kw_ok else None,
            primary_source=DEFAULT_AHREFS_PRIMARY_PATH if prim_ok else None,
        )
    except Exception:
        return None


def _load_wildchat_safe() -> tuple[pd.DataFrame | None, dict[str, Any]]:
    if not DEFAULT_WILDCHAT_PATH.exists():
        return None, {}
    try:
        df = load_local_wildchat_csv(DEFAULT_WILDCHAT_PATH)
        meta = safe_read_json(DEFAULT_WILDCHAT_META_PATH, default={})
        return df, meta if isinstance(meta, dict) else {}
    except Exception:
        return None, {}


def _read_sample_questions(path: Path) -> list[str]:
    if not path.exists():
        return []
    df = pd.read_csv(path, encoding="utf-8-sig")
    q_col = "question" if "question" in df.columns else df.columns[-1]
    return df[q_col].dropna().astype(str).tolist()


def _key_driver(row: pd.Series) -> str:
    w = json.loads(row["effective_weights_json"])
    contribs = {
        "Google Suggest": float(row["google_suggest_score"]) * float(w.get("google_suggest", 0)),
        "Wikipedia Views": float(row["wikimedia_score"]) * float(w.get("wikimedia", 0)),
        "Google Trends": float(row["trends_score"]) * float(w.get("trends", 0)),
        "Ahrefs": float(row["ahrefs_score"]) * float(w.get("ahrefs", 0)),
        "WildChat AI": float(row["wildchat_score"]) * float(w.get("wildchat", 0)),
    }
    top_name, top_val = max(contribs.items(), key=lambda x: x[1])
    return top_name if top_val > 0 else "No strong signal"


def _persist_run(
    results_df: pd.DataFrame,
    effective_weights: dict[str, float],
    nlp_backend: str,
    sim_backend: str,
) -> None:
    safe_write_csv(results_df, PROCESSED_RESULTS_PATH)
    log = safe_read_json(EVALUATION_LOG_PATH, default=[])
    if not isinstance(log, list):
        log = []
    log.append(
        {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "question_count": int(len(results_df)),
            "top_question": str(results_df.iloc[0]["question"]) if not results_df.empty else "",
            "top_demand_index": float(results_df.iloc[0]["demand_index"]) if not results_df.empty else 0.0,
            "effective_weights": effective_weights,
            "nlp_backend": nlp_backend,
            "similarity_backend": sim_backend,
        }
    )
    safe_write_json(log[-50:], EVALUATION_LOG_PATH)


def main() -> None:
    nlp_proc = get_nlp_processor()
    matcher = get_semantic_matcher()
    trends_result = _load_trends_safe(DEFAULT_TRENDS_PATH)
    ahrefs_result = _load_ahrefs_safe()
    wildchat_df, wildchat_meta = _load_wildchat_safe()

    # Compact, clean sidebar (collapsed by default so main view stays spacious)
    with st.sidebar:
        st.header("Settings")
        preset_name = st.selectbox(
            "Scoring Profile",
            list(WEIGHT_PRESETS.keys()) + ["Custom"],
            index=0,
        )
        enable_live_signals = st.toggle(
            "Live Web Signals (India)",
            value=True,
            help="Automatically fetches Google India Autocomplete and Wikimedia monthly pageviews.",
        )

        if preset_name == "Custom":
            raw_weights = {
                "google_suggest": st.slider("Google Suggest IN", 0.0, 1.0, 0.28, 0.05),
                "wikimedia": st.slider("Wikipedia Views", 0.0, 1.0, 0.14, 0.05),
                "trends": st.slider("Google Trends", 0.0, 1.0, 0.28, 0.05),
                "ahrefs": st.slider("Ahrefs Ordinal", 0.0, 1.0, 0.15, 0.05),
                "wildchat": st.slider("WildChat-1M India", 0.0, 1.0, 0.15, 0.05),
            }
        else:
            raw_weights = dict(WEIGHT_PRESETS[preset_name])

        with st.expander("Advanced Options"):
            kw_sim_thresh = st.slider(
                "Strictness for Keyword Matching",
                0.30,
                0.80,
                float(matcher.default_keyword_threshold),
                0.05,
                help="Higher values prevent cross-domain false matches (e.g., laptop vs mattress).",
            )
            pr_sim_thresh = st.slider(
                "Strictness for AI Prompt Matching",
                0.20,
                0.80,
                float(matcher.default_prompt_threshold),
                0.05,
            )
            use_relative_trends = st.checkbox("Scale Trends within cohort", value=False)

        st.divider()
        st.caption(f"**NLP:** `{nlp_proc.backend_name}`")
        st.caption(f"**Embeddings:** `{matcher.backend_name.split('/')[-1]}`")
        st.caption(
            f"**Confidence cap:** `{MAX_CONFIDENCE_SCORE:.0f}%` "
            "(indirect proxies cannot prove exact AI prompt counts)"
        )

    # Header
    st.title("AI Question Demand Estimator")
    st.write(
        "Estimate **relative monthly demand in India** for natural language questions asked on "
        "ChatGPT, Gemini, and Perplexity. Works for **any domain** — no file uploads required."
    )

    # Live status pills
    pills_html = []
    pills_html.append(
        "<span class='subtle-pill'>● Google Suggest IN (Live)</span>"
        if enable_live_signals
        else "<span class='subtle-pill-muted'>○ Google Suggest IN (Off)</span>"
    )
    pills_html.append(
        "<span class='subtle-pill'>● Wikipedia Views (Live)</span>"
        if enable_live_signals
        else "<span class='subtle-pill-muted'>○ Wikipedia Views (Off)</span>"
    )
    pills_html.append(
        f"<span class='subtle-pill'>● WildChat India ({len(wildchat_df):,} prompts)</span>"
        if wildchat_df is not None and not wildchat_df.empty
        else "<span class='subtle-pill-muted'>○ WildChat India</span>"
    )
    if trends_result is not None:
        pills_html.append(
            f"<span class='subtle-pill'>● Google Trends ({len(trends_result.summary_df)} keywords)</span>"
        )
    if ahrefs_result is not None:
        pills_html.append(
            f"<span class='subtle-pill'>● Ahrefs ({len(ahrefs_result.primary_summary_df)} primary)</span>"
        )
    st.markdown("".join(pills_html), unsafe_allow_html=True)
    st.write("")

    # 3 clean, focused tabs
    tab_est, tab_signals, tab_method = st.tabs(["Estimate Demand", "Data Signals", "How It Works"])

    # =========================================================================
    # TAB 1: ESTIMATE DEMAND
    # =========================================================================
    with tab_est:
        if "question_input_text" not in st.session_state:
            st.session_state["question_input_text"] = "\n".join(
                _read_sample_questions(DEFAULT_SAMPLE_QUESTIONS_PATH)
            )

        q_col1, q_col2, _ = st.columns([1.3, 1.3, 3.4])
        with q_col1:
            if st.button("Wakefit Test Set", width="stretch"):
                st.session_state["question_input_text"] = "\n".join(
                    _read_sample_questions(DEFAULT_SAMPLE_QUESTIONS_PATH)
                )
                st.session_state["auto_run_once"] = True
                st.rerun()
        with q_col2:
            if st.button("Try Another Domain", width="stretch"):
                st.session_state["question_input_text"] = "\n".join(
                    _read_sample_questions(SAMPLE_DATA_DIR / "cross_domain_questions.csv")
                )
                st.session_state["auto_run_once"] = True
                st.rerun()

        raw_text = st.text_area(
            "Enter one question per line (any topic, brand, or category):",
            height=125,
            key="question_input_text",
            placeholder="e.g.\nWhich is the best air purifier in India?\nIs Dyson better than Philips?",
        )
        questions_list = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]

        run_clicked = st.button("Estimate Relative Demand", type="primary")
        should_run = (
            run_clicked
            or st.session_state.pop("auto_run_once", False)
            or ("last_estimation_output" not in st.session_state and bool(questions_list))
        )

        if should_run:
            if not questions_list:
                st.warning("Enter at least one question above.")
            else:
                estimator = DemandEstimator(nlp_processor=nlp_proc, matcher=matcher)
                with st.spinner("Collecting live India signals and ranking questions..."):
                    output = estimator.estimate(
                        questions=questions_list,
                        trends_result=trends_result,
                        ahrefs_result=ahrefs_result,
                        wildchat_df=wildchat_df,
                        weights=raw_weights,
                        enable_live_signals=enable_live_signals,
                        use_relative_trends=use_relative_trends,
                        keyword_sim_threshold=kw_sim_thresh,
                        prompt_sim_threshold=pr_sim_thresh,
                    )
                st.session_state["last_estimation_output"] = output

        output = st.session_state.get("last_estimation_output")
        if output is not None and not output.results_df.empty:
            res_df = output.results_df.copy()
            res_df["key_driver"] = res_df.apply(_key_driver, axis=1)

            st.divider()

            # Clean KPI strip
            top_row = res_df.iloc[0]
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Questions Ranked", len(res_df))
            k2.metric("Highest Demand Index", f"{top_row['demand_index']:.1f} / 100")
            k3.metric("Top Relative Share", f"{top_row['relative_share_pct']:.1f}%")
            k4.metric(
                "Avg Confidence",
                f"{res_df['confidence_score'].mean():.1f}%",
                help=(
                    f"Realistically capped at {MAX_CONFIDENCE_SCORE:.0f}%. Measures signal coverage, "
                    "proxy match quality, and cross-signal agreement — never claims 100% certainty."
                ),
            )

            # Side-by-side visual summary
            c1, c2 = st.columns([1.25, 1.0])
            with c1:
                chart_df = pd.DataFrame(
                    {
                        "Question": res_df["question"].str.slice(0, 44),
                        "Demand Index": res_df["demand_index"],
                        "Tier": res_df["demand_tier"],
                    }
                )
                fig_rank = px.bar(
                    chart_df,
                    y="Question",
                    x="Demand Index",
                    color="Tier",
                    orientation="h",
                    text="Demand Index",
                    title="Relative Monthly Demand Index (0–100)",
                    color_discrete_map={
                        "Very High": "#15803d",
                        "High": "#0d9488",
                        "Moderate": "#2563eb",
                        "Low": "#d97706",
                        "Very Low": "#64748b",
                    },
                )
                fig_rank.update_traces(texttemplate="%{text:.1f}", textposition="outside")
                fig_rank.update_layout(
                    yaxis={"categoryorder": "total ascending"},
                    xaxis_range=[0, max(100, float(res_df["demand_index"].max()) * 1.18)],
                    height=max(300, 62 * len(res_df) + 110),
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                )
                st.plotly_chart(fig_rank, width="stretch")

            with c2:
                row_w_list = [json.loads(s) for s in res_df["effective_weights_json"]]
                contrib_df = pd.DataFrame(
                    {
                        "Question": res_df["question"].str.slice(0, 34),
                        "Google Suggest": [
                            round(float(s) * float(w.get("google_suggest", 0)), 2)
                            for s, w in zip(res_df["google_suggest_score"], row_w_list)
                        ],
                        "Wikipedia": [
                            round(float(s) * float(w.get("wikimedia", 0)), 2)
                            for s, w in zip(res_df["wikimedia_score"], row_w_list)
                        ],
                        "Google Trends": [
                            round(float(s) * float(w.get("trends", 0)), 2)
                            for s, w in zip(res_df["trends_score"], row_w_list)
                        ],
                        "Ahrefs": [
                            round(float(s) * float(w.get("ahrefs", 0)), 2)
                            for s, w in zip(res_df["ahrefs_score"], row_w_list)
                        ],
                        "WildChat AI": [
                            round(float(s) * float(w.get("wildchat", 0)), 2)
                            for s, w in zip(res_df["wildchat_score"], row_w_list)
                        ],
                    }
                )
                # Drop columns with all zeros so chart stays clean
                active_signal_cols = [c for c in contrib_df.columns if c != "Question" and contrib_df[c].sum() > 0]
                if active_signal_cols:
                    contrib_long = contrib_df[["Question"] + active_signal_cols].melt(
                        id_vars="Question", var_name="Signal", value_name="Points"
                    )
                    fig_stack = px.bar(
                        contrib_long,
                        y="Question",
                        x="Points",
                        color="Signal",
                        orientation="h",
                        title="What Drives Each Score?",
                        color_discrete_map={
                            "Google Suggest": "#7c3aed",
                            "Wikipedia": "#0ea5e9",
                            "Google Trends": "#2563eb",
                            "Ahrefs": "#0d9488",
                            "WildChat AI": "#d97706",
                        },
                    )
                    fig_stack.update_layout(
                        yaxis={"categoryorder": "total ascending"},
                        height=max(300, 62 * len(res_df) + 110),
                        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                    )
                    st.plotly_chart(fig_stack, width="stretch")

            # Clean readable table
            st.markdown("#### Ranked Comparison Table")
            display_cols = [
                "rank",
                "question",
                "demand_index",
                "relative_share_pct",
                "demand_tier",
                "confidence_score",
                "confidence_label",
                "key_driver",
            ]
            st.dataframe(
                res_df[display_cols],
                width="stretch",
                hide_index=True,
                column_config={
                    "rank": st.column_config.NumberColumn("Rank", width="small"),
                    "question": st.column_config.TextColumn("Question", width="large"),
                    "demand_index": st.column_config.ProgressColumn(
                        "Demand Index", min_value=0, max_value=100, format="%.1f"
                    ),
                    "relative_share_pct": st.column_config.NumberColumn("Share", format="%.1f%%"),
                    "demand_tier": st.column_config.TextColumn("Demand Tier"),
                    "confidence_score": st.column_config.NumberColumn("Confidence", format="%.1f%%"),
                    "confidence_label": st.column_config.TextColumn("Certainty"),
                    "key_driver": st.column_config.TextColumn("Primary Driver"),
                },
            )

            # Export / Save row
            pdf_path = Path(__file__).resolve().parent / "AI_Question_Demand_Estimation_Report.pdf"
            b1, b2, b3, _ = st.columns([1.3, 1.15, 1.35, 1.8])
            with b1:
                st.download_button(
                    "Download Results (CSV)",
                    data=res_df.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig"),
                    file_name="ai_demand_results.csv",
                    mime="text/csv",
                    key="dl_results_csv",
                    width="stretch",
                )
            with b2:
                if st.button("Save Snapshot", width="stretch"):
                    _persist_run(res_df, output.effective_weights, output.nlp_backend, output.similarity_backend)
                    st.success("Saved to `data/processed/demand_results.csv`.")
            with b3:
                if pdf_path.exists():
                    st.download_button(
                        "Download Report (PDF)",
                        data=pdf_path.read_bytes(),
                        file_name="AI_Question_Demand_Estimation_Report.pdf",
                        mime="application/pdf",
                        key="dl_report_pdf_main",
                        width="stretch",
                    )

            # Plain-English breakdown per question
            st.markdown("#### Why Did Each Question Get This Score?")
            for _, row in res_df.iterrows():
                title = (
                    f"#{int(row['rank'])}  {row['question']}  —  "
                    f"{row['demand_index']:.1f}/100 ({row['demand_tier']})  ·  "
                    f"Confidence: {row['confidence_score']:.1f}% ({row['confidence_label']})"
                )
                with st.expander(title):
                    st.caption(f"**Confidence breakdown:** {row.get('confidence_breakdown', '')}")
                    ec1, ec2, ec3 = st.columns(3)
                    with ec1:
                        st.markdown("**Google India Autocomplete**")
                        st.write(f"Score: **{row['google_suggest_score']:.1f} / 95** ({row['suggest_count']} suggestions)")
                        s_list = json.loads(row.get("suggest_list_json", "[]") or "[]")
                        if s_list:
                            for s_item in s_list[:4]:
                                st.caption(f"• {s_item}")
                    with ec2:
                        st.markdown("**Wikipedia & Search Trends**")
                        st.write(f"Wikipedia: **{row['wikimedia_score']:.1f} / 95** ({row['wiki_avg_monthly_views']:,.0f} views/mo)")
                        wiki_arts = json.loads(row.get("wiki_articles_json", "[]") or "[]")
                        for wa in wiki_arts:
                            st.caption(f"• `{wa.get('title')}` — {wa.get('avg_monthly_views', 0):,.0f}/mo")
                        if row["trends_matched_keyword"]:
                            st.write(f"Trends: **{row['trends_score']:.1f} / 100** (`{row['trends_matched_keyword']}`, sim `{row['trends_similarity']:.2f}`)")
                        else:
                            st.caption("Trends CSV: no close match (auto re-weighted).")
                    with ec3:
                        st.markdown("**WildChat-1M India Prompts**")
                        st.write(
                            f"Matches: **{int(row['wildchat_match_count'])}** "
                            f"({row['wildchat_rate_per_1k']:.2f} per 1k prompts)"
                        )
                        samples = json.loads(row["wildchat_sample_matches_json"] or "[]")
                        if samples and int(row["wildchat_match_count"]) > 0:
                            for s in samples[:3]:
                                st.caption(f"• ({s['similarity']:.2f}) {s['prompt']}")
                        else:
                            st.caption(
                                f"None above threshold (closest similarity `{row['wildchat_top_similarity']:.2f}`). "
                                "Expand WildChat sample in the Data Signals tab for deeper coverage."
                            )

    # =========================================================================
    # TAB 2: DATA SIGNALS (READ-ONLY + OPTIONAL WILDCHAT EXPAND)
    # =========================================================================
    with tab_signals:
        st.subheader("Active Demand Signals")
        st.write("All signals below run automatically — no manual CSV uploads needed.")

        s1, s2 = st.columns(2)
        with s1:
            st.markdown("#### Live Public APIs (Always Fresh)")
            st.info(
                "**Google Autocomplete (India)** — Real-time search completion breadth, "
                "query precision, and mean relevance score for any phrase."
            )
            st.info(
                "**Wikimedia Monthly Pageviews** — Real human Wikipedia readership over "
                "the last 3 completed months for extracted topic concepts (log10-scaled)."
            )
        with s2:
            st.markdown("#### WildChat-1M India Sample")
            if wildchat_df is not None and not wildchat_df.empty:
                w1, w2 = st.columns(2)
                w1.metric("India User Prompts", f"{len(wildchat_df):,}")
                w2.metric(
                    "Scanned Conversations",
                    f"{wildchat_meta.get('scanned_conversations', 'N/A'):,}"
                    if isinstance(wildchat_meta.get("scanned_conversations"), int)
                    else "N/A",
                )
            else:
                st.warning("WildChat India sample not fetched yet.")

            expand_n = st.select_slider(
                "Refresh / Expand WildChat-1M Stream Size",
                options=[10_000, 20_000, 30_000, 50_000],
                value=min(WILDCHAT_MAX_SAMPLE_SIZE, 20_000),
            )
            if st.button("Refresh WildChat-1M India Sample"):
                pbar = st.progress(0, text="Streaming from Hugging Face...")
                status_txt = st.empty()

                def _cb(scanned: int, total: int, india_c: int, prompts_n: int) -> None:
                    pbar.progress(min(1.0, scanned / max(1, total)), text=f"Scanned {scanned:,}/{total:,}")
                    status_txt.caption(f"India conversations: {india_c:,} · Prompts: {prompts_n:,}")

                res = stream_wildchat_india(max_scan=int(expand_n), progress_callback=_cb, use_tqdm=False)
                if res.error:
                    st.error(res.error)
                else:
                    st.success(f"Updated! Extracted {len(res.prompts_df):,} Indian user prompts.")
                    st.rerun()

        if trends_result is not None and not trends_result.summary_df.empty:
            st.divider()
            st.markdown(f"#### Google Trends Reference ({trends_result.detected_region})")
            ts_df = trends_result.timeseries_df
            kw_cols = [c for c in ts_df.columns if c != "date"]
            fig_ts = px.line(
                ts_df,
                x="date",
                y=kw_cols,
                labels={"value": "Relative Interest (0–100)", "variable": "Keyword", "date": "Date"},
            )
            fig_ts.update_layout(height=340, legend=dict(orientation="h", yanchor="bottom", y=1.02))
            st.plotly_chart(fig_ts, width="stretch")

    # =========================================================================
    # TAB 3: HOW IT WORKS
    # =========================================================================
    with tab_method:
        st.subheader("Approach, Scoring & Honest Limitations")
        st.markdown(
            f"""
### 1. Why Indirect Demand Signals?
ChatGPT, Gemini, and Perplexity do not publish per-prompt monthly volumes. Rather than fabricating
exact prompt counts, this system computes a transparent **Relative Monthly Demand Index (0–100)**
using multiple independent, publicly accessible proxies:

- **Google India Autocomplete (`28%` default):** Measures live suggestion breadth, mean relevance (`google:suggestrelevance`), and exact-phrase query precision. Capped at `95` to avoid artificial saturation.
- **Google Trends India (`28%` default, when matched):** Combines mean interest (`50%`), recent 25% momentum (`30%`), and active non-zero days (`20%`). Automatically re-weighted out for unseen domains.
- **Wikimedia Monthly Pageviews (`14%` default):** Real human Wikipedia traffic over the last 3 completed months (`log10` scaled). Gently discounted when a question adds narrow budget constraints that a broad article cannot directly represent.
- **WildChat-1M India Prompts (`15%` default):** Streams real Indian user messages via Hugging Face and computes semantic match rate (`all-MiniLM-L6-v2` cosine similarity) per 1,000 scanned prompts.
- **Ahrefs Ordinal Band (`15%` default, optional):** Uses an explicit log10 ordinal tier scale (`0–6`) when present locally; never sums overlapping related keywords and never treats thresholds as exact counts.

### 2. Why Confidence Is Never 100%
Confidence is **strictly capped at `{MAX_CONFIDENCE_SCORE:.0f}%`** because indirect web/chat proxies
can never verify private AI platform prompt logs with 100% certainty. Each question's confidence blends:
1. **Signal Coverage (`40%`)** — how many independent signals returned substantive data (0 WildChat matches lowers coverage rather than pretending full certainty).
2. **Proxy Match Quality (`35%`)** — how directly each signal matches the exact question (broad Wikipedia topics and ordinal bands score lower than exact-phrase Trends matches).
3. **Inter-Signal Agreement (`25%`)** — if signals disagree sharply (e.g., Trends near `0` while Autocomplete is high), confidence drops automatically.

### 3. Generalization Across Any Domain
Zero product names, brand names, keywords, or questions are hardcoded in the system logic. Click
**Try Another Domain** on the **Estimate Demand** tab to test laptops, smartphones, running shoes,
and mutual funds live.

### 4. Key Limitations
- Relative index (`0–100`) measures **relative ordering and share**, not absolute monthly prompt counts.
- Early WildChat-1M streams contain mostly general/technical English prompts; increasing the sample toward `50,000` improves consumer-product coverage.
- Google Trends daily exports zero out very low-volume queries and re-scale curves inside the queried cohort.
            """
        )
        pdf_path = Path(__file__).resolve().parent / "AI_Question_Demand_Estimation_Report.pdf"
        if pdf_path.exists():
            st.download_button(
                "Download Full Technical Report (PDF)",
                data=pdf_path.read_bytes(),
                file_name="AI_Question_Demand_Estimation_Report.pdf",
                mime="application/pdf",
                key="dl_report_pdf_docs",
                width="content",
            )


if __name__ == "__main__":
    main()
