# Generalized AI Question Demand Estimation System

**Live App:** [ai-question-demand-estimator-btnzr2lfsj8ruzfs7zjhb2.streamlit.app](https://ai-question-demand-estimator-btnzr2lfsj8ruzfs7zjhb2.streamlit.app/)

A domain-agnostic, zero-upload prototype that estimates **relative monthly demand in India (0–100 index)** for natural language questions asked on AI platforms (ChatGPT, Gemini, Perplexity).

## Key Capabilities
- **Zero manual uploads:** Automatically queries live **Google India Autocomplete (`gl=in`)** and **Wikimedia Monthly Pageviews REST API** for any question from any domain.
- **5 Indirect Demand Signals:** Google Suggest IN (`28%`), Google Trends India CSV (`28%`, auto-loaded if matched), Wikimedia Pageviews (`14%`), WildChat-1M India (`15%`, 856 user prompts streamed from 10k conversations), and optional Ahrefs ordinal CSV (`15%`, never scraped).
- **Honest Calibration:** Strictly caps confidence at **85%** (40% Coverage + 35% Match Quality + 25% Inter-Signal Agreement) and caps live proxies at **95** to avoid artificial saturation.
- **Zero Hardcoding:** No brands, products, keywords, or questions exist in `src/` or `app.py`.
- **5 Fallback Layers:** 24h local cache + graceful API degradation, per-question weight re-normalization, `spaCy → regex` NLP fallback, cached `MiniLM → TF-IDF → NumPy` cosine similarity fallback, and fault-tolerant WildChat streaming.

## Project Structure

```text
ai_demand_estimator/
├── app.py                                 # Clean 3-tab upload-free Streamlit dashboard
├── config.py                              # Paths, weights, thresholds, API settings
├── APPROACH_AND_RESULTS.md                # Full submission report (Markdown)
├── Wakefit_AI_Demand_Estimator_Report.docx # Ready-to-submit styled Word report
├── requirements.txt
├── data/
│   ├── raw/
│   │   ├── google_trends.csv              # 92 daily rows (India, Sep–Dec 2026)
│   │   ├── wildchat_india.csv             # 856 Indian user prompts (from 10k stream)
│   │   └── wildchat_india_meta.json       # Stream metadata & country distribution
│   ├── processed/                         # Live API cache & saved evaluation runs
│   └── sample/                            # Test fixtures only (not app logic)
├── src/
│   ├── live_signals.py                    # Google Suggest IN + Wikimedia Pageviews APIs
│   ├── trends_loader.py                   # Dynamic Google Trends CSV parser
│   ├── ahrefs_loader.py                   # Explicit ordinal scorer (optional local CSV)
│   ├── wildchat_streamer.py               # HF Datasets streaming pipeline
│   ├── nlp_processor.py                   # spaCy + regex normalization & intent
│   ├── semantic_matcher.py                # Cached MiniLM + TF-IDF + NumPy fallback
│   ├── demand_estimator.py                # Composite estimator & 3-pillar confidence
│   └── utils.py                           # Safe IO & currency helpers
├── scripts/
│   ├── inspect_wildchat.py                # Inspect WildChat-1M schema & countries
│   ├── fetch_wildchat_india.py            # Stream N conversations (default 10k, up to 50k)
│   └── build_report_docx.py               # Regenerate styled DOCX report
└── tests/
    └── test_pipeline.py                   # Automated unit & integration tests (8/8 pass)
```

## Quick Start

```powershell
cd e:\zolilo\ai_demand_estimator
pip install -r requirements.txt
python -m spacy download en_core_web_sm
streamlit run app.py
```

Open **http://localhost:8501**.

## Useful Commands

```powershell
# Run automated tests
python -m unittest discover -s tests -v

# Expand WildChat-1M India sample to 50,000 conversations
python scripts/fetch_wildchat_india.py --max-scan 50000

# Regenerate the Word report
python scripts/build_report_docx.py
```

## Deployment
- **Recommended:** **Hugging Face Spaces** (SDK: Streamlit, free **16 GB RAM** tier handles `torch` + `all-MiniLM-L6-v2` + `spaCy`).
- **Alternative:** **Streamlit Community Cloud** (push to GitHub → `share.streamlit.io` → deploy `app.py`; optionally drop `sentence-transformers`/`spacy` if constrained by the 1 GB free RAM tier).

For complete methodology, verified Wakefit & cross-domain results, bugs caught & fixed, and limitations, see [APPROACH_AND_RESULTS.md](APPROACH_AND_RESULTS.md) or [Wakefit_AI_Demand_Estimator_Report.docx](Wakefit_AI_Demand_Estimator_Report.docx).
