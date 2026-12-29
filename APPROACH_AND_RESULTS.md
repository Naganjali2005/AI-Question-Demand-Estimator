# Estimating Relative Monthly Demand for AI Questions in India

**Project Overview:** A domain-agnostic prototype that estimates the relative monthly demand for natural language questions asked by Indian users on AI platforms such as ChatGPT, Gemini, and Perplexity.  
**Repository:** https://github.com/Naganjali2005/AI-Question-Demand-Estimator  
**Core Stack:** Python 3.10 · Streamlit · Pandas · NumPy · Plotly · spaCy (`en_core_web_sm`) · Sentence Transformers (`all-MiniLM-L6-v2`) · Scikit-learn · Hugging Face Datasets · Requests · tqdm

---

## 1. The Problem and How I Approached It

AI assistants do not publish how many times users ask a specific question each month. Because there is no public ground truth for individual prompt volumes, pretending to output exact monthly prompt counts would only create misleading numbers.

Instead, I framed the problem around what *can* be measured honestly using public data: estimating a **relative demand index (0–100)**, each question's **share within the group (%)**, a plain **demand tier**, and a **confidence score** that reflects how strong and consistent the underlying evidence actually is.

I also wanted the system to work like a real tool rather than a one-off spreadsheet script:
- **No hardcoding:** There are no product names, brands, keywords, or fixed questions anywhere in the logic. Any question from any category runs through the exact same pipeline.
- **No manual file uploads:** A user can open the app, type any list of questions, and get results immediately using live public endpoints plus a pre-streamed AI conversation sample.
- **Transparent reasoning:** Every score can be expanded in the UI to inspect the exact autocomplete suggestions, Wikipedia pages, Google Trends matches, AI prompt matches, and confidence breakdown behind it.

---

## 2. System Pipeline and Data Sources

When a user enters a list of questions, each one moves through four straightforward stages:

1. **Question cleanup & intent detection (`src/nlp_processor.py`):** Normalizes text and currency formats (for example, `₹20,000` → `20000`, `Rs. 15k` → `15000`), classifies general intent (`comparison`, `price_budget`, `problem_solution`, `recommendation`, or `informational`), and extracts both a clean search phrase and core topic concepts using spaCy (`en_core_web_sm`) with a regex fallback.
2. **Multi-signal data collection (`src/live_signals.py`, `src/trends_loader.py`, `src/wildchat_streamer.py`):** Gathers up to five independent indirect proxies (detailed below). Live API responses are cached locally for 24 hours so repeated runs are fast and polite.
3. **Semantic matching (`src/semantic_matcher.py`):** Uses cached 384-dim `all-MiniLM-L6-v2` embeddings with cosine similarity (`0.55` threshold for keyword matching, `0.45` for AI prompts). If PyTorch/embeddings are unavailable — such as on lightweight cloud tiers — it falls back automatically to `scikit-learn` word + character TF-IDF and then to a built-in NumPy cosine scorer.
4. **Weighted scoring & confidence (`src/demand_estimator.py`):** Re-normalizes weights per question over only the signals that actually apply, computes the 0–100 demand index and confidence score, and writes plain-English explanations for each row.

### Why These Five Indirect Signals?

| Signal | Default Weight | How It Is Collected | What It Captures & Key Safeguard |
|---|---:|---|---|
| **Google Autocomplete (India)** | 28% | Live HTTP GET (`suggestqueries.google.com`, `gl=in`, `client=chrome`) | Real-time Indian query completions (up to 15), **mean** `google:suggestrelevance`, and exact-phrase precision. Capped at `95` to avoid saturating broad queries at `100`. |
| **Google Trends (India)** | 28% | Dynamic CSV parser (`data/raw/google_trends.csv`, 92 daily rows: Sep 29 – Dec 29, 2026) | Combines mean interest (`50%`), recent 25% momentum (`30%`), and non-zero active day share (`20%`). Automatically strips metadata rows, `: (India)` suffixes, and `<1` values. |
| **Wikimedia Pageviews** | 14% | Live MediaWiki Search API + Analytics REST API (last 3 completed months) | Real human Wikipedia readership (`log10`-scaled to `0–95`). Applies a `0.80×` specificity discount when a question adds a narrow budget constraint that a broad article does not directly represent. |
| **WildChat-1M (India)** | 15% | Hugging Face **streaming** (`allenai/WildChat-1M`, never downloads the 3.36 GB archive) | Real AI user prompts filtered to `country == "India"` (`user` turns only). Initial 10,000-conversation scan took ~29s and yielded **295** Indian conversations (**856** user prompts; expandable to `50,000`). |
| **Ahrefs Ordinal Band** | 15% | Optional local CSV enrichment (not auto-scraped) | Preserves original threshold bands (`>10000`, `>1000`, `>100`, `<100`) verbatim using an explicit `log10` ordinal tier (`0–6`). Related keywords are never blindly summed. |

**Note on Ahrefs:** Ahrefs' free keyword tool sits behind anti-bot verification and its API is paid, so the system intentionally does *not* scrape it. Keeping live Google Suggest and Wikimedia as the primary zero-upload signals solved the problem cleanly without fragile workarounds, while still supporting optional local Ahrefs CSVs if someone supplies them.

---

## 3. Scoring Logic and Why Confidence Is Never 100%

### Relative Demand Index (0–100)
For any question $q$, let $A_q$ be the signals that are both available and validly matched to $q$. Each weight is re-normalized over $A_q$ so that missing data or unrelated local CSVs do not artificially push down scores for new topics:

$$\text{Demand Index}(q) = \sum_{s \in A_q} \tilde{w}_s \cdot \text{Score}_s(q), \quad \tilde{w}_s = \frac{w_s}{\sum_{k \in A_q} w_k}$$

### Calibrated Confidence Score (Strictly Capped at 85%)
Early in testing, a naive confidence formula made scores look artificially certain — near 100% — because any non-empty live API hit earned a hardcoded `0.85` match quality score. In reality, indirect web and chat signals can *never* give 100% certainty about private AI platform logs. I replaced that formula with three honest pillars capped at **85%**:

$$\text{Confidence}(q) = \min\Big(85,\; 0.40 \cdot \text{Coverage} + 0.35 \cdot \text{Match Quality} + 0.25 \cdot \text{Signal Agreement}\Big)$$

- **Coverage (40%):** Share of the five signals returning meaningful evidence (`0` matches in an 856-prompt sample counts as partial informative absence, not full evidence).
- **Match Quality (35%):** How directly each proxy measures the exact phrasing (exact Trends matches score higher than broad Wikipedia articles or coarse ordinal bands).
- **Inter-Signal Agreement (25%):** Based on the spread of active signal scores (`1 − std / 50`). When signals disagree — for instance, high autocomplete interest alongside near-zero daily Google Trends — confidence drops automatically.

---

## 4. Results on the Initial Sample Questions

*Run configuration: live Google Suggest IN + live Wikimedia Pageviews + 92-day Google Trends India CSV + WildChat-1M India (856 user prompts), using `spaCy:en_core_web_sm` and `all-MiniLM-L6-v2` with zero manual uploads.*

| Rank | Question | Intent | Demand Index | Share | Confidence | Suggest IN | Wiki / mo | Trends | WildChat |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| **1** | Which is the best mattress in India? | `recommendation` | **37.67** | **28.8%** | 61.2% (Med) | 63.7 | 3,737 (`56.6`) | 22.35 | 0.0 |
| **2** | Which mattress is good for back pain? | `problem_solution` | **37.52** | **28.7%** | 59.3% (Med) | 68.7 | 3,396 (`55.9`) | 17.24 | 0.0 |
| **3** | Is Wakefit better than Sleepwell? | `comparison` | **29.68** | **22.7%** | 56.2% (Med) | 68.0 | 783 (`43.6`) | 0.31 | 0.0 |
| **4** | Which mattress should I buy under ₹20,000? | `price_budget` | **25.94** | **19.8%** | 57.1% (Med) | 56.1 | 3,737 (`45.3*`) | 0.00 | 0.0 |

*\*Includes the `0.80×` specificity discount because the broad `Mattress` Wikipedia article does not directly represent the `under ₹20,000` budget filter.*

**What the numbers tell us:**
- **Top two are practically tied:** Broad buying intent (*best mattress in India*, `28.8%`) and problem-led intent (*mattress for back pain*, `28.7%`) sit right next to each other, backed by both Google Trends (`22.35` with `33.7%` active days vs. `17.24` with `25.0%` active days) and strong Indian autocomplete interest.
- **Brand comparison sits lower with lower agreement:** *Is Wakefit better than Sleepwell?* ranks third (`22.7%` share) and records the lowest inter-signal agreement (`44%`, vs. `64%` for rank 1) because autocomplete interest is high (`68.0`) while daily Google Trends interest is almost flat (`0.31`, active on just `1.1%` of days).
- **Budget-specific query ranks fourth:** *Under ₹20,000* had zero daily Google Trends spikes and the lowest autocomplete score (`56.1`), reflecting more fragmented, lower-volume long-tail phrasing.
- **What WildChat-1M revealed:** Out of 10,000 streamed conversations, India was the **7th largest country** (`296` rows, `295` with non-empty user turns, `856` prompts, `286` English). None of those prompts exceeded `0.45` similarity to the four sample questions (closest: `0.192–0.321`), which honestly reflects that early WildChat data leans heavily toward general and technical queries rather than retail shopping.

---

## 5. Checking Generalization on Unseen Domains

To make sure nothing depended on the original topic, I ran four unrelated questions through the exact same app with zero configuration changes. **None of them matched the local Google Trends CSV** (`trends_matched_keyword = None` on all four — zero false positives), so the estimator smoothly re-weighted to live signals + WildChat:

| Rank | Unseen Question | Intent | Demand Index | Confidence | Suggest IN | Wiki / mo |
|---:|---|---|---:|---:|---:|---:|
| **1** | Is iPhone 16 better than Samsung S25? | `comparison` | **54.72** | 54.4% | 73.6 | 59,224 |
| **2** | Which running shoes are good under ₹5,000? | `price_budget` | **40.86** | 52.9% | 57.9 | 10,023 |
| **3** | Which is the best laptop for coding in India? | `recommendation` | **33.59** | 47.9% | 35.2 | 15,488 |
| **4** | How do I start a SIP mutual fund in India? | `informational` | **20.05** | 50.6% | 20.5 | 373 |

The relative ordering matches real-world Indian consumer interest intuitively, and every question gets a slightly lower confidence score than the matched sample set because fewer independent signals applied.

---

## 6. Issues Caught and Fixed While Building

Building and testing the prototype surfaced several real modeling bugs that were easy to miss at first glance:

1. **False matches in the fallback TF-IDF scorer:** In a tiny 4-row keyword corpus, standard IDF crushed the shared topic word and let generic modifiers (`best`, `india`) dominate — matching *"best laptop for coding in India"* to *"best mattress in India"* at `0.866`. Fix: damped IDF on small corpora (`< 20` docs), down-weighted generic modifiers, restricted char trigrams to content words, and kept out-of-vocabulary words in the query L2 norm. Similarity dropped from **`0.866` to `0.045`**.
2. **Cross-domain leakage in MiniLM embeddings:** At a `0.40` threshold, `all-MiniLM-L6-v2` still matched `laptop` to `mattress` (`0.487`) because both are Indian shopping recommendations. Fix: raised the default keyword similarity threshold to **`0.55`**, eliminating all false positives across the four unseen test questions.
3. **Google Suggest saturation at `100.0`:** Using the single highest `suggestrelevance` score plus `count / 10` pushed two different questions to `100.0` and distorted the ranking. Fix: switched to **mean** relevance across all returned completions, scaled breadth against `15`, included exact-phrase precision, and capped at `95`.
4. **Overconfident certainty scores:** Replaced the naive hardcoded `0.85` quality assumption with the 3-pillar confidence model (Coverage, Match Quality, Inter-Signal Agreement) capped at `85%`.
5. **Slow offline startup:** Added `local_files_only=True` priority loading plus an in-memory embedding cache so re-scoring runs instantly without repeated Hugging Face Hub checks.

---

## 7. Reliability, Honest Limitations, and Next Steps

**Built-in fallbacks (5 layers):** (1) 24-hour API cache + 8s timeout + graceful `available=False` handling; (2) per-question weight re-normalization; (3) `spaCy → blank+regex → pure regex` NLP fallback; (4) cached `MiniLM → scikit-learn TF-IDF → NumPy cosine` fallback; and (5) fault-tolerant WildChat streaming that skips malformed rows and saves partial progress. All **`8/8` automated tests** pass, and a headless Streamlit `AppTest` check confirmed all three tabs render with zero exceptions and zero warnings.

**Key limitations to keep in mind:**
- This is a **relative demand estimator (0–100)**, not an exact prompt counter. Converting the index to true monthly prompt volumes requires calibration against proprietary AI chat or referral logs.
- Early WildChat-1M streams skew toward coding and general chat. Expanding the stream toward `50,000` conversations (or adding Indian community Q&A sources such as Reddit India) would noticeably improve consumer-product coverage.
- Google Trends daily exports suppress very low-volume queries to `0` and rescale curves within each queried batch.
- If a live API cache entry expires after 24 hours while offline, it is skipped rather than served as stale data (a small enhancement worth adding next).

**What I would do next:** Add stale-cache fallback and parallel HTTP fetching for large question batches (50+ rows), broaden AI-prompt data beyond WildChat-1M, and fit a monotonic calibration curve once any real benchmark prompt counts become available.

**Running the app:** Run `streamlit run app.py` locally (`http://localhost:8501`), or deploy directly from GitHub on **Streamlit Community Cloud** (cloud-safe `requirements.txt` uses TF-IDF + regex automatically within the 1 GB RAM free tier) or **Hugging Face Spaces** (16 GB RAM free tier for full `all-MiniLM-L6-v2` + `spaCy`).
