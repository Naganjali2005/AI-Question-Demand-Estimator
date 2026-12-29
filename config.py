"""Central configuration for the Generalized AI Question Demand Estimation System.

Contains only paths, algorithmic defaults, and scoring parameters.
No domain-specific keywords, brands, products, or questions belong here.
"""

from pathlib import Path

# Directory layout
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
SAMPLE_DATA_DIR = DATA_DIR / "sample"

# Default data file paths
DEFAULT_TRENDS_PATH = RAW_DATA_DIR / "google_trends.csv"
DEFAULT_AHREFS_KEYWORDS_PATH = RAW_DATA_DIR / "ahrefs_keywords.csv"
DEFAULT_AHREFS_PRIMARY_PATH = RAW_DATA_DIR / "ahrefs_primary_keywords.csv"
DEFAULT_WILDCHAT_PATH = RAW_DATA_DIR / "wildchat_india.csv"
DEFAULT_WILDCHAT_META_PATH = RAW_DATA_DIR / "wildchat_india_meta.json"
DEFAULT_SAMPLE_QUESTIONS_PATH = SAMPLE_DATA_DIR / "sample_questions.csv"

# Processed output paths
PROCESSED_TRENDS_PATH = PROCESSED_DATA_DIR / "trends_parsed.csv"
PROCESSED_AHREFS_PATH = PROCESSED_DATA_DIR / "ahrefs_scored.csv"
PROCESSED_RESULTS_PATH = PROCESSED_DATA_DIR / "demand_results.csv"
EVALUATION_LOG_PATH = PROCESSED_DATA_DIR / "evaluation_log.json"
LIVE_SIGNALS_CACHE_PATH = PROCESSED_DATA_DIR / "live_signals_cache.json"

# Live public API defaults (zero auth, zero CAPTCHA, zero manual uploads)
LIVE_HTTP_USER_AGENT = "AIDemandEstimatorPrototype/1.0 (https://github.com/local-prototype; research)"
LIVE_HTTP_TIMEOUT_SECONDS = 8
LIVE_CACHE_TTL_HOURS = 24
LIVE_SUGGEST_COUNTRY = "in"
LIVE_SUGGEST_LANGUAGE = "en"
WIKIMEDIA_MONTHS_WINDOW = 3
WIKIMEDIA_MAX_LOG10_VIEWS = 6.0  # 1,000,000 monthly views -> 100.0 score

# Google Trends parsing & scoring defaults
TRENDS_LT_ONE_VALUE = 0.5  # Numeric proxy for "<1" values (flag preserved separately)
TRENDS_RECENT_WINDOW_FRACTION = 0.25  # Last 25% of observations for momentum
TRENDS_SUBWEIGHT_MEAN = 0.50
TRENDS_SUBWEIGHT_RECENT = 0.30
TRENDS_SUBWEIGHT_NONZERO = 0.20

# Ahrefs explicit ordinal scoring scale (max tier = 6 -> normalized to 100)
# Never treats thresholds as exact monthly search counts.
AHREFS_MAX_ORDINAL_TIER = 6.0
AHREFS_RELATED_BREADTH_MAX_BONUS = 10.0  # Bounded non-additive breadth adjustment (0-10 pts)

# WildChat-1M streaming defaults
WILDCHAT_DATASET_NAME = "allenai/WildChat-1M"
WILDCHAT_DEFAULT_SAMPLE_SIZE = 10_000
WILDCHAT_MAX_SAMPLE_SIZE = 50_000
WILDCHAT_TARGET_COUNTRY = "India"
WILDCHAT_REQUIRED_FIELDS = [
    "conversation_id",
    "prompt",
    "country",
    "language",
    "timestamp",
    "model",
    "source",
]

# NLP & Semantic matching defaults
SPACY_MODEL_NAME = "en_core_web_sm"
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
SIMILARITY_THRESHOLD_EMBEDDING = 0.45
SIMILARITY_THRESHOLD_KEYWORD_EMBEDDING = 0.55  # Prevents cross-domain false matches (e.g. laptop vs mattress)
SIMILARITY_THRESHOLD_TFIDF = 0.20
SIMILARITY_THRESHOLD_KEYWORD_TFIDF = 0.22
WILDCHAT_RATE_SATURATION_PER_1K = 5.0  # log1p scaling anchor (5+ matches per 1k prompts -> near max)

# Default composite demand index weights (automatically re-normalized over available signals)
# Live signals work out-of-the-box with zero manual uploads. Optional CSVs (Trends/Ahrefs)
# seamlessly blend in when present or matched.
DEFAULT_SIGNAL_WEIGHTS = {
    "google_suggest": 0.28,
    "wikimedia": 0.14,
    "trends": 0.28,
    "ahrefs": 0.15,
    "wildchat": 0.15,
}

# Indirect proxies can never guarantee 100% certainty about private AI prompt counts.
MAX_CONFIDENCE_SCORE = 85.0

# Demand tier thresholds (on 0-100 Relative Demand Index)
DEMAND_TIERS = [
    (70.0, "Very High"),
    (50.0, "High"),
    (32.0, "Moderate"),
    (15.0, "Low"),
    (0.0, "Very Low"),
]

# Confidence label thresholds (on 0-85 realistic Confidence Score)
CONFIDENCE_LABELS = [
    (65.0, "High"),
    (42.0, "Medium"),
    (0.0, "Low"),
]
