"""Semantic similarity engine for matching natural language questions to signals.

Backend preference order:
1. Sentence Transformers (all-MiniLM-L6-v2) + cosine similarity
2. scikit-learn TfidfVectorizer (word + char_wb n-grams) + cosine similarity
3. Pure-NumPy token + character-trigram cosine similarity fallback

The active backend is always reported explicitly so results are transparent.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

import numpy as np

from config import (
    EMBEDDING_MODEL_NAME,
    SIMILARITY_THRESHOLD_EMBEDDING,
    SIMILARITY_THRESHOLD_KEYWORD_EMBEDDING,
    SIMILARITY_THRESHOLD_KEYWORD_TFIDF,
    SIMILARITY_THRESHOLD_TFIDF,
)


_FALLBACK_STOPWORDS = frozenset(
    {
        "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
        "do", "does", "did", "have", "has", "had", "can", "could", "should",
        "would", "will", "shall", "may", "might", "must", "i", "me", "my",
        "we", "our", "you", "your", "he", "she", "it", "they", "them",
        "what", "which", "who", "whom", "where", "when", "why", "how",
        "this", "that", "these", "those", "of", "to", "in", "on", "at",
        "by", "for", "with", "from", "about", "as", "into", "or", "and",
        "but", "if", "so", "than", "then",
    }
)


# Purely domain-agnostic query modifiers that appear across unrelated topics.
# Down-weighted in lexical fallback so "best laptop in India" does not falsely
# match "best mattress in India" in a small keyword corpus.
_GENERIC_MODIFIER_TERMS = frozenset(
    {
        "best", "top", "good", "better", "worst", "under", "below", "above",
        "within", "around", "budget", "price", "cost", "cheap", "affordable",
        "india", "indian", "vs", "versus", "compare", "compared", "comparison",
        "buy", "buying", "recommend", "recommended", "worth", "review", "reviews",
        "start", "new", "home", "online", "market",
    }
)


def _tokenize_for_fallback(text: str) -> list[tuple[str, float]]:
    cleaned = re.sub(r"[^\w\s]", " ", str(text or "").lower())
    words = [
        w
        for w in cleaned.split()
        if w not in _FALLBACK_STOPWORDS and (len(w) > 1 or w.isdigit())
    ]
    weighted: list[tuple[str, float]] = []
    for w in words:
        w_weight = 0.25 if w in _GENERIC_MODIFIER_TERMS else 1.0
        weighted.append((w, w_weight))
        if len(w) >= 4 and w not in _GENERIC_MODIFIER_TERMS:
            padded = f"<{w}>"
            for i in range(len(padded) - 2):
                weighted.append((f"#{padded[i : i + 3]}", 0.35))
    return weighted


def _pure_numpy_tfidf_cosine(queries: list[str], corpus: list[str]) -> np.ndarray:
    """Lightweight deterministic weighted cosine similarity matrix using only NumPy.

    Uses gentle IDF damping on small corpora (< 30 docs) so a shared topic noun
    across keywords (e.g. a product category appearing in 3 of 4 rows) is not
    crushed by IDF while generic modifiers like 'best' or 'india' dominate.
    """
    if not queries or not corpus:
        return np.zeros((len(queries), len(corpus)), dtype=np.float32)

    corpus_tokens = [_tokenize_for_fallback(doc) for doc in corpus]
    query_tokens = [_tokenize_for_fallback(q) for q in queries]

    n_docs = len(corpus_tokens)
    df_counts: Counter[str] = Counter()
    for toks in corpus_tokens:
        for t in {term for term, _ in toks}:
            df_counts[t] += 1

    vocab = {term: idx for idx, term in enumerate(df_counts.keys())}
    if not vocab:
        return np.zeros((len(queries), len(corpus)), dtype=np.float32)

    # Disable aggressive IDF when corpus is very small
    use_idf = n_docs >= 20
    idf = np.ones(len(vocab), dtype=np.float32)
    if use_idf:
        for term, idx in vocab.items():
            idf[idx] = math.log((1.0 + n_docs) / (1.0 + df_counts[term])) + 1.0

    def _vectorize(token_lists: list[list[tuple[str, float]]]) -> np.ndarray:
        mat = np.zeros((len(token_lists), len(vocab)), dtype=np.float32)
        for row_i, toks in enumerate(token_lists):
            if not toks:
                continue
            acc: dict[str, float] = {}
            for term, wt in toks:
                acc[term] = acc.get(term, 0.0) + wt
            norm_sq = 0.0
            for term, total_wt in acc.items():
                col_j = vocab.get(term)
                if col_j is not None:
                    val = total_wt * idf[col_j]
                    mat[row_i, col_j] = val
                    norm_sq += val * val
                else:
                    # Include out-of-vocabulary tokens in the L2 norm so unseen domain
                    # nouns dilute generic modifier overlap instead of vanishing.
                    norm_sq += total_wt * total_wt
            norm = math.sqrt(norm_sq) if norm_sq > 0 else 1.0
            mat[row_i] /= norm
        return mat

    q_mat = _vectorize(query_tokens)
    c_mat = _vectorize(corpus_tokens)
    sim = q_mat @ c_mat.T
    return np.clip(sim, 0.0, 1.0)


class SemanticMatcher:
    """Computes cosine similarity matrices between questions and target texts."""

    def __init__(
        self,
        model_name: str = EMBEDDING_MODEL_NAME,
        prefer_embeddings: bool = True,
    ) -> None:
        self.model_name = model_name
        self._st_model = None
        self._sklearn_available = False
        self.backend_name = "numpy_tfidf_fallback"
        self.is_embedding_backend = False
        self.load_note = ""

        if prefer_embeddings:
            self._try_load_sentence_transformers()

        if self._st_model is None:
            self._try_detect_sklearn()

    def _try_load_sentence_transformers(self) -> None:
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore

            try:
                # Prefer cached local weights first to avoid slow HF Hub retry checks
                self._st_model = SentenceTransformer(self.model_name, local_files_only=True)
            except Exception:
                self._st_model = SentenceTransformer(self.model_name)
            self._embedding_cache: dict[str, np.ndarray] = {}
            self.backend_name = f"sentence-transformers:{self.model_name}"
            self.is_embedding_backend = True
            self.load_note = "Dense semantic embeddings active (cached)."
        except ImportError:
            self._st_model = None
            self.load_note = "sentence-transformers not installed; using lexical-semantic TF-IDF fallback."
        except Exception as exc:
            self._st_model = None
            self.load_note = f"Embedding model unavailable ({type(exc).__name__}); using TF-IDF fallback."

    def _encode_cached(self, texts: list[str]) -> np.ndarray:
        """Encode texts with in-memory caching keyed by string hash."""
        if not hasattr(self, "_embedding_cache"):
            self._embedding_cache = {}
        missing_texts: list[str] = []
        missing_seen: set[str] = set()
        for t in texts:
            if t not in self._embedding_cache and t not in missing_seen:
                missing_seen.add(t)
                missing_texts.append(t)
        if missing_texts:
            embs = self._st_model.encode(
                missing_texts, normalize_embeddings=True, show_progress_bar=False
            )
            for k, vec in zip(missing_texts, np.asarray(embs, dtype=np.float32)):
                self._embedding_cache[k] = vec
        return np.vstack([self._embedding_cache[t] for t in texts]).astype(np.float32)

    def _try_detect_sklearn(self) -> None:
        try:
            import sklearn.feature_extraction.text  # noqa: F401
            import sklearn.metrics.pairwise  # noqa: F401

            self._sklearn_available = True
            self.backend_name = "sklearn:tfidf_word_char"
            self.is_embedding_backend = False
        except ImportError:
            self._sklearn_available = False
            self.backend_name = "numpy:tfidf_word_char_fallback"
            self.is_embedding_backend = False
            if not self.load_note:
                self.load_note = "scikit-learn not installed; using built-in NumPy TF-IDF cosine fallback."

    @property
    def default_prompt_threshold(self) -> float:
        return SIMILARITY_THRESHOLD_EMBEDDING if self.is_embedding_backend else SIMILARITY_THRESHOLD_TFIDF

    @property
    def default_keyword_threshold(self) -> float:
        return (
            SIMILARITY_THRESHOLD_KEYWORD_EMBEDDING
            if self.is_embedding_backend
            else SIMILARITY_THRESHOLD_KEYWORD_TFIDF
        )

    def similarity_matrix(self, queries: list[str], corpus: list[str]) -> np.ndarray:
        """Return a (len(queries), len(corpus)) cosine similarity matrix in [0, 1]."""
        if not queries or not corpus:
            return np.zeros((len(queries), len(corpus)), dtype=np.float32)

        queries_clean = [str(q or "").strip() for q in queries]
        corpus_clean = [str(c or "").strip() for c in corpus]

        if self._st_model is not None:
            q_emb = self._encode_cached(queries_clean)
            c_emb = self._encode_cached(corpus_clean)
            sim = np.matmul(q_emb, c_emb.T)
            return np.clip(sim, 0.0, 1.0)

        if self._sklearn_available:
            from sklearn.feature_extraction.text import TfidfVectorizer  # type: ignore
            from sklearn.metrics.pairwise import cosine_similarity  # type: ignore

            # Blend word n-gram (stopwords stripped) and char_wb n-gram TF-IDF for robustness
            word_vec = TfidfVectorizer(
                ngram_range=(1, 2), lowercase=True, sublinear_tf=True, stop_words="english"
            )
            char_vec = TfidfVectorizer(
                analyzer="char_wb", ngram_range=(3, 5), lowercase=True, sublinear_tf=True
            )

            combined_corpus = corpus_clean + queries_clean
            w_all = word_vec.fit_transform(combined_corpus)
            c_all = char_vec.fit_transform(combined_corpus)
            n_c = len(corpus_clean)
            sim_w = cosine_similarity(w_all[n_c:], w_all[:n_c])
            sim_c = cosine_similarity(c_all[n_c:], c_all[:n_c])
            sim = 0.75 * sim_w + 0.25 * sim_c
            return np.clip(sim.astype(np.float32), 0.0, 1.0)

        return _pure_numpy_tfidf_cosine(queries_clean, corpus_clean)

    def match_best(
        self,
        queries: list[str],
        candidates: list[str],
        threshold: float | None = None,
    ) -> list[dict[str, Any]]:
        """Find the single best-matching candidate for each query."""
        if not queries:
            return []
        if not candidates:
            return [
                {"matched_text": None, "matched_index": None, "similarity": 0.0, "is_match": False}
                for _ in queries
            ]

        thresh = self.default_keyword_threshold if threshold is None else float(threshold)
        sim_mat = self.similarity_matrix(queries, candidates)
        results: list[dict[str, Any]] = []
        for i in range(len(queries)):
            row = sim_mat[i]
            best_idx = int(np.argmax(row))
            best_sim = float(row[best_idx])
            is_match = best_sim >= thresh
            results.append(
                {
                    "matched_text": candidates[best_idx] if is_match else None,
                    "best_candidate": candidates[best_idx],
                    "matched_index": best_idx if is_match else None,
                    "similarity": round(best_sim, 4),
                    "is_match": is_match,
                }
            )
        return results

    def match_prompts(
        self,
        queries: list[str],
        prompts: list[str],
        threshold: float | None = None,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """Match each query against historical AI prompts and compute frequency stats."""
        if not queries:
            return []
        total_prompts = len(prompts)
        if total_prompts == 0:
            return [
                {
                    "match_count": 0,
                    "rate_per_1k": 0.0,
                    "mean_match_similarity": 0.0,
                    "top_similarity": 0.0,
                    "sample_matches": [],
                }
                for _ in queries
            ]

        thresh = self.default_prompt_threshold if threshold is None else float(threshold)
        sim_mat = self.similarity_matrix(queries, prompts)
        results: list[dict[str, Any]] = []
        for i in range(len(queries)):
            row = sim_mat[i]
            matched_indices = np.where(row >= thresh)[0]
            match_count = int(len(matched_indices))
            rate_per_1k = (match_count / total_prompts) * 1000.0
            top_sim = float(np.max(row)) if len(row) > 0 else 0.0
            mean_sim = float(np.mean(row[matched_indices])) if match_count > 0 else 0.0

            # Top-k examples sorted by similarity
            if match_count > 0:
                sorted_idx = matched_indices[np.argsort(row[matched_indices])[::-1][:top_k]]
            else:
                sorted_idx = np.argsort(row)[::-1][: min(2, total_prompts)]

            examples = [
                {"prompt": prompts[int(j)][:220], "similarity": round(float(row[int(j)]), 4)}
                for j in sorted_idx
            ]
            results.append(
                {
                    "match_count": match_count,
                    "rate_per_1k": round(rate_per_1k, 3),
                    "mean_match_similarity": round(mean_sim, 4),
                    "top_similarity": round(top_sim, 4),
                    "sample_matches": examples,
                }
            )
        return results
