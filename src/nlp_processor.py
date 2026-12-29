"""Domain-agnostic NLP preprocessing for natural language questions.

Uses spaCy (en_core_web_sm) when available, with a clean regex/heuristic fallback
so the prototype remains functional even in minimal environments.
Contains zero hardcoded product names, brands, or domain keywords.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from config import SPACY_MODEL_NAME
from src.utils import clean_whitespace, normalize_currency_tokens

# General English stopwords for lightweight keyword extraction
ENGLISH_STOPWORDS = frozenset(
    {
        "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
        "do", "does", "did", "have", "has", "had", "can", "could", "should",
        "would", "will", "shall", "may", "might", "must", "i", "me", "my",
        "mine", "we", "our", "you", "your", "he", "she", "it", "they", "them",
        "what", "which", "who", "whom", "whose", "where", "when", "why", "how",
        "this", "that", "these", "those", "of", "to", "in", "on", "at", "by",
        "for", "with", "from", "about", "as", "into", "like", "through", "after",
        "over", "between", "out", "against", "during", "without", "before",
        "around", "among", "or", "and", "but", "if", "so", "than", "then",
        "very", "really", "just", "also", "more", "most", "some", "any", "all",
        "buy", "get", "choose", "pick", "find", "give", "tell", "need", "want",
        "use", "make", "good", "better", "great", "please", "help", "me",
    }
)

# General grammatical patterns for converting questions -> search query candidates
COMPARISON_PATTERN = re.compile(
    r"\b(?:is\s+)?([a-z0-9][a-z0-9\s\-]{1,40}?)\s+(?:better\s+than|vs\.?|versus|compared\s+to|or)\s+([a-z0-9][a-z0-9\s\-]{1,40})\b",
    re.IGNORECASE,
)
PRICE_INTENT_PATTERN = re.compile(
    r"(?:₹|rs\.?|inr|\$|€|£)\s*\d|\b(?:under|below|less\s+than|within|around|budget|price|cost|cheap|affordable|expensive)\b",
    re.IGNORECASE,
)
PROBLEM_INTENT_PATTERN = re.compile(
    r"\b(?:pain|issue|problem|fix|solve|relief|remedy|cure|trouble|error|bug|broken|good\s+for|best\s+for|suitable\s+for|help\s+with)\b",
    re.IGNORECASE,
)
RECOMMENDATION_INTENT_PATTERN = re.compile(
    r"\b(?:best|top|recommend|recommended|worth\s+buying|should\s+i\s+buy|which\s+.*\s+buy|favorite|favourite)\b",
    re.IGNORECASE,
)
QUESTION_PREFIX_PATTERN = re.compile(
    r"^(?:can\s+you\s+tell\s+me\s+|could\s+you\s+|please\s+|tell\s+me\s+|"
    r"which\s+(?:is|are)\s+(?:the\s+)?|what\s+(?:is|are)\s+(?:the\s+)?|"
    r"who\s+(?:is|are)\s+(?:the\s+)?|where\s+(?:can\s+i|to)\s+|"
    r"how\s+(?:do\s+i|can\s+i|to)\s+|should\s+i\s+)",
    re.IGNORECASE,
)
FILLER_VERBS_PATTERN = re.compile(
    r"\b(?:should\s+i\s+buy|can\s+i\s+buy|to\s+buy|is\s+good\s+for|are\s+good\s+for|is\s+best\s+for)\b",
    re.IGNORECASE,
)


@dataclass
class ProcessedQuestion:
    """Structured NLP representation of an input question."""

    original_question: str
    normalized_question: str
    primary_query_candidate: str
    extracted_keywords: list[str] = field(default_factory=list)
    entities: list[dict[str, str]] = field(default_factory=list)
    intent: str = "informational"
    has_currency_or_budget: bool = False
    is_comparison: bool = False
    nlp_backend: str = "regex_fallback"

    def to_dict(self) -> dict[str, Any]:
        return {
            "original_question": self.original_question,
            "normalized_question": self.normalized_question,
            "primary_query_candidate": self.primary_query_candidate,
            "extracted_keywords": self.extracted_keywords,
            "entities": self.entities,
            "intent": self.intent,
            "has_currency_or_budget": self.has_currency_or_budget,
            "is_comparison": self.is_comparison,
            "nlp_backend": self.nlp_backend,
        }


class QuestionNLPProcessor:
    """Normalizes natural language questions using spaCy when available."""

    def __init__(self, model_name: str = SPACY_MODEL_NAME) -> None:
        self.model_name = model_name
        self._nlp = None
        self.backend_name = "regex_fallback"
        self._load_spacy()

    def _load_spacy(self) -> None:
        try:
            import spacy  # type: ignore

            try:
                self._nlp = spacy.load(self.model_name)
                self.backend_name = f"spacy:{self.model_name}"
            except OSError:
                # Model not downloaded yet; fall back to blank English tokenizer + regex
                self._nlp = spacy.blank("en")
                self.backend_name = "spacy:blank_en+regex"
        except Exception:
            self._nlp = None
            self.backend_name = "regex_fallback"

    def _detect_intent(self, raw_text: str, normalized_text: str) -> tuple[str, bool, bool]:
        is_comparison = bool(COMPARISON_PATTERN.search(normalized_text))
        has_budget = bool(PRICE_INTENT_PATTERN.search(raw_text)) or bool(
            PRICE_INTENT_PATTERN.search(normalized_text)
        )
        if is_comparison:
            return "comparison", has_budget, True
        if has_budget:
            return "price_budget", True, False
        if PROBLEM_INTENT_PATTERN.search(normalized_text):
            return "problem_solution", False, False
        if RECOMMENDATION_INTENT_PATTERN.search(normalized_text):
            return "recommendation", False, False
        return "informational", False, False

    def _build_query_candidate(self, normalized_text: str, is_comparison: bool) -> str:
        text = normalized_text.strip(" ?!.,;:")
        if is_comparison:
            match = COMPARISON_PATTERN.search(text)
            if match:
                left = clean_whitespace(match.group(1))
                right = clean_whitespace(match.group(2))
                return f"{left} vs {right}"
        # Strip leading interrogative phrase and trailing question verbs
        candidate = QUESTION_PREFIX_PATTERN.sub("", text)
        candidate = FILLER_VERBS_PATTERN.sub("for" if "for" in candidate else " ", candidate)
        candidate = re.sub(r"\b(?:is|are)\s+good\b", "", candidate)
        candidate = re.sub(r"\b(?:which|what|should|i|buy)\b", " ", candidate)
        candidate = clean_whitespace(candidate).strip(" -.,")
        if len(candidate) < 3:
            candidate = text
        return candidate

    def _extract_regex_keywords(self, normalized_text: str) -> list[str]:
        tokens = re.findall(r"[a-z0-9]+", normalized_text)
        keywords: list[str] = []
        seen: set[str] = set()
        for tok in tokens:
            if tok in ENGLISH_STOPWORDS or (len(tok) < 2 and not tok.isdigit()):
                continue
            if tok not in seen:
                seen.add(tok)
                keywords.append(tok)
        return keywords

    def process(self, question: str) -> ProcessedQuestion:
        raw = clean_whitespace(question)
        if not raw:
            return ProcessedQuestion(
                original_question="",
                normalized_question="",
                primary_query_candidate="",
                nlp_backend=self.backend_name,
            )

        # Normalize currency and typography (e.g., "₹20,000" -> "20000")
        normalized = normalize_currency_tokens(raw)
        normalized = normalized.replace("’", "'").replace("“", '"').replace("”", '"')
        normalized = re.sub(r"[^\w\s\-']", " ", normalized).lower()
        normalized = clean_whitespace(normalized)

        intent, has_budget, is_comparison = self._detect_intent(raw, normalized)
        query_candidate = self._build_query_candidate(normalized, is_comparison)

        entities: list[dict[str, str]] = []
        keywords: list[str] = []

        if self._nlp is not None and self._nlp.has_pipe("tagger"):
            doc = self._nlp(raw)
            # Named entities from spaCy model
            for ent in doc.ents:
                entities.append({"text": ent.text, "label": ent.label_})
            # Noun chunks + content lemmas
            seen_kw: set[str] = set()
            if self._nlp.has_pipe("parser"):
                for chunk in doc.noun_chunks:
                    cleaned_chunk = clean_whitespace(normalize_currency_tokens(chunk.text)).lower()
                    cleaned_chunk = re.sub(
                        r"^(?:the|a|an|which|what|my|our|your|this|that)\s+", "", cleaned_chunk
                    ).strip()
                    if cleaned_chunk and cleaned_chunk not in seen_kw and cleaned_chunk not in ENGLISH_STOPWORDS:
                        seen_kw.add(cleaned_chunk)
                        keywords.append(cleaned_chunk)
            for token in doc:
                if token.is_stop or token.is_punct or token.is_space:
                    continue
                if token.pos_ in ("NOUN", "PROPN", "ADJ", "NUM"):
                    lemma = normalize_currency_tokens(token.lemma_).lower().strip()
                    if lemma and lemma not in seen_kw and lemma not in ENGLISH_STOPWORDS:
                        seen_kw.add(lemma)
                        keywords.append(lemma)
        else:
            keywords = self._extract_regex_keywords(normalized)
            # Capture capitalized mid-sentence terms as heuristic entity candidates
            raw_tokens = re.findall(r"\b[A-Z][a-zA-Z0-9]{1,}\b", raw)
            first_word = raw.split()[0] if raw.split() else ""
            seen_ent: set[str] = set()
            for idx, tok in enumerate(raw_tokens):
                if idx == 0 and tok == first_word:
                    continue
                if tok not in seen_ent:
                    seen_ent.add(tok)
                    entities.append({"text": tok, "label": "CANDIDATE_ENTITY"})

        return ProcessedQuestion(
            original_question=raw,
            normalized_question=normalized,
            primary_query_candidate=query_candidate,
            extracted_keywords=keywords[:12],
            entities=entities,
            intent=intent,
            has_currency_or_budget=has_budget,
            is_comparison=is_comparison,
            nlp_backend=self.backend_name,
        )

    def process_batch(self, questions: list[str]) -> list[ProcessedQuestion]:
        return [self.process(q) for q in questions if clean_whitespace(q)]
