"""Unit and integration tests for the Generalized AI Question Demand Estimator.

Tests use synthetic, multi-domain fixtures (no hardcoded production assumptions).
Run with: python -m unittest discover -s tests -v
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import DEFAULT_TRENDS_PATH
from src.ahrefs_loader import compute_ordinal_score, load_ahrefs_data, parse_volume_threshold
from src.demand_estimator import DemandEstimator
from src.nlp_processor import QuestionNLPProcessor
from src.semantic_matcher import SemanticMatcher
from src.trends_loader import load_google_trends_csv
from src.utils import normalize_currency_tokens


class TestTrendsLoader(unittest.TestCase):
    def test_parses_metadata_suffixes_and_lt_one(self) -> None:
        csv_text = (
            "Category: All categories\n"
            "\n"
            "Day,wireless earbuds: (India),laptop under 50000: (India)\n"
            "2026-10-01,0,<1\n"
            "2026-10-02,40,10\n"
            "2026-10-03,60,20\n"
            "2026-10-04,80,<1\n"
        )
        res = load_google_trends_csv(csv_text.encode("utf-8"), lt_one_proxy=0.5)
        self.assertEqual(res.detected_region, "India")
        self.assertIn("wireless earbuds", res.timeseries_df.columns)
        self.assertIn("laptop under 50000", res.timeseries_df.columns)
        self.assertEqual(len(res.summary_df), 2)
        laptop_row = res.summary_df[res.summary_df["keyword"] == "laptop under 50000"].iloc[0]
        self.assertEqual(int(laptop_row["lt_one_count"]), 2)
        self.assertAlmostEqual(float(laptop_row["mean_interest"]), (0.5 + 10 + 20 + 0.5) / 4, places=2)

    def test_real_workspace_trends_csv(self) -> None:
        if not DEFAULT_TRENDS_PATH.exists():
            self.skipTest("data/raw/google_trends.csv not present")
        res = load_google_trends_csv(DEFAULT_TRENDS_PATH)
        self.assertEqual(res.detected_region, "India")
        self.assertEqual(len(res.summary_df), 4)
        self.assertGreater(len(res.timeseries_df), 80)


class TestAhrefsOrdinalLoader(unittest.TestCase):
    def test_ordinal_ordering_preserved(self) -> None:
        _, s_lt100, _, exact1 = compute_ordinal_score("<", 100)
        _, s_gt100, _, exact2 = compute_ordinal_score(">", 100)
        _, s_gt1k, _, _ = compute_ordinal_score(">", 1000)
        _, s_gt10k, _, _ = compute_ordinal_score(">", 10000)
        self.assertFalse(exact1)
        self.assertFalse(exact2)
        self.assertLess(s_lt100, s_gt100)
        self.assertLess(s_gt100, s_gt1k)
        self.assertLess(s_gt1k, s_gt10k)

    def test_parse_text_operators(self) -> None:
        op, val = parse_volume_threshold("greater than 10000")
        self.assertEqual(op, ">")
        self.assertEqual(val, 10000.0)
        op2, val2 = parse_volume_threshold("less than 100")
        self.assertEqual(op2, "<")
        self.assertEqual(val2, 100.0)

    def test_no_blind_summing_of_related_keywords(self) -> None:
        # Synthetic unrelated domain (air purifiers)
        csv_text = (
            "question_id,keyword,volume_raw,volume_operator,volume_threshold,is_primary,country,source,collected_date\n"
            "A1,air purifier india,>1000,>,1000,true,IN,ahrefs,2026-12-01\n"
            "A1,best air purifier india,>1000,>,1000,false,IN,ahrefs,2026-12-01\n"
            "A1,hepa air purifier,>1000,>,1000,false,IN,ahrefs,2026-12-01\n"
            "A2,air purifier under 10000,<100,<,100,true,IN,ahrefs,2026-12-01\n"
        )
        res = load_ahrefs_data(keywords_source=csv_text.encode("utf-8"), include_breadth_bonus=True)
        a1 = res.primary_summary_df[res.primary_summary_df["question_id"] == "A1"].iloc[0]
        # Primary >1000 is tier 3 (50.0); with bounded breadth bonus it stays well below 65 (NOT summed to 150)
        self.assertEqual(float(a1["ordinal_tier"]), 3.0)
        self.assertEqual(int(a1["related_keyword_count"]), 2)
        self.assertLessEqual(float(a1["breadth_bonus"]), 10.0)
        self.assertLess(float(a1["composite_ahrefs_score"]), 65.0)
        self.assertEqual(a1["volume_raw"], ">1000")


class TestNLPAndEstimator(unittest.TestCase):
    def test_currency_normalization(self) -> None:
        self.assertEqual(normalize_currency_tokens("under ₹20,000"), "under 20000")
        self.assertEqual(normalize_currency_tokens("below Rs. 15k"), "below 15000")
        self.assertEqual(normalize_currency_tokens("around ₹1.5 lakh"), "around 150000")

    def test_nlp_intent_generalization(self) -> None:
        nlp = QuestionNLPProcessor()
        self.assertEqual(nlp.process("Is Honda City better than Hyundai Verna?").intent, "comparison")
        self.assertEqual(nlp.process("Which smartphone should I buy under ₹30,000?").intent, "price_budget")
        self.assertEqual(nlp.process("Which chair is good for neck pain?").intent, "problem_solution")
        self.assertEqual(nlp.process("Which is the best credit card in India?").intent, "recommendation")

    def test_end_to_end_re_normalization_and_three_signals(self) -> None:
        trends_csv = (
            "Category: All categories\n\n"
            "Day,best coffee maker india: (India),espresso machine under 15000: (India)\n"
            "2026-12-01,80,10\n"
            "2026-12-02,90,20\n"
        )
        ahrefs_csv = (
            "question_id,keyword,volume_raw,volume_operator,volume_threshold,is_primary,country,source,collected_date\n"
            "C1,best coffee maker india,>10000,>,10000,true,IN,ahrefs,2026-12-01\n"
            "C2,espresso machine under 15000,<100,<,100,true,IN,ahrefs,2026-12-01\n"
        )
        wc_df = pd.DataFrame(
            {
                "conversation_id": ["1", "2", "3"],
                "prompt": [
                    "Which is the best coffee maker in India for home?",
                    "Recommend a good coffee maker for Indian kitchens",
                    "How to debug a Python recursion error?",
                ],
                "country": ["India", "India", "India"],
                "language": ["English", "English", "English"],
                "timestamp": ["2026-12-01", "2026-12-02", "2026-12-03"],
                "model": ["gpt-4", "gpt-4", "gpt-4"],
                "source": ["allenai/WildChat-1M"] * 3,
            }
        )
        t_res = load_google_trends_csv(trends_csv.encode("utf-8"))
        a_res = load_ahrefs_data(keywords_source=ahrefs_csv.encode("utf-8"))
        estimator = DemandEstimator(matcher=SemanticMatcher(prefer_embeddings=False))

        out = estimator.estimate(
            questions=[
                "Which is the best coffee maker in India?",
                "Which espresso machine should I buy under ₹15,000?",
                "What is quantum entanglement?",
            ],
            trends_result=t_res,
            ahrefs_result=a_res,
            wildchat_df=wc_df,
            enable_live_signals=False,
        )
        self.assertEqual(len(out.results_df), 3)
        self.assertAlmostEqual(sum(out.effective_weights.values()), 1.0, places=3)
        top_q = out.results_df.iloc[0]["question"]
        self.assertIn("coffee maker", top_q.lower())
        bottom_row = out.results_df.iloc[-1]
        self.assertIn("quantum", bottom_row["question"].lower())
        self.assertEqual(float(bottom_row["demand_index"]), 0.0)


if __name__ == "__main__":
    unittest.main()
