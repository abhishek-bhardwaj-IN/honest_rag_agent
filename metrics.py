import math
import collections
import re
import logging
import numpy as np

logger = logging.getLogger("Metrics")


class HeuristicMatcher:
    """
    Handles rule-based comparisons for specific data types (Booleans, Years, Refusals).
    """

    def __init__(self):
        self.refusal_keywords = [
            "does not specify", "cannot confirm", "unable to find",
            "context does not mention", "i don't know", "information not provided"
        ]

    def is_refusal(self, text: str) -> bool:
        """Detects if the model refused to answer."""
        text = text.lower()
        return any(k in text for k in self.refusal_keywords)

    def extract_bool(self, text: str):
        """
        Extracts 'yes' or 'no' from the start of the sentence.
        Returns: 'yes', 'no', or None.
        """
        # Look for yes/no at start, possibly followed by punctuation
        match = re.match(r"^\s*(yes|no)[,.]?", text.lower())
        if match:
            return match.group(1)
        return None

    def extract_years(self, text: str):
        """Extracts 4-digit years (1000-2999). Returns a set of integers."""
        return set(map(int, re.findall(r"\b(1\d{3}|2\d{3})\b", text)))

    def check_heuristic_match(self, gen: str, ref: str):
        """
        Compare using heuristics.
        Returns: (score, reason) or (None, None) if no heuristic applied.
        Score is 1.0 (Correct), 0.0 (Incorrect), or 0.5 (Refusal).
        """
        # 1. Refusal Check
        if self.is_refusal(gen):
            # If ground truth exists but model refused -> "Retrieval Fail" (0.0 or 0.5 depending on policy)
            return 0.0, "refusal"

        # 2. Boolean Check
        gen_bool = self.extract_bool(gen)
        ref_bool = self.extract_bool(ref)
        if gen_bool and ref_bool:
            return (1.0, "bool_match") if gen_bool == ref_bool else (0.0, "bool_mismatch")

        # 3. Year Check (if reference is a year)
        ref_years = self.extract_years(ref)
        if ref_years:
            gen_years = self.extract_years(gen)
            # If the specific reference year is missing from generation -> Fail
            if not ref_years.issubset(gen_years):
                return 0.0, "year_mismatch"
            return 1.0, "year_match"

        return None, None


class MetricsCalculator:
    def __init__(self, embedding_fn=None):
        self.embedding_fn = embedding_fn
        self.heuristics = HeuristicMatcher()

    def _normalize_and_tokenize(self, text: str):
        text = text.lower()
        text = re.sub(r'[^a-z0-9\s]', '', text)
        return text.split()

    def _cosine_similarity(self, vec1, vec2):
        dot_prod = np.dot(vec1, vec2)
        mag_a = np.linalg.norm(vec1)
        mag_b = np.linalg.norm(vec2)
        if mag_a == 0 or mag_b == 0: return 0.0
        return dot_prod / (mag_a * mag_b)

    def _compute_lcs(self, tokens1, tokens2):
        m, n = len(tokens1), len(tokens2)
        dp = [[0] * (n + 1) for _ in range(m + 1)]
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if tokens1[i - 1] == tokens2[j - 1]:
                    dp[i][j] = dp[i - 1][j - 1] + 1
                else:
                    dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
        return dp[m][n]

    def compute(self, generated_text: str, reference_text: str):
        """
        Computes standard NLP metrics AND runs heuristics.
        """
        # A. Run Heuristics First
        h_score, h_reason = self.heuristics.check_heuristic_match(generated_text, reference_text)

        # B. Standard NLP Metrics
        gen_tokens = self._normalize_and_tokenize(generated_text)
        ref_tokens = self._normalize_and_tokenize(reference_text)

        # Basic overlap
        if not gen_tokens or not ref_tokens:
            precision, recall, f1, rouge_l, bleu_1 = 0.0, 0.0, 0.0, 0.0, 0.0
        else:
            gen_counter = collections.Counter(gen_tokens)
            ref_counter = collections.Counter(ref_tokens)
            overlap = list((gen_counter & ref_counter).elements())

            precision = len(overlap) / len(gen_tokens)
            recall = len(overlap) / len(ref_tokens)
            f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

            # ROUGE-L
            lcs_len = self._compute_lcs(gen_tokens, ref_tokens)
            r_lcs_p = lcs_len / len(gen_tokens)
            r_lcs_r = lcs_len / len(ref_tokens)
            rouge_l = 2 * (r_lcs_p * r_lcs_r) / (r_lcs_p + r_lcs_r) if (r_lcs_p + r_lcs_r) > 0 else 0.0

            # BLEU-1
            bp = 1.0 if len(gen_tokens) > len(ref_tokens) else math.exp(1 - (len(ref_tokens) / len(gen_tokens)))
            bleu_1 = bp * precision

        # C. Semantic Score
        semantic_score = 0.0
        if self.embedding_fn:
            try:
                vec_gen = self.embedding_fn.embed_query(generated_text)
                vec_ref = self.embedding_fn.embed_query(reference_text)
                semantic_score = self._cosine_similarity(vec_gen, vec_ref)
            except Exception as e:
                logger.warning(f"Embedding failed: {e}")

        return {
            "heuristic_score": h_score,  # Might be None
            "heuristic_reason": h_reason,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "rouge_l": round(rouge_l, 4),
            "bleu_1": round(bleu_1, 4),
            "semantic_score": round(semantic_score, 4)
        }