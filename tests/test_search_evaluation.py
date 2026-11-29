import unittest

from evaluation.evaluate_search import evaluate_cases


class SearchEvaluationTests(unittest.TestCase):
    def test_evaluator_computes_precision_recall_and_rank_for_relevant_results(self):
        case = {
            "query": "sample query",
            "language": "en",
            "relevant": [
                {"source": "book.epub", "text_contains": "substantive phrase"},
                {"source": "other.pdf", "text_contains": "expected passage"},
            ],
        }
        results = [
            {
                "source": "book.epub",
                "location": "EPUB chapter: Chapter 3",
                "excerpt": "This contains a substantive phrase in its passage.",
            },
            {
                "source": "noise.epub",
                "location": "EPUB chapter: Contents",
                "excerpt": "Noise passage.",
            },
        ]

        report = evaluate_cases([case], lambda query, top_k: {"results": results}, 2)

        self.assertEqual(report["hit_at_1"], 1.0)
        self.assertEqual(report["mean_precision_at_k"], 0.5)
        self.assertEqual(report["mean_recall_at_k"], 0.5)
        self.assertEqual(report["mean_reciprocal_rank_at_k"], 1.0)
        self.assertEqual(report["results"][0]["first_relevant_rank"], 1)
        self.assertEqual(report["by_language"]["en"]["cases"], 1)
        self.assertEqual(report["by_language"]["en"]["hit_at_1"], 1.0)

    def test_evaluator_counts_misses_and_relevant_rank_beyond_cutoff(self):
        case = {
            "query": "sample query",
            "language": "pt",
            "relevant": [{"source": "book.epub", "text_contains": "expected phrase"}],
        }
        results = [
            {
                "source": "noise.epub",
                "location": "EPUB chapter: Contents",
                "excerpt": "Noise passage.",
            },
            {
                "source": "book.epub",
                "location": "EPUB chapter: Chapter 3",
                "excerpt": "This relevant passage is ranked after top-k.",
            },
        ]

        report = evaluate_cases(
            [case],
            lambda query, top_k: {"results": results},
            1,
        )

        self.assertEqual(report["hit_at_1"], 0.0)
        self.assertEqual(report["mean_precision_at_k"], 0.0)
        self.assertEqual(report["mean_recall_at_k"], 0.0)
        self.assertEqual(report["mean_reciprocal_rank_at_k"], 0.0)
        self.assertIsNone(report["results"][0]["first_relevant_rank"])
        self.assertEqual(report["by_language"]["pt"]["mean_recall_at_k"], 0.0)

    def test_evaluator_distinguishes_relevant_passage_from_other_chunk_in_same_chapter(self):
        case = {
            "query": "sample query",
            "language": "en",
            "relevant": [
                {"source": "book.epub", "text_contains": "dependency rule points inward"}
            ],
        }
        results = [
            {
                "source": "book.epub",
                "location": "EPUB chapter: Clean Architecture",
                "excerpt": "This chunk is from the same chapter, but discusses another topic.",
            },
            {
                "source": "book.epub",
                "location": "EPUB chapter: Clean Architecture",
                "excerpt": "The dependency rule points inward toward higher-level policies.",
            },
        ]

        report = evaluate_cases([case], lambda query, top_k: {"results": results}, 2)

        self.assertEqual(report["results"][0]["first_relevant_rank"], 2)
        self.assertEqual(report["hit_at_1"], 0.0)
        self.assertEqual(report["mean_recall_at_k"], 1.0)
        self.assertEqual(report["mean_reciprocal_rank_at_k"], 0.5)

    def test_evaluator_can_search_alternate_query_field_without_changing_labels(self):
        case = {
            "query": "pergunta original",
            "query_en": "translated query",
            "language": "pt",
            "relevant": [{"source": "book.epub", "text_contains": "target passage"}],
        }
        calls = []
        results = [
            {
                "source": "book.epub",
                "location": "EPUB chapter: One",
                "excerpt": "This is the target passage.",
            }
        ]

        report = evaluate_cases(
            [case],
            lambda query, top_k: (calls.append(query) or {"results": results}),
            1,
            query_field="query_en",
        )

        self.assertEqual(calls, ["translated query"])
        self.assertEqual(report["results"][0]["query"], "pergunta original")
        self.assertEqual(report["results"][0]["searched_query"], "translated query")
        self.assertEqual(report["results"][0]["first_relevant_rank"], 1)
        self.assertEqual(report["query_field"], "query_en")

    def test_evaluator_can_filter_development_and_validation_splits(self):
        cases = [
            {
                "query": "existing development case",
                "language": "en",
                "relevant": [{"source": "dev.pdf", "text_contains": "development"}],
            },
            {
                "query": "new validation case",
                "language": "pt",
                "split": "validation",
                "relevant": [{"source": "val.pdf", "text_contains": "validation"}],
            },
        ]
        calls = []

        def search(query, top_k):
            calls.append(query)
            source, text = (
                ("val.pdf", "validation passage")
                if query == "new validation case"
                else ("dev.pdf", "development passage")
            )
            return {
                "results": [
                    {"source": source, "location": "p. 1", "excerpt": text}
                ]
            }

        validation = evaluate_cases(cases, search, 1, split="validation")
        self.assertEqual(calls, ["new validation case"])
        self.assertEqual(validation["split"], "validation")
        self.assertEqual(validation["cases"], 1)
        self.assertEqual(validation["by_language"]["pt"]["mean_recall_at_k"], 1.0)

        development = evaluate_cases(cases, search, 1, split="development")
        self.assertEqual(development["cases"], 1)
        self.assertEqual(development["by_language"]["en"]["cases"], 1)

    def test_evaluator_rejects_invalid_cutoff_and_empty_dataset(self):
        with self.assertRaisesRegex(ValueError, "top_k must be positive"):
            evaluate_cases([], lambda query, top_k: {"results": []}, 0)
        with self.assertRaisesRegex(ValueError, "at least one case"):
            evaluate_cases([], lambda query, top_k: {"results": []}, 1)


if __name__ == "__main__":
    unittest.main()
