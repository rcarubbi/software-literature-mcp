from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable

from literature_mcp.application.searching import SearchBooks
from literature_mcp.infrastructure.configuration import load_settings
from literature_mcp.infrastructure.embeddings import create_embedding_provider
from literature_mcp.infrastructure.sqlite_index import SQLiteIndexRepository


def result_matches(result: dict[str, Any], expected: dict[str, str]) -> bool:
    return (
        result["source"] == expected["source"]
        and expected["text_contains"].casefold() in result["excerpt"].casefold()
    )


def evaluate_cases(
    cases: list[dict[str, Any]],
    search: Callable[[str, int], dict[str, Any]],
    top_k: int,
    query_field: str = "query",
    split: str | None = None,
) -> dict[str, Any]:
    if top_k < 1:
        raise ValueError("top_k must be positive")
    if split is not None:
        cases = [
            case for case in cases
            if case.get("split", "development") == split
        ]

    reports = []
    for case in cases:
        query = case[query_field]
        results = search(query, top_k)["results"][:top_k]
        relevant = case["relevant"]
        matched = [
            expected
            for expected in relevant
            if any(result_matches(result, expected) for result in results)
        ]
        ranks = [
            rank
            for rank, result in enumerate(results, start=1)
            if any(result_matches(result, expected) for expected in relevant)
        ]
        first_rank = min(ranks) if ranks else None
        reports.append(
            {
                "query": case["query"],
                "searched_query": query,
                "first_relevant_rank": first_rank,
                "relevant_found": len(matched),
                "relevant_total": len(relevant),
                "precision_at_k": len(matched) / top_k,
                "recall_at_k": len(matched) / len(relevant) if relevant else 0.0,
                "reciprocal_rank_at_k": 1 / first_rank if first_rank else 0.0,
                "top_results": [
                    {
                        "source": result["source"],
                        "location": result["location"],
                    }
                    for result in results
                ],
            }
        )

    count = len(reports)
    if not count:
        raise ValueError("evaluation dataset must contain at least one case")

    def summarize(group: list[dict[str, Any]]) -> dict[str, float | int]:
        size = len(group)
        return {
            "cases": size,
            "hit_at_1": sum(r["first_relevant_rank"] == 1 for r in group) / size,
            "mean_precision_at_k": sum(r["precision_at_k"] for r in group) / size,
            "mean_recall_at_k": sum(r["recall_at_k"] for r in group) / size,
            "mean_reciprocal_rank_at_k": sum(
                r["reciprocal_rank_at_k"] for r in group
            )
            / size,
        }

    by_language = {}
    for case, report in zip(cases, reports):
        by_language.setdefault(case.get("language", "unspecified"), []).append(report)

    return {
        **summarize(reports),
        "top_k": top_k,
        "query_field": query_field,
        "split": split,
        "by_language": {
            language: summarize(group) for language, group in sorted(by_language.items())
        },
        "results": reports,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate bundled-book retrieval.")
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument(
        "--split",
        choices=("development", "validation"),
        help="Evaluate one dataset split; unlabeled existing cases count as development.",
    )
    parser.add_argument(
        "--query-field",
        default="query",
        help="Dataset field to search (for example, query_en for translated-query comparison).",
    )
    parser.add_argument(
        "--cases",
        type=Path,
        default=Path(__file__).with_name("search_cases.json"),
    )
    args = parser.parse_args()
    dataset = json.loads(args.cases.read_text(encoding="utf-8"))

    project_root = Path(__file__).resolve().parents[1]
    settings = load_settings(project_root)
    searcher = SearchBooks(
        settings,
        SQLiteIndexRepository(settings),
        create_embedding_provider(settings),
    )
    report = evaluate_cases(
        dataset["cases"],
        lambda query, top_k: searcher.execute(query, top_k=top_k),
        args.top_k,
        args.query_field,
        args.split,
    )
    report["index_path"] = str(settings.database_path)
    report["model"] = settings.embedding_model
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
