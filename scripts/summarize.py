"""Aggregate rank and retrieval-signal metrics without an LLM judge."""

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path


def percentile(values, percentage):
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    index = (len(ordered) - 1) * percentage / 100
    left = int(index)
    right = min(left + 1, len(ordered) - 1)
    return ordered[left] + (ordered[right] - ordered[left]) * (index - left)


def rank_metrics(rows, rank_field):
    ranks = [row[rank_field] for row in rows]
    return {
        "hit_at_1": sum(rank == 1 for rank in ranks) / len(rows),
        "hit_at_5": sum(rank is not None and rank <= 5 for rank in ranks) / len(rows),
        "hit_at_10": sum(rank is not None and rank <= 10 for rank in ranks) / len(rows),
        "mrr_at_10": statistics.mean(1 / rank if rank is not None and rank <= 10 else 0 for rank in ranks),
    }


def summarize(rows):
    count = len(rows)
    dense, hybrid = rank_metrics(rows, "dense_rank"), rank_metrics(rows, "hybrid_rank")
    timings = [row["hybrid_latency_ms"] for row in rows]
    return {
        "count": count,
        "dense": dense,
        "hybrid": hybrid,
        "hybrid_minus_dense_hit_at_1": hybrid["hit_at_1"] - dense["hit_at_1"],
        "hybrid_new_hit_at_1": sum(row["dense_rank"] != 1 and row["hybrid_rank"] == 1 for row in rows),
        "hybrid_lost_hit_at_1": sum(row["dense_rank"] == 1 and row["hybrid_rank"] != 1 for row in rows),
        "hybrid_rank_improved": sum((row["hybrid_rank"] or 11) < (row["dense_rank"] or 11) for row in rows),
        "hybrid_rank_worsened": sum((row["hybrid_rank"] or 11) > (row["dense_rank"] or 11) for row in rows),
        "keyword_positive_hit_rate": sum(row["keyword_positive_hit_count"] > 0 for row in rows) / count,
        "keyword_available_rate": sum(row["keyword_available"] for row in rows) / count,
        "gold_keyword_hit_rate": sum(row["gold_in_keyword_hits"] for row in rows) / count,
        "gold_dense_candidate_rate": sum(row["gold_in_dense_candidates"] for row in rows) / count,
        "gold_keyword_only_candidate_count": sum(row["gold_in_keyword_hits"] and not row["gold_in_dense_candidates"] for row in rows),
        "hard_negative_at_1": sum(bool(row["hybrid_results"]) and row["hybrid_results"][0]["record_id"] == row["hard_negative_id"] for row in rows) / count,
        "hybrid_latency_median_ms": statistics.median(timings),
        "hybrid_latency_p95_ms": percentile(timings, 95),
    }


def by_key(rows, fields):
    groups = defaultdict(list)
    for row in rows:
        key = "→".join(row[field] for field in fields)
        groups[key].append(row)
    return {key: summarize(group) for key, group in sorted(groups.items())}


def pct(value):
    return f"{value * 100:.1f}%"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    rows = [json.loads(line) for line in (args.run_dir / "results.jsonl").read_text(encoding="utf-8").splitlines()]
    if len({row["id"] for row in rows}) != len(rows) or not rows:
        raise ValueError("Expected a non-empty result file with unique case IDs")
    report = {"overall": summarize(rows), "by_language_pair": by_key(rows, ("corpus_language", "query_language")),
              "by_query_language": by_key(rows, ("query_language",)), "by_category": by_key(rows, ("category",)),
              "by_language_and_category": by_key(rows, ("corpus_language", "query_language", "category"))}
    (args.run_dir / "metrics.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    overall = report["overall"]
    print(f"Total cases: {overall['count']}")
    print(f"Dense Hit@1: {pct(overall['dense']['hit_at_1'])}; hybrid Hit@1: {pct(overall['hybrid']['hit_at_1'])}")
    print(f"Dense MRR@10: {overall['dense']['mrr_at_10']:.3f}; hybrid MRR@10: {overall['hybrid']['mrr_at_10']:.3f}")
    print(f"Gold found only by keyword candidate pool: {overall['gold_keyword_only_candidate_count']}")
    for pair, metrics in report["by_language_pair"].items():
        print(f"{pair}: n={metrics['count']}, dense hit@1={pct(metrics['dense']['hit_at_1'])}, hybrid hit@1={pct(metrics['hybrid']['hit_at_1'])}, keyword active={pct(metrics['keyword_positive_hit_rate'])}")


if __name__ == "__main__":
    main()
