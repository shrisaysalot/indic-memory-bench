"""Compare the paired retrieval ranks of a baseline and preprocessing experiment."""

import argparse
import json
from pathlib import Path

from run_baseline import load_completed
from summarize import rank_metrics


def compare(baseline, candidate):
    if baseline.keys() != candidate.keys():
        raise ValueError("Both runs must contain identical case IDs")
    before = list(baseline.values())
    after = [candidate[row["id"]] for row in before]
    return {
        "count": len(before),
        "baseline": rank_metrics(before, "hybrid_rank"),
        "candidate": rank_metrics(after, "hybrid_rank"),
        "baseline_gold_keyword_hits": sum(row["gold_in_keyword_hits"] for row in before),
        "candidate_gold_keyword_hits": sum(row["gold_in_keyword_hits"] for row in after),
        "top1_gains": sum(a["hybrid_rank"] != 1 and b["hybrid_rank"] == 1 for a, b in zip(before, after)),
        "top1_losses": sum(a["hybrid_rank"] == 1 and b["hybrid_rank"] != 1 for a, b in zip(before, after)),
        "dense_rank_changes": sum(a["dense_rank"] != b["dense_rank"] for a, b in zip(before, after)),
        "top1_losses_ids": [a["id"] for a, b in zip(before, after) if a["hybrid_rank"] == 1 and b["hybrid_rank"] != 1],
        "top1_gains_ids": [a["id"] for a, b in zip(before, after) if a["hybrid_rank"] != 1 and b["hybrid_rank"] == 1],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    original_manifest = json.loads((args.baseline / "run-manifest.json").read_text(encoding="utf-8"))
    candidate_manifest = json.loads((args.candidate / "run-manifest.json").read_text(encoding="utf-8"))
    if {k: v for k, v in candidate_manifest.items() if k != "preprocessing"} != original_manifest:
        raise ValueError("The runs differ in more than preprocessing")
    baseline = load_completed(args.baseline / "results.jsonl")
    candidate = load_completed(args.candidate / "results.jsonl")
    groups = {"overall": compare(baseline, candidate)}
    languages = sorted({row["corpus_language"] for row in baseline.values()})
    for corpus in languages:
        for query in languages:
            ids = [
                key for key, row in baseline.items()
                if row["corpus_language"] == corpus and row["query_language"] == query
            ]
            if ids:
                groups[f"{corpus}->{query}"] = compare(
                    {key: baseline[key] for key in ids},
                    {key: candidate[key] for key in ids},
                )
    (args.candidate / "comparison.json").write_text(json.dumps(groups, indent=2) + "\n", encoding="utf-8")
    for scope, group in groups.items():
        print(
            f"{scope}: Hit@1 {group['baseline']['hit_at_1']:.1%} -> "
            f"{group['candidate']['hit_at_1']:.1%}; gold keyword hits "
            f"{group['baseline_gold_keyword_hits']} -> {group['candidate_gold_keyword_hits']} "
            f"of {group['count']}; dense rank changes {group['dense_rank_changes']}"
        )


if __name__ == "__main__":
    main()
