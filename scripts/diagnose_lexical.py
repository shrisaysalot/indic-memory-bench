"""Record upstream tokenization and ranking details for an observed failure."""

import argparse
import json
import os
from pathlib import Path

from local_smoke import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    os.environ["MEM0_DIR"] = str(run_dir / "mem0")
    os.environ["MEM0_TELEMETRY"] = "false"

    from mem0.utils.lemmatization import lemmatize_for_bm25
    manifest = json.loads((run_dir / "run-manifest.json").read_text(encoding="utf-8"))
    if manifest.get("preprocessing", {}).get("variant") == "non-latin-raw-nfc":
        from multilingual_preprocessing import make_preprocessor

        lemmatize_for_bm25 = make_preprocessor(lemmatize_for_bm25)

    data = json.loads((ROOT / "dataset" / "scenarios.json").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in (run_dir / "results.jsonl").read_text(encoding="utf-8").splitlines()]
    scenarios = {row["id"]: row for row in data["scenarios"]}
    corpus = {row[label]: row[field] for row in data["scenarios"] for label, field in (("gold_id", "memory"), ("distractor_id", "distractor"))}

    def detail(row):
        language = row["corpus_language"]
        scenario = scenarios[row["scenario_id"]]
        gold = corpus[row["gold_id"]][language]
        top_result = row["hybrid_results"][0] if row["hybrid_results"] else None
        top_text = corpus[top_result["record_id"]][language] if top_result else None
        gold_result = next((hit for hit in row["hybrid_results"] if hit["record_id"] == row["gold_id"]), None)
        return {
            "case_id": row["id"],
            "query": row["query"],
            "expected_answer": scenario["answer"][language],
            "query_bm25_preprocessing": lemmatize_for_bm25(row["query"]),
            "gold_text": gold,
            "gold_bm25_preprocessing": lemmatize_for_bm25(gold),
            "dense_gold_rank": row["dense_rank"],
            "hybrid_gold_rank": row["hybrid_rank"],
            "gold_keyword_hit": row["gold_in_keyword_hits"],
            "gold_hybrid_score": gold_result,
            "hybrid_top_result": top_result,
            "hybrid_top_text": top_text,
            "hybrid_top_bm25_preprocessing": lemmatize_for_bm25(top_text) if top_text else None,
        }

    hindi_baseline_rows = [row for row in rows if row["corpus_language"] == row["query_language"] == "hi"]
    regressions = [detail(row) for row in hindi_baseline_rows if row["dense_rank"] == 1 and row["hybrid_rank"] != 1]
    identifier = next(row for row in hindi_baseline_rows if row["scenario_id"] == "identifier-train-01")
    output = {"hindi_top1_regressions": regressions, "hindi_exact_identifier_example": detail(identifier)}
    (run_dir / "lexical-diagnostics.json").write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Recorded {len(regressions)} Hindi-on-Hindi top-1 ranking regressions and an exact-ID example.")


if __name__ == "__main__":
    main()
