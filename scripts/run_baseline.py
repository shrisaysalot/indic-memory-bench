"""Run pinned local Mem0 retrieval and a paired dense-only ranking ablation."""

import argparse
import hashlib
import json
import time
from pathlib import Path
from unittest.mock import patch

from local_smoke import ROOT, open_memory


TOP_K = 10
THRESHOLD = 0.1
BATCH_SIZE = 10


def read_dataset():
    path = ROOT / "dataset" / "scenarios.json"
    content = path.read_bytes()
    dataset = json.loads(content)
    return dataset, hashlib.sha256(content).hexdigest()


def scope_for(language):
    return {"user_id": f"indic-benchmark-{language}"}


def corpus_for(scenarios, language):
    records = {}
    for row in scenarios:
        records[row["gold_id"]] = row["memory"][language]
        records[row["distractor_id"]] = row["distractor"][language]
    return records


def get_record_mapping(memory, language, records):
    existing = memory.get_all(filters=scope_for(language), top_k=len(records) + 1)["results"]
    text_to_record_id = {text: record_id for record_id, text in records.items()}
    mapping = {}
    for item in existing:
        record_id = text_to_record_id.get(item["memory"])
        if record_id is None:
            raise RuntimeError(f"The {language} corpus contains a memory outside the dataset")
        if record_id in mapping:
            raise RuntimeError(f"Duplicate stored fact in {language}: {record_id}")
        mapping[record_id] = item["id"]
    return mapping


def seed_corpus(memory, scenarios, language):
    records = corpus_for(scenarios, language)
    mapping = get_record_mapping(memory, language, records)
    if len(mapping) == len(records):
        print(f"{language}: all {len(records)} memories present; reuse persisted corpus.", flush=True)
        return mapping
    pending = [(record_id, text) for record_id, text in records.items() if record_id not in mapping]
    for start in range(0, len(pending), BATCH_SIZE):
        batch = pending[start:start + BATCH_SIZE]
        messages = [{"role": "user", "content": text} for _, text in batch]
        result = memory.add(messages, **scope_for(language), infer=False, metadata={"dataset": "indic-memory-bench-v1", "corpus_language": language})
        added = result["results"]
        if len(added) != len(batch) or any(item["memory"] != text for item, (_, text) in zip(added, batch)):
            raise RuntimeError(f"Mem0 returned an unexpected set of raw memories for {language}")
        for item, (record_id, _) in zip(added, batch):
            mapping[record_id] = item["id"]
        print(f"{language}: indexed {len(mapping)}/{len(records)}", flush=True)

    persisted = get_record_mapping(memory, language, records)
    if persisted != mapping or set(persisted) != set(records):
        raise RuntimeError(f"Stored UUID verification failed for {language}")
    return persisted


def rank_of(gold_id, result_ids):
    return result_ids.index(gold_id) + 1 if gold_id in result_ids else None


def evaluate_case(memory, scenario, corpus_language, query_language, mapping):
    from mem0.utils.scoring import score_and_rank

    query = scenario["query"][query_language]
    gold_uuid = mapping[scenario["gold_id"]]
    inverse_ids = {uuid: record_id for record_id, uuid in mapping.items()}
    original_dense_search = memory.vector_store.search
    original_keyword_search = memory.vector_store.keyword_search
    trace = {}

    def capture_dense(*args, **kwargs):
        hits = original_dense_search(*args, **kwargs)
        trace["dense"] = hits
        return hits

    def capture_keyword(*args, **kwargs):
        hits = original_keyword_search(*args, **kwargs)
        trace["keyword"] = hits
        return hits

    # Both rankings use the same dense candidate pool, embedding and query.
    # Capturing search results avoids issuing a second embedding request.
    # Raw insertion bypasses entity indexing, so this stage compares dense
    # retrieval against Mem0's configured hybrid ranking over empty entities.
    started = time.perf_counter()
    with patch.object(memory.vector_store, "search", side_effect=capture_dense), patch.object(memory.vector_store, "keyword_search", side_effect=capture_keyword):
        hybrid_results = memory.search(query, filters=scope_for(corpus_language), top_k=TOP_K, threshold=THRESHOLD, explain=True)["results"]
    duration_ms = (time.perf_counter() - started) * 1000

    if "dense" not in trace or "keyword" not in trace:
        raise RuntimeError("The expected SDK retrieval calls were not observed")
    dense_candidates = [{"id": str(hit.id), "score": hit.score, "payload": hit.payload} for hit in trace["dense"]]
    dense_only = score_and_rank(dense_candidates, {}, {}, THRESHOLD, TOP_K)
    keyword_hits = trace["keyword"]
    keyword_ids = [str(hit.id) for hit in keyword_hits or [] if hit.score > 0]
    dense_ids = [str(hit["id"]) for hit in dense_only]
    hybrid_ids = [str(hit["id"]) for hit in hybrid_results]
    all_ids = [str(hit["id"]) for hit in dense_candidates] + keyword_ids + dense_ids + hybrid_ids
    if any(uuid not in inverse_ids for uuid in all_ids):
        raise RuntimeError("A retrieved memory escaped the intended corpus scope")

    return {
        "id": f"{scenario['id']}|{corpus_language}|{query_language}",
        "scenario_id": scenario["id"],
        "category": scenario["category"],
        "kind": scenario["kind"],
        "corpus_language": corpus_language,
        "query_language": query_language,
        "query": query,
        "gold_id": scenario["gold_id"],
        "hard_negative_id": scenario["distractor_id"],
        "dense_rank": rank_of(gold_uuid, dense_ids),
        "hybrid_rank": rank_of(gold_uuid, hybrid_ids),
        "dense_candidates_count": len(dense_candidates),
        "gold_in_dense_candidates": any(row["id"] == gold_uuid for row in dense_candidates),
        "keyword_available": keyword_hits is not None,
        "keyword_positive_hit_count": len(keyword_ids),
        "gold_in_keyword_hits": gold_uuid in keyword_ids,
        "dense_results": [{"record_id": inverse_ids[str(hit["id"])], "score": hit["score"]} for hit in dense_only],
        "hybrid_results": [{"record_id": inverse_ids[str(hit["id"])], "score": hit["score"], "score_details": hit.get("score_details")} for hit in hybrid_results],
        "hybrid_latency_ms": round(duration_ms, 3),
    }


def load_completed(path):
    if not path.exists():
        return {}
    rows = {}
    with path.open(encoding="utf-8") as file:
        for line in file:
            row = json.loads(line)
            if row["id"] in rows:
                raise ValueError(f"Duplicate result row: {row['id']}")
            rows[row["id"]] = row
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=ROOT / "runs" / "baseline-001")
    parser.add_argument("--multilingual-preprocessing", action="store_true")
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    dataset, dataset_sha = read_dataset()
    scenarios = dataset["scenarios"]
    languages = dataset["languages"]
    setup = json.loads((ROOT / "setup-manifest.json").read_text(encoding="utf-8"))
    manifest = {"dataset_sha256": dataset_sha, "dataset_version": dataset["version"], "setup": setup,
                "corpus_size": len(scenarios) * 2, "top_k": TOP_K, "threshold": THRESHOLD, "infer": False}
    if args.multilingual_preprocessing:
        source = Path(__file__).with_name("multilingual_preprocessing.py")
        manifest["preprocessing"] = {
            "variant": "non-latin-raw-nfc",
            "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        }
    manifest_path = run_dir / "run-manifest.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
            raise RuntimeError("Run configuration changed. Use a new run directory.")
    else:
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    memory = open_memory(run_dir, collection_name="indic_memory_benchmark")
    if args.multilingual_preprocessing:
        from mem0.memory import main as memory_main
        from mem0.utils import lemmatization
        from multilingual_preprocessing import make_preprocessor

        preprocess = make_preprocessor(lemmatization.lemmatize_for_bm25)
        lemmatization.lemmatize_for_bm25 = preprocess
        memory_main.lemmatize_for_bm25 = preprocess
    results_path = run_dir / "results.jsonl"
    completed = load_completed(results_path)
    total = len(scenarios) * len(languages) ** 2
    try:
        mappings = {language: seed_corpus(memory, scenarios, language) for language in languages}
        (run_dir / "memory-map.json").write_text(json.dumps(mappings, indent=2) + "\n", encoding="utf-8")
        for corpus_language in languages:
            for query_language in languages:
                for scenario in scenarios:
                    case_id = f"{scenario['id']}|{corpus_language}|{query_language}"
                    if case_id in completed:
                        continue
                    row = evaluate_case(memory, scenario, corpus_language, query_language, mappings[corpus_language])
                    with results_path.open("a", encoding="utf-8") as file:
                        file.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                    completed[case_id] = row
                    if len(completed) % 30 == 0:
                        print(f"Evaluated {len(completed)}/{total} cases", flush=True)
        if len(completed) != total:
            raise RuntimeError(f"Expected {total} results, found {len(completed)}")
        print(f"Full benchmark complete: {total} paired retrieval results.", flush=True)
    finally:
        memory.close()
        memory.vector_store.client.close()


if __name__ == "__main__":
    main()
