"""Exercise local Mem0 in separate write/read processes using synthetic facts."""

import argparse
import json
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OLLAMA_URL = "http://127.0.0.1:11434"
EMBEDDING_MODEL = "bge-m3:latest"
EXTRACTION_MODEL = "qwen2.5:1.5b"
DIMENSIONS = 1024

FACTS = [
    ("train", "Maya's train to Delhi leaves at 7 PM. The booking reference is ND-4821."),
    ("food", "Maya prefers vegetarian meals when travelling."),
    ("other_trip", "Maya's bus to Jaipur leaves at 9 AM on Monday."),
]
QUERIES = {
    "english": "When does Maya's train to Delhi leave?",
    "hindi": "माया की दिल्ली वाली ट्रेन कितने बजे निकलती है?",
    "romanized_hindi": "Maya ki Dilli wali train kitne baje nikalti hai?",
    "exact_reference": "ND-4821",
}


def open_memory(run_dir, collection_name="indic_memory_smoke"):
    # Mem0 reads these settings at import time. Keep this experiment's data
    # and model cache together, and direct every inference request to localhost.
    cache_dir = ROOT / ".cache"
    os.environ["MEM0_DIR"] = str(run_dir / "mem0")
    os.environ["MEM0_TELEMETRY"] = "false"
    os.environ["FASTEMBED_CACHE_PATH"] = str(cache_dir / "fastembed")
    os.environ["HF_HOME"] = str(cache_dir / "huggingface")

    from mem0 import Memory

    config = {
        "vector_store": {
            "provider": "qdrant",
            "config": {
                "collection_name": collection_name,
                "path": str(run_dir / "qdrant"),
                "on_disk": True,
                "embedding_model_dims": DIMENSIONS,
            },
        },
        "embedder": {
            "provider": "ollama",
            "config": {
                "model": EMBEDDING_MODEL,
                "ollama_base_url": OLLAMA_URL,
                "embedding_dims": DIMENSIONS,
            },
        },
        "llm": {
            "provider": "ollama",
            "config": {
                "model": EXTRACTION_MODEL,
                "ollama_base_url": OLLAMA_URL,
                "temperature": 0.0,
                "max_tokens": 384,
            },
        },
        "history_db_path": str(run_dir / "history.db"),
    }
    return Memory.from_config(config)


def seed(memory, run_dir):
    manifest_path = run_dir / "seed.json"
    if manifest_path.exists():
        raise RuntimeError("This run is already seeded. Use a new run directory for a fresh test.")

    vector = memory.embedding_model.embed("Maya travels by train.", "add")
    if len(vector) != DIMENSIONS:
        raise RuntimeError(f"Expected {DIMENSIONS} embedding dimensions; received {len(vector)}")
    print(f"Ollama embedding verified: {len(vector)} dimensions")

    memory_ids = {}
    for fact_id, text in FACTS:
        result = memory.add(text, user_id="maya-demo", metadata={"fact_id": fact_id}, infer=False)
        added = result["results"]
        if len(added) != 1:
            raise RuntimeError(f"Failed to store exactly one memory for {fact_id}: {result}")
        memory_ids[fact_id] = added[0]["id"]

    # The other user's record is deliberately closer to the exact ID query.
    # Correct scoping must prevent it from leaking into Maya's results.
    decoy = memory.add(
        "The Delhi train with reference ND-4821 leaves at 4 PM.",
        user_id="other-demo",
        metadata={"fact_id": "scope_decoy"},
        infer=False,
    )
    if len(decoy["results"]) != 1:
        raise RuntimeError("Failed to insert the other-user scope test")
    manifest = {"memory_ids": memory_ids, "decoy_id": decoy["results"][0]["id"]}
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Stored {len(memory_ids)} Maya memories and one separate-user memory.")


def inspect(memory, run_dir):
    manifest = json.loads((run_dir / "seed.json").read_text(encoding="utf-8"))
    stored = memory.get_all(filters={"user_id": "maya-demo"}, top_k=10)["results"]
    expected_ids = set(manifest["memory_ids"].values())
    if {row["id"] for row in stored} != expected_ids:
        raise RuntimeError("Persistent memory IDs differ from the original write process")

    reports = {}
    for query_name, query in QUERIES.items():
        results = memory.search(
            query, filters={"user_id": "maya-demo"}, top_k=3, explain=True,
        )["results"]
        result_ids = [row["id"] for row in results]
        if any(row["id"] not in expected_ids for row in results):
            raise RuntimeError(f"Results escaped the requested user scope: {query_name}")
        relevant_id = manifest["memory_ids"]["train"]
        if query_name in ("english", "exact_reference") and relevant_id not in result_ids:
            raise RuntimeError(f"Smoke test could not retrieve the known English memory: {query_name}")
        reports[query_name] = {
            "query": query,
            "train_memory_rank": result_ids.index(relevant_id) + 1 if relevant_id in result_ids else None,
            "results": results,
        }
        print(f"{query_name}: expected fact rank = {reports[query_name]['train_memory_rank']}")

    history = memory.history(manifest["memory_ids"]["train"])
    report = {"persisted_ids": len(stored), "scope_leakage": False, "queries": reports, "train_history": history}
    (run_dir / "retrieval.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    print("Persistence and scoped search verified. Raw scores recorded in retrieval.json.")


def infer(memory, run_dir):
    # A separate user prevents extraction outputs from contaminating the known
    # raw memories in the controlled retrieval smoke test.
    message = "I am Tara. I collect blue postage stamps and keep them in a red album."
    added = memory.add(message, user_id="extraction-demo", infer=True)["results"]
    results = memory.search(
        "What does Tara collect?", filters={"user_id": "extraction-demo"}, top_k=5, explain=True,
    )["results"]
    report = {"conversation": message, "extracted_memories": added, "retrieval": results}
    (run_dir / "extraction.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    if not added or not results:
        raise RuntimeError("Local LLM extraction did not yield a retrievable memory. Inspect extraction.json.")
    print(f"Local LLM extracted {len(added)} memories; search returned {len(results)} results.")
    print("Extracted facts:")
    for row in added:
        print(row["memory"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("seed", "inspect", "infer"))
    parser.add_argument("--run-dir", type=Path, default=ROOT / "runs" / "smoke-001")
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    stages = {"seed": seed, "inspect": inspect, "infer": infer}
    memory = open_memory(run_dir)
    try:
        stages[args.stage](memory, run_dir)
    finally:
        memory.close()
        memory.vector_store.client.close()


if __name__ == "__main__":
    main()
