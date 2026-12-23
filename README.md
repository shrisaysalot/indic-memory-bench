# IndicMemoryBench

A reproducible multilingual memory retrieval benchmark for the open-source
[Mem0 SDK](https://github.com/mem0ai/mem0). It measures how dense and hybrid
retrieval handle matched English, Hindi (Devanagari), and Romanized Hindi
memories and queries.

**60 synthetic scenarios · 360 indexed memories · 540 paired evaluations**

## Main finding

The benchmark reproduces a Hindi keyword-retrieval failure related to
[Mem0 issue #4884](https://github.com/mem0ai/mem0/issues/4884).
The English spaCy preprocessing can discard words containing Unicode combining
marks and leave an unrelated memory with a stronger lexical match.

An experimental script-aware preprocessing fallback preserves non-Latin input
and delegates Latin input to Mem0's original implementation. On a new index,
it recovered all four observed Hindi top-one ranking regressions.

| Metric | Original hybrid | Experimental hybrid |
| --- | ---: | ---: |
| Hindi → Hindi gold keyword hits | 8/60 (13.3%) | **60/60 (100%)** |
| Hindi → Hindi Hit@1 | 55/60 (91.7%) | **59/60 (98.3%)** |
| Hindi → Hindi MRR@10 | 0.9363 | **0.9917** |
| English → English Hit@1 | 54/60 (90.0%) | 54/60 (90.0%) |
| All queries Hit@1 | 415/540 (76.9%) | **419/540 (77.6%)** |
| All queries MRR@10 | 0.8570 | **0.8631** |

Four top-one gains, zero top-one losses, and identical dense-only gold ranks
across all 540 cases. The gains share one template, and this controlled
synthetic dataset needs validation on varied held-out and natural-language
examples. The fallback addresses lexical preprocessing only. Entity extraction,
other scripts, and reindexing existing production memories require further work.

## Dataset and evaluation design

The 60 scenarios each contain a gold memory, a semantically similar hard
negative, and a question in three language presentations. The benchmark creates
one 120-record corpus per memory language and queries each corpus in all three
languages (60 cases per language pair). Stable gold IDs make scoring deterministic.

The benchmark uses `infer=False` to evaluate retrieval independently of automatic
fact extraction. Dense-only scoring and native hybrid ranking share the same
semantic candidates and the same threshold. Hit@k measures the fraction of
questions where the single gold memory appears among the first k results.
MRR@10 rewards placing that memory near the top. Gold keyword coverage measures
whether the correct memory is in the internal positive BM25 candidate pool.

![Baseline retrieval metrics by language pair](results/baseline-001/language_matrix.png)

See the [dataset card](dataset/README.md), [baseline report](BASELINE_REPORT.md),
[paired comparison](results/preprocessing-001/comparison.json) and
[engineering journal](ENGINEERING_JOURNAL.md).

## Architecture

```mermaid
flowchart LR
    A[Python smoke test] --> B[Mem0 SDK]
    B --> C[Ollama local embedding API]
    B --> D[Ollama local extraction API]
    B --> E[Qdrant local vector and keyword index]
    B --> F[SQLite history]
```

See [the engineering journal](ENGINEERING_JOURNAL.md) for the setup decisions and verification. The exact upstream commit, model digests and key package versions are in [setup-manifest.json](setup-manifest.json).

## Reproduce on Windows

Install [uv](https://docs.astral.sh/uv/), [Ollama](https://ollama.com/) and Python 3.12. Use the already-inspected Mem0 source checkout or make a fresh checkout at the commit specified in the manifest.

```powershell
git clone https://github.com/mem0ai/mem0.git ../mem0-source
git -C ../mem0-source checkout 01e71093f862b7a76d83384433f7be3a955da06e
$env:UV_CACHE_DIR = Join-Path (Get-Location) '.cache\uv'
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe -r requirements.lock.txt -e ../mem0-source
```

Ensure Ollama is running locally, then download the models:

```powershell
ollama pull bge-m3
ollama pull qwen2.5:1.5b
ollama list
```

Run the smoke test. Each command starts a new Python process. Choose a fresh run directory for each seed operation.

```powershell
$env:PYTHONUTF8 = '1'
.\.venv\Scripts\python.exe scripts/local_smoke.py seed --run-dir runs/smoke-001
.\.venv\Scripts\python.exe scripts/local_smoke.py inspect --run-dir runs/smoke-001
.\.venv\Scripts\python.exe scripts/local_smoke.py infer --run-dir runs/smoke-001
```

The seed stage writes synthetic facts; the inspect stage verifies persistence, user scope and multilingual retrieval. The infer stage separately exercises automatic fact extraction using the local LLM. Qdrant, SQLite and JSON reports are stored in the specified run directory; each run is isolated from the next.

## Initial verification

The three smoke stages completed successfully on the pinned local SDK. The inspection process found all three original memory IDs, with no cross-user leakage in the four test queries. The expected memory was ranked first for English, Hindi, Romanized Hindi and an exact reference query. The extraction stage returned one correct stored memory with a retrievable entity contribution.

## Multilingual retrieval baseline

See the [dataset card](dataset/README.md) for the 60 matched scenarios, hard negatives and known limitations. The baseline stores 120 records per language and runs every query language against every corpus language. It compares Mem0's native hybrid ranking against dense-only scoring of the same captured semantic candidates using explicit gold memory IDs.

```powershell
.\.venv\Scripts\python.exe scripts/build_dataset.py
.\.venv\Scripts\python.exe scripts/run_baseline.py --run-dir runs/baseline-001
.\.venv\Scripts\python.exe scripts/summarize.py runs/baseline-001
```

The local run directory contains the dataset fingerprint, stored-ID map, per-query JSONL results and grouped metrics. Rerunning the command with the same configuration resumes unfinished queries. Use a new run directory to evaluate a different SDK revision or dataset version. Curated, synthetic benchmark evidence is included under [results](results).

The initial 540-query run has completed. See [BASELINE_REPORT.md](BASELINE_REPORT.md) for the metrics and reproducible Hindi preprocessing failure. To regenerate the diagnostics and visualization after a run:

```powershell
.\.venv\Scripts\python.exe scripts/diagnose_lexical.py runs/baseline-001
python scripts/plot_metrics.py runs/baseline-001/metrics.json
```

The plot script requires Matplotlib in the Python environment used to render the static figure.

## Multilingual preprocessing experiment

The experimental preprocessor delegates Latin-script inputs to the original
Mem0 function and passes non-Latin inputs through in lowercase NFC-normalized
form. The benchmark rebuilds a separate index and applies the same preprocessing
to queries. Run the original baseline first, then:

```powershell
.\.venv\Scripts\python.exe scripts/run_baseline.py --run-dir runs/preprocessing-001 --multilingual-preprocessing
.\.venv\Scripts\python.exe scripts/summarize.py runs/preprocessing-001
.\.venv\Scripts\python.exe scripts/compare_preprocessing.py runs/baseline-001 runs/preprocessing-001
```

The comparison reports paired top-rank gains and losses, candidate coverage,
and dense-rank changes across all nine language pairs. The variant is an
experiment layered over the pinned SDK, with its source hash in the run
manifest.

The initial experiment recovered four Hindi top-one misses with zero top-one
losses across all 540 cases. Same-script Hindi gold keyword coverage rose
from 8/60 to 60/60 and hybrid Hit@1 rose from 55/60 to 59/60. English-to-English
Hit@1 stayed at 54/60. The four gains share a template, so additional held-out
evaluation is needed before generalizing these results. Full results and
limitations are recorded in the [engineering journal](ENGINEERING_JOURNAL.md).
