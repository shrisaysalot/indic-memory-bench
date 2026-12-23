# IndicMemoryBench engineering journal

## Session 1 — Local Mem0 setup

**Goal.** Run the actual Mem0 open-source SDK locally and verify memory extraction, persistence and retrieval using synthetic facts. This creates a controlled starting point for multilingual retrieval experiments.

### 1. Reproducible source

- Mem0 upstream checkout: `01e71093f862b7a76d83384433f7be3a955da06e`.
- The upstream `evaluation` submodule points to `mem0ai/memory-benchmarks` at `4b61c5d31b9c668a12b4f5e78064248a02c82d2b`.
- The benchmark project lives separately from the upstream clone. Running multiple versions later will let us compare retrieval behavior against proposed changes without permanently modifying the base implementation.

A Git commit identifies the precise source version. Pinning it means an upstream change cannot silently alter our baseline halfway through the experiment.

### 2. Isolate Python dependencies

We created `.venv` with CPython 3.12.5. It contains its own Python packages and can be recreated independently of the laptop's other projects. We use the virtual environment's Python executable explicitly.

The first `uv venv` attempt failed because the default cache location was outside the writable sandbox. We set `UV_CACHE_DIR` to `.cache/uv` within this project and retried successfully. A cache is temporary installation material. Its location has no effect on model quality.

The Mem0 source is installed editable from the pinned checkout. The benchmark uses a minimal set of additional packages for Ollama, spaCy, FastEmbed and testing. The large collection of optional providers is unnecessary for our initial experiment.

Installed and checked 82 compatible packages. Key versions are `mem0ai 2.2.1` (the pinned source's package version), `qdrant-client 1.21.0`, `ollama 0.6.5`, `fastembed 0.10.0`, `spacy 3.8.21` and `en_core_web_sm 3.8.0`. The English spaCy model is deliberately installed to reproduce upstream's actual tokenizer behavior. Without it the SDK falls back to raw text, which would change the experiment.

### 3. Components and interfaces

| Component | Responsibility |
|---|---|
| Mem0 Python SDK | Orchestrates memory extraction, indexing, retrieval, filtering and scoring. |
| Ollama | Local HTTP inference server listening on `127.0.0.1:11434`. |
| BGE-M3 | Multilingual dense embeddings, served by Ollama. |
| Qwen2.5 1.5B | Small local extraction model for the setup check. Its extraction quality is an experimental variable, not ground truth. |
| Qdrant | Stores vectors, payloads and supported sparse keyword vectors on the local disk. |
| FastEmbed | Supplies Qdrant's BM25 sparse encoder. |
| spaCy English model | Current Mem0 preprocessing baseline, including its English-oriented lexical and entity processing. |
| SQLite | Persists Mem0's memory history and recent session messages. |

An embedding converts a string into a numeric vector so similar meanings can be retrieved by vector similarity. An LLM performs a different job during `add(infer=True)` by extracting facts from natural language before embedding them. The first benchmark stage will use `infer=False` to store known facts directly, then evaluate retrieval. This makes each gold memory ID known and avoids confounding retrieval with extraction mistakes.

Ollama's first status check inside the sandbox could not reach localhost. A subsequent check reached the existing service. Attempting to start another server logged a port-in-use error, so we reused the existing listener at `127.0.0.1:11434`. We did not restart it or replace installed models.

We downloaded and verified the official BGE-M3 embedding model (1.16 GB, model ID `790764642607`) and Qwen2.5 1.5B (986 MB, model ID `65ec06548149`). The local Ollama REST `/api/tags` endpoint confirmed both. The full model digests are recorded in the setup manifest to pin model versions for later runs.

### Embedding API check

We sent a batch of four synthetic sentences to Ollama's local embedding endpoint. The response had shape `(4, 1024)`: four vectors with 1,024 numerical features each. We normalized each vector and calculated its dot product with the English fact, which equals cosine similarity for unit vectors.

| Sentence | Similarity with English fact |
|---|---:|
| The train to Delhi leaves at 7 PM. | 1.0000 |
| दिल्ली की ट्रेन सात बजे रवाना होती है। | 0.8306 |
| Dilli ki train saat baje nikalti hai. | 0.6785 |
| The mango tree produces fruit in summer. | 0.3941 |

This is a single illustrative test. It confirms the embedding provider works across the three language presentations and demonstrates why a paired dataset is needed before drawing conclusions about retrieval quality.

### 4. Local-only configuration

The smoke test uses artificial facts, explicitly configures the local Ollama endpoint, places Qdrant and SQLite files in a run-specific folder, and sets `MEM0_TELEMETRY=false` before importing Mem0. The default SDK configuration can otherwise select OpenAI. Qdrant's embedded client runs inside Python, so a Docker daemon or separate vector database server is unnecessary for the initial setup.

### 5. Persistent memory smoke test

The `seed` stage added three synthetic memories under `maya-demo` with `infer=False`, plus a deliberately similar decoy memory under a separate user. Mem0 returned unique memory IDs. FastEmbed downloaded its public `Qdrant/bm25` resources the first time Qdrant indexed the stored text. Hugging Face reported that Windows could not create cache symlinks. It used the supported copy fallback, and the download and indexing completed successfully.

The `inspect` stage started a new Python process, reopened the same Qdrant and SQLite files, and found all three original memory IDs. The decoy did not appear in any of the four scoped queries. The SQLite history for the train memory contained an `ADD` event. This proves persistence through process exit and verifies the user filter for this specific test.

Mem0's `search(..., explain=True)` includes each retrieval signal's contribution. The first stored memory ranked first for all four queries:

| Query | Rank | Semantic score | BM25 score | Entity boost | Combined score |
|---|---:|---:|---:|---:|---:|
| English | 1 | 0.7839 | 0.3304 | 0 | 0.5572 |
| Devanagari Hindi | 1 | 0.6769 | 0.0000 | 0 | 0.6769 |
| Romanized Hindi | 1 | 0.5801 | 0.0446 | 0 | 0.3123 |
| Exact booking reference | 1 | 0.5603 | 0.0000 | 0 | 0.5603 |

The combined score follows the upstream normalization and adapts its divisor to available scoring signals. A raw score across two query types is therefore not directly a measure of better quality. The Hindi query retrieved an English memory by semantic similarity alone, as we expected for a cross-script request. This single cross-language example cannot isolate the English-specific preprocessing defect. Our main benchmark will include same-script memory/query pairs as well as cross-language pairs, matched distractors and stable relevance labels.

The raw path bypasses entity extraction, so zero entity boosts are expected here. Qdrant's local implementation also warned that most payload indexes have no effect in embedded mode. We will use it for local functional checks, and evaluate a server-mode Qdrant deployment later if production-equivalent index behavior is needed.

### 6. LLM extraction smoke test

For `infer=True`, we used a separate synthetic user and the conversation: "I am Tara. I collect blue postage stamps and keep them in a red album."

Qwen2.5 1.5B extracted one memory: "User's name is Tara and they collect blue postage stamps and keep them in a red album". The subsequent search for "What does Tara collect?" returned that same memory ID. Unlike the raw-write experiment, the search reported a positive entity contribution in addition to the semantic and lexical signals.

| Signal | Value |
|---|---:|
| Semantic similarity | 0.7052 |
| Normalized BM25 | 0.8712 |
| Entity boost | 0.5000 |
| Combined score | 0.8306 |

This is an end-to-end functional check of local fact extraction, indexing, entity linking and retrieval. The single successfully extracted example does not establish extraction accuracy across longer or multilingual conversations.

### Session outcome

All three smoke stages exited successfully. The local `runs/smoke-001` folder contains `seed.json`, `retrieval.json`, `extraction.json`, the Qdrant index and SQLite history database. The SDK source checkout remains unmodified. Model digests and package versions are recorded in `setup-manifest.json` and `requirements.lock.txt`.

Next milestone: construct paired English, Devanagari Hindi and Romanized Hindi memory/query fixtures with gold relevance labels; retain the verified local stack and measure retrieval quality independently of the fact extractor.

## Session 2 — Multilingual dataset and first benchmark

### 1. Matched design and hard negatives

The first dataset release contains **60 canonical scenarios** with three language presentations. The English, Hindi and Romanized Hindi versions express the same fact and ask the same question. Each has one gold memory and one explicitly irrelevant hard-negative memory. We use three independent corpus scopes, one per memory language, with the same 120 underlying records.

The scenarios are balanced across 20 personal preferences, 20 exact identifiers and 20 factual recall questions. We intentionally use similar competing records: Maya's breakfast beverage versus her evening beverage, booking codes differing by one character, current versus past library membership, and pet dog versus pet cat. This tests whether the retrieval system preserves important details instead of merely matching a name or topical similarity.

For every scenario we use the three query languages against each of the three corpora. That makes 60 × 3 × 3 = 540 evaluations, with 60 instances in every cell of the language-pair matrix. The dataset generator is deterministic and validates that all 60 case IDs, 120 memory texts per language, and 60 questions per language are unique. All content is synthetic. Template-based wording and the absence of independent bilingual annotation are stated limitations; we will strengthen those after the initial run.

### 2. Gold labels and controlled ingestion

Each case has a human-readable stable `gold_id` and `distractor_id`. Mem0 creates its own UUID when a record is written, so our runner records a mapping between dataset IDs and actual stored UUIDs. Retrieval is scored using those IDs rather than a language model's opinion about whether an answer is close enough. We use `infer=False` deliberately. It preserves the exact authored memory texts and eliminates changes introduced by fact extraction. Entity linking is bypassed by the raw path, so this initial experiment measures dense retrieval and lexical reranking rather than full entity-assisted extraction.

Each language gets its own user scope and all retrieved candidate IDs are validated against that scope. We create a dedicated run database and verify the persisted corpus record count. The runner also fingerprints the dataset and stores the model/configuration metadata. If an operation fails, a rerun reuses the verified records, skips recorded query IDs and resumes the unfinished cases.

### 3. Scoring and the comparison

- **Hit@1, Hit@5 and Hit@10** tell how often the gold memory appears in the first one, five or ten retrieval results. With a single labeled gold memory, these equal Recall@k.
- **MRR@10** gives each query a reciprocal-rank score: rank 1 earns 1, rank 2 earns 1/2, rank 10 earns 1/10, and anything outside the first ten earns 0. The mean across queries rewards retrieval near the top.
- **Keyword availability and positive-hit rate** distinguish a keyword provider running successfully from a query actually returning lexical matches.
- **Gold candidate coverage** records whether dense search and keyword search surfaced the correct record before ranking. A gold memory found by keyword search but absent from the dense shortlist is the failure described in Mem0 #5742.
- **Hard-negative top-one rate** measures how often the explicitly constructed confusing memory outranks the gold memory as the first hybrid result.
- **Median and 95th-percentile search latency** describe the tested end-to-end hybrid query cost on this laptop. These are observational metrics and are affected by machine load and caching.

The runner calls the genuine Mem0 `Memory.search(..., top_k=10, threshold=0.1, explain=True)` once per question and records the original dense and keyword candidate lists. We then re-score the same dense candidate list using upstream's `score_and_rank()` with empty BM25 and entity contributions. This paired dense-only ablation holds the embedding, user scope, candidates, query and semantic threshold constant. It avoids counting a second model request and isolates the effect of hybrid scoring within the current semantic-candidate architecture.

### 4. First full benchmark

Baseline execution completed successfully. All 360 memories were indexed, all 540 query records were written, and a separate verification confirmed the expected unique case IDs, dataset fingerprint and gold ranks. The cached BM25 resources were used in offline mode. Upstream Mem0 remains unmodified.

| Overall metric | Dense only | Mem0 hybrid |
|---|---:|---:|
| Hit@1 | 77.2% (417/540) | 76.9% (415/540) |
| Hit@5 | 97.6% | 97.4% |
| Hit@10 | 99.6% | 99.8% |
| MRR@10 | 0.8599 | 0.8570 |

The hybrid ranking changed five correct first-ranked dense results into misses and corrected three previously incorrect first-ranked results. All 540 gold memories were present in the internal dense candidate pool. We therefore did not reproduce a keyword-only candidate miss in this dataset, even though the code-level issue is real. A harder candidate-recall experiment is needed for #5742.

### 5. Finding: the Hindi lexical regression

The overall top-one result suggests a slight difference, but matched language slices reveal a specific failure. Hindi stored memories queried in Devanagari scored 59/60 at rank 1 with dense only and 55/60 with hybrid ranking (−6.7 percentage points). For the Hindi preference slice, dense retrieved 20/20 at rank one and hybrid retrieved 16/20.

The keyword provider was available for every query. For Hindi-on-Hindi, only 12/60 queries returned positive keyword hits and only 8/60 found their gold memory in the keyword pool. Both English-on-English and Romanized-on-Romanized had 60/60 gold keyword candidate hits. It is important that these are candidate hits, not keyword top-one accuracy.

To diagnose rather than speculate, we called upstream's actual `lemmatize_for_bm25` on a recorded Hindi regression. The query `माया दोपहर के खाने में आम तौर पर क्या खाते हैं?` became `आम पर`; the correct memory `दोपहर के खाने में माया की पसंद राजमा चावल है।` became an empty string. An unrelated commute memory `काम पर जाने के लिए माया की पसंद मेट्रो है।` became `पर` and was promoted by a normalized BM25 score of 0.9889. Its dense semantic score was 0.6254, below the correct food memory's 0.8056, yet its combined score was 0.8071 against the correct memory's 0.4028. The gold rank fell from first to sixth.

Four top-one losses in the same-script Hindi slice follow the same lunch-template failure. An additional Hindi exact identifier example lost `TR-4101A` from both the query and target during lexical preprocessing. The diagnostic script records the observed original strings, upstream preprocessing results and score breakdowns. This is evidence of the hypothesized language-specific degradation on this dataset, not proof of a general population performance regression. The four template variants are correlated, and the sample is synthetic.

### 6. Reporting and next milestone

The [baseline report](BASELINE_REPORT.md) summarizes the results, failure evidence, reproducibility details and limitations. The run directory stores the detailed per-case retrieval records, grouped metrics, diagnostic evidence, plot and exact dataset digest. We have a meaningful target for the next experiment: compare the proposed multilingual preprocessing fix against the unchanged baseline, focusing on gold keyword candidate recovery, Hindi ranking preservation and English regression checks. Held-out scenarios and a separate shortlist-stress experiment will validate improvements beyond this initial template set.

## Session 3 — Multilingual preprocessing experiment

### 1. Isolating the change

The upstream English lemmatizer removes tokens whose lemmas fail Python's
`isalnum()` check. Many Hindi words contain Unicode combining marks, so an
apparently normal word may fail this check. For the first candidate, we detect
non-Latin alphabetic characters with Python's Unicode character database and
pass the original text through NFC normalization and lowercase conversion.
Latin-script text delegates directly to the unchanged upstream implementation.
This preserves accented Latin words and the existing English and Romanized
Hindi processing path.

The actual Qdrant/fastembed sparse encoder still performs its own tokenization
and English stemming. Its regular expression also splits combining marks.
This experiment therefore tests the benefit of stopping the earlier destructive
preprocessing stage. A fully Unicode-aware sparse tokenizer would require
additional evaluation.

We apply the variant at both Mem0's indexing and query call sites and create a
separate Qdrant collection in a new run directory. Rebuilding the sparse index
is necessary because changing only the query would compare newly processed
text with previously indexed terms. The original dataset, models, SDK revision,
semantic threshold and scoring formula are otherwise identical. A source hash
records which candidate was evaluated.

Before running the comparison, we checked all 540 dataset strings (memory,
hard negative and query in each language). All 360 English and Romanized
Hindi strings produced exactly the original preprocessing output, and all 180
Hindi strings were preserved in their normalized form.

### 2. Paired benchmark results

The separate index contained all 360 memories and the run completed all 540
unique retrieval cases. The manifest comparison confirmed identical dataset
fingerprint, models, SDK revision, corpus size and retrieval parameters. Every
dense-only gold rank matched its baseline counterpart.

| Hybrid metric | Original | Candidate |
|---|---:|---:|
| Overall Hit@1 | 415/540 (76.9%) | 419/540 (77.6%) |
| Overall Hit@5 | 526/540 (97.4%) | 529/540 (98.0%) |
| Overall Hit@10 | 539/540 (99.8%) | 539/540 (99.8%) |
| Overall MRR@10 | 0.8570 | 0.8631 |
| Hindi → Hindi Hit@1 | 55/60 (91.7%) | 59/60 (98.3%) |
| Hindi → Hindi MRR@10 | 0.9363 | 0.9917 |
| Hindi → Hindi gold keyword hits | 8/60 (13.3%) | 60/60 (100%) |
| English → English Hit@1 | 54/60 (90.0%) | 54/60 (90.0%) |

Four baseline misses became top-one hits, and zero previous top-one hits were
lost. All four gains are variants of the Hindi lunch-preference scenario. In
the original illustrative failure, the correct lunch memory moved from sixth
place to first, while the train identifier gained keyword coverage and retained
its first-place rank. All other language pairs kept the same top-one counts.
Dense-only performance stayed at 417/540 top-one hits. This isolates the
observed improvement to the lexical path.

### 3. Interpretation

Preserving non-Latin input is a promising small change for the reproduced
Hindi failure. The top-one improvement is modest overall because the original
problem was concentrated in one language pair. The dataset is synthetic and
the four recovered cases share a template. Generalization to other scripts,
authentic user phrasing, production Qdrant and a fully Unicode-aware tokenizer
remains to be evaluated. Existing indexes would also require reprocessing to
benefit from the change. These are the measured results of a local experiment
against the pinned SDK.

Reproduction commands are in the README. The actual paired changes and ranks
are available in `runs/preprocessing-001/comparison.json`,
`metrics.json` and `results.jsonl`. The SDK source is still unmodified.

### 4. Publication and upstream contribution

The public repository includes the authored synthetic dataset, source scripts,
dependency snapshot, run manifests, complete per-query results, grouped
metrics, diagnostics, and this journal. The generated databases, environment,
model cache and raw logs are excluded. Before publication, we noticed Git's
newline conversion would alter the byte-level fingerprints used in the run
manifests. We preserved the original dataset bytes, fixed the dataset
generator's newline convention, and verified both the committed dataset and
preprocessor against their recorded SHA-256 hashes.

The existing [upstream issue #4884](https://github.com/mem0ai/mem0/issues/4884)
remains open and unaccepted as of this check. A related active
[PR #6317](https://github.com/mem0ai/mem0/pull/6317) addresses Han and mixed-script
tokenization, while our measured examples focus on Hindi. We prepared a concise
reproduction and the paired evidence for discussion with the maintainers.
Mem0's contribution process requires an accepted linked issue and a signed
CLA for a code PR. The experiment is available for review in the standalone
benchmark repository.
