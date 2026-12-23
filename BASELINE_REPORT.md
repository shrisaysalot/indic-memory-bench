# IndicMemoryBench — first baseline results

## Setup and sample

Mem0 OSS commit `01e71093f862b7a76d83384433f7be3a955da06e`, embedded Qdrant, local Ollama BGE-M3 embeddings, upstream spaCy and Qdrant BM25 preprocessing. All 360 synthetic records were inserted through `Memory.add(infer=False)`. Each language corpus contains 120 records, and each of the nine memory/query language pairs contains exactly 60 cases. We used `top_k=10`, the upstream default semantic threshold `0.1`, and the same captured semantic candidates for the dense ablation and hybrid ranking. The SDK checkout remained unmodified.

Dataset SHA-256: `e451d016ff247aeb074a87ba600747e01807aaa81c6eb9cdfe700986e1ae6b58`.

## Overall results (540 queries)

| Metric | Dense only | Mem0 hybrid |
|---|---:|---:|
| Hit@1 | 417/540 (77.2%) | 415/540 (76.9%) |
| Hit@5 | 527/540 (97.6%) | 526/540 (97.4%) |
| Hit@10 | 538/540 (99.6%) | 539/540 (99.8%) |
| MRR@10 | 0.8599 | 0.8570 |

Hybrid ranking gained three top-one successes and lost five relative to dense ranking. The average difference was −0.37 percentage points and conceals larger changes in the language slices. Its median observed search latency was 168.8 ms and p95 was 224.6 ms for this run, including query embedding, search and ranking.

![Language-pair metrics](results/baseline-001/language_matrix.png)

## Hindi memory and Hindi query

| Metric | Dense only | Mem0 hybrid |
|---|---:|---:|
| Hit@1 | 59/60 (98.3%) | 55/60 (91.7%) |
| Preferences Hit@1 | 20/20 (100%) | 16/20 (80%) |

The keyword path was available in all queries, yet positive keyword hits appeared in only 12/60 same-script Hindi queries and the gold memory appeared among those hits for just 8/60 (13.3%). For both English/English and Romanized/Romanized, the gold keyword candidate rate was 60/60 (100%). Keyword candidate coverage uses Mem0's internal shortlist and is distinct from top-one accuracy.

### Observed ranking failure

For `preference-lunch-01|hi|hi`:

| Input | Original text | Upstream `lemmatize_for_bm25` output |
|---|---|---|
| Query | माया दोपहर के खाने में आम तौर पर क्या खाते हैं? | `आम पर` |
| Correct memory | दोपहर के खाने में माया की पसंद राजमा चावल है। | Empty string |
| Unrelated first-ranked memory | काम पर जाने के लिए माया की पसंद मेट्रो है। | `पर` |

The dense scorer placed the lunch memory first. It had a semantic score of 0.8056. The commute memory's semantic score was 0.6254, but a normalized BM25 score of 0.9889 raised its combined score to 0.8071. The correct lunch memory's combined score was 0.4028 and it dropped to rank 6. Three other variants of the same lunch template exhibited the same top-one regression.

In the Hindi train booking example `identifier-train-01|hi|hi`, the identifier `TR-4101A` vanished from the query and correct memory's lexical preprocessing. They retained only `कब` and `7`, respectively. Dense retrieval still located the record, but the keyword matcher missed it. This is directly relevant to [Mem0 issue #4884](https://github.com/mem0ai/mem0/issues/4884).

## What the first experiment establishes

The same baseline behaves differently across matched language pairs, and the Hindi lexical preprocessing can cause identifiable ranking regressions. All gold memories were present in their dense candidate pool, including the low-ranked cases. The separate candidate-union defect [#5742](https://github.com/mem0ai/mem0/issues/5742) therefore needs a harder candidate-recall stress test. The [subsequent preprocessing experiment](README.md#main-finding) evaluates the Hindi failure.

This is a controlled synthetic sample: four Hindi ranking losses share the same lunch template, the translations have no independent human annotation, and `infer=False` isolates retrieval without entity-link creation. The numbers do not estimate population-wide Hindi performance or demonstrate statistical significance. The next comparison should preserve the same dataset and model, evaluate the multilingual preprocessing PR, and add varied held-out templates without retuning on these results.

## Reproducible evidence

- [Dataset and gold labels](dataset/scenarios.json)
- [Dataset card](dataset/README.md)
- [Run manifest](results/baseline-001/run-manifest.json)
- [Per-query result records](results/baseline-001/results.jsonl)
- [All grouped metrics](results/baseline-001/metrics.json)
- [Lexical failure diagnostics](results/baseline-001/lexical-diagnostics.json)
- [Engineering journal](ENGINEERING_JOURNAL.md)

All 540 expected case IDs, the dataset fingerprint, every recorded gold rank and all nine balanced language cells were verified independently after completion.
