# Dataset v1 — matched multilingual retrieval

This synthetic dataset has three independently indexed corpora with semantically corresponding memory records in English (`en`), Devanagari Hindi (`hi`), and Romanized Hindi (`roman`). Each corpus has 120 records: 60 target memories and 60 hard negatives. We ask all 60 questions in all three query languages against each of the three corpora, yielding 540 paired evaluations per retrieval configuration.

| Category | Scenarios | Description |
|---|---:|---|
| Preferences | 20 | Personal preference questions distinguished by breakfast/evening, work/weekend, lunch/dinner and related contexts. |
| Identifiers | 20 | Train booking, support ticket, parcel and meeting codes. Hard-negative IDs differ by one character. |
| Facts | 20 | Current versus previous library membership, lab day, project deadline and pet name. |

Every scenario has stable target and distractor IDs, corresponding memory texts, an equivalent question in each language, and an answer field. All entities and situations are synthetic examples. The exact relevance label is the target record ID. Distractors are valid fictional memories but irrelevant to the particular question. A matching name may therefore make a distractor tempting without making it correct.

## Example

**Target, `preference-drink-01-gold`:** Maya prefers masala tea at breakfast.

**Hard negative, `preference-drink-01-negative`:** Maya prefers lemonade in the evening.

| Query language | Question |
|---|---|
| English | What does Maya like to drink at breakfast? |
| Hindi | नाश्ते में माया क्या पीना पसंद करते हैं? |
| Romanized Hindi | Nashte mein Maya kya peena pasand karte hain? |

## Generation and limitations

`scripts/build_dataset.py` contains the authored parallel templates and values. The JSON is generated deterministically, checked for unique case IDs and distinct corpus texts and queries, and validated for expected answers in the gold records. Templates deliberately control meaning and distractor construction while varying context and identifiers.

This first release has a limited set of templates, synthetic text, a single Romanization convention per scenario and no independent bilingual annotation. Its numbers characterize this controlled dataset. Natural conversation, spelling variation, multiple languages within a single query, genuine memory updates, and noisy human transcripts require separate evaluation. Because only one relevant record is defined per question, Hit@k is also Recall@k on this dataset.

## Reproduction

From the project root:

```powershell
.\.venv\Scripts\python.exe scripts/build_dataset.py
```

The benchmark fingerprints `scenarios.json` and refuses to resume a run with a changed dataset or configuration. Keep old runs when changing the dataset so comparisons remain reproducible.
