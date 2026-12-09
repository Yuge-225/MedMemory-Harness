# Redesign Plan: Real-Time Scribe with Agent Memory

Status: M1–M3 implemented offline (S0-post, S0, S1, S2, S3 in `app/scribe/`; tests in `tests/test_scribe_*.py`). M0 ran on an RTX 4090 on 2026-12-09: gpt-oss-20b loads, all smoke checks pass, and one PriMock57 visit replays with all five strategies (see `docs/M0_GPU_SMOKE_TEST.md`). M4 code is implemented offline (dataset adapters, correction augmentation, judge, metrics; see `docs/M4_EVALUATION.md`); the GPU replay and judge runs have not run yet, so no quality measurement exists. M5, the web Playground, is implemented (`docs/PLAYGROUND.md`).

## 1. Why the redesign

The November 30 PriMock57 study ran one note generation after the whole visit. In that workflow a visit (~5k tokens) fits in the model window, so context policies saved only 5–10% of tokens and 30–45 ms of TTFT, while ~90% of latency was decode. Code review also found:

- `app/context/facts.py` extracts only dose and duration by regex. Every other utterance falls back to `observation:<segment_id>` with raw text, and matched utterances keep only the value (the symptom name is lost).
- All durations share one key (`symptom_duration`), so different symptoms overwrite or conflict with each other. A conflicting record is not rendered by `correction_aware_structured`, which silently drops that utterance from context.
- `token_sliding_window`, `append_only_structured`, `rolling_window` and `rolling_summary` are duplicates of full transcript or discard most of the visit.
- `CLINICAL_NOTE_SCHEMA` caps `evidence_map` at four claims, so the audit sees at most four sentences.
- Prefix-reuse numbers come from replay rounds in which the model was never called.

The redesign moves to a workflow where memory management changes what the user experiences: a note draft that is updated **during** the visit.

## 2. Research question

> In real-time clinical documentation, how do a fixed memory pipeline (Mem0-style) and a self-editing agent (MemGPT/Letta-style) compare with full regeneration and a rolling draft on factual accuracy, correction handling, per-update latency and serving capacity per GPU?

## 3. Decisions

| Topic | Decision |
|---|---|
| Note model | `openai/gpt-oss-20b` on one RunPod RTX 4090 via vLLM, the same model for every call and strategy |
| Small-model reference | Keep the Qwen2.5-7B results as a reference point only |
| Judge model | `gpt-oss-120b` on a temporary 80 GB GPU, used only for evaluation |
| Datasets | ACI-Bench (main quality benchmark) and PriMock57 (real timestamps), plus correction-augmented copies of both |
| Live audio | Out of scope for v1. Dataset replay simulates real time with the same engine |
| v1 scope | Four strategies, dataset evaluation, and a simple web Playground |
| Language | English (both datasets are English) |

## 4. Engine workflow

Steps 1, 2, 6, 7 and 8 are shared. Steps 3–5 are the strategy.

```
1 Observe    new segments appended to the immutable Episodic Log
2 Trigger    decide whether to update now (shared rule, section 5)
3 Memory     strategy-specific memory write
4 Context    strategy-specific context build under budget
5 Note       strategy-specific note update (whole note or affected sections)
6 Verify     every sentence cites segment IDs; check support; repair once
7 Commit     store draft version, diff, and per-call trace
8 Finalize   after the last segment: final update and verification
```

**Draft** means the SOAP note as returned by the latest model call(s) and stored by the engine. The model keeps no state between calls.

## 5. Trigger rule (shared by all strategies)

No vendor publishes a fixed update interval. The rule combines three public patterns: debounce on pause (LangMem), a maximum interval, and on-demand refresh (Zoom catch-up).

- Pause trigger: speech gap of at least 2 s and at least 3 new segments
- Interval trigger: 30 s since the last update
- Explicit trigger: end of visit (and a manual refresh button in the UI)

These are starting values. Constraint: p95 tick latency must stay below the update interval. The interval will be swept (15/30/60 s) to trace staleness against GPU cost.

ACI-Bench has no timestamps; replay assigns them from word count at 2.5 words/s plus a turn gap.

Observed in M1 on PriMock57 `day1_consultation09` (9 min, 106 segments): turns overlap, so 2 s pauses are rare and most updates come from the 30 s interval (20 updates per visit).

## 6. Strategies

| | Memory write | Context | Note output | Model calls per tick |
|---|---|---|---|---|
| **S0-post** (industry baseline) | none | full transcript, once at the end | whole note | 0 during the visit, 1 at the end |
| **S0 Full Re-generate** | none | full transcript so far | whole note | 1, input grows |
| **S1 Rolling Draft** | the draft is the memory | previous draft + new segments | whole note | 1, input roughly flat |
| **S2 Fact Pipeline** (Mem0-style) | one call extracts candidates and chooses ADD/UPDATE/NEGATE/NOOP; code applies the ops | fact state + recent segments + affected sections | affected sections only | 2 |
| **S3 Self-editing Agent** (MemGPT-style) | the model calls fact tools itself | the model decides whether to search the transcript | the model rewrites sections through a tool | 1–N, capped at 6 steps |

S3 tools: `fact_add`, `fact_update`, `fact_negate`, `transcript_search(query)`, `note_rewrite_section(section, sentences)`, `done()`.

Prompt layout for all strategies: fixed instructions and schema first, append-only transcript next, changing state (facts, draft) last, then the per-tick task. This keeps the prefix cacheable.

## 7. Data model

**Segment** (unchanged): `segment_id, start, end, speaker_role, text`.

**Fact**

```json
{
  "fact_id": "f_0007",
  "entity_type": "symptom",
  "entity": "dysuria",
  "attribute": "duration",
  "value": "1 week",
  "polarity": "present",
  "status": "active",
  "evidence": ["s9"],
  "version": 2,
  "supersedes": "f_0002",
  "updated_at_s": 84.2
}
```

- `entity_type`: symptom, medication, allergy, past_history, family_history, social_history, vital_sign, exam_finding, test_result, diagnosis, plan_item
- `polarity`: present, denied, uncertain
- `status`: active, superseded
- Key = `entity_type + entity + attribute`, so different symptoms never collide
- Entity type maps to SOAP section (symptom, history and allergy → S; vitals, exam and tests → O; diagnosis → A; plan_item and medication changes → P), which defines the sections to rewrite

**Note draft**: four sections, each a list of sentences `{text, citations[]}`. No cap on citations.

**Tick trace**: trigger reason, strategy, model calls (input, cached-prefix, reasoning and output tokens; TTFT to first token and to first content token; end-to-end time), memory ops, sections changed, verification results.

## 8. gpt-oss specifics

- Reasoning effort `low` for all calls. Reasoning tokens are counted separately.
- Two first-token times: first token of any channel, and first token of final content.
- Before strategy work, a smoke test must confirm on the 4090: streaming, schema-valid SOAP JSON, tool-call parsing, and the KV-cache capacity printed at vLLM startup.

## 9. Budget

The budget is derived from service targets, not from the model window:

- Resident KV per session = KV capacity / target concurrent sessions per GPU
- New-prefill tokens per tick bounded by the per-tick latency target

Experiments sweep the budget and report each point with its implied sessions per GPU.

## 10. Evaluation

| Layer | Metrics |
|---|---|
| Memory (S2, S3) | fact extraction F1, correction accuracy, staleness (utterance end to appearance in draft) |
| Note | fact recall, contradiction rate, unsupported-claim rate (gpt-oss-120b judge on atomic facts from reference notes); ACI-Bench official metrics |
| System | per-tick p50/p95, note-ready latency (last segment end to final note), prefill/decode/reasoning tokens per visit, prefix-cache hit rate, KV per session, sessions per GPU, cost per visit |
| Agent (S3) | tool-call failure rate, steps per tick |

Judge calibration: 30–50 manually labelled facts, report agreement (Cohen's kappa).

Correction augmentation: insert a scripted patient correction after a fact-bearing utterance ("Sorry, I said three days, it's actually a week"). The ground-truth final value is known, so correction accuracy is computed automatically.

ACI-Bench: use train/valid for prompt and threshold tuning, test1–3 for reporting. Verify the dataset license in its repository before redistributing derived files.

## 11. Code layout

New code lives in `app/scribe/`:

```
app/scribe/
  engine.py        tick loop, trigger, verify, commit, finalize
  trigger.py
  episodic.py      append-only segment log + search
  facts.py         Fact model, ops, section mapping
  note.py          sentence-level note draft, diff
  llm.py           gpt-oss client (streaming, schema, tools, timing)
  verify.py
  strategies/
    base.py  s0_full.py  s1_rolling_draft.py  s2_fact_pipeline.py  s3_agent.py
app/datasets/      cases.py, aci_bench.py, primock57.py, corrections.py
app/eval/          judge.py, metrics.py
app/playground.py  read-only API + app/static/playground.*
scripts/           run_replay.py, prepare_eval_data.py, run_eval.py, judge_calibration.py, run_playground.py
```

Reused: transcript schema, vLLM streaming and timing code, trace recorder, PriMock57 adapter.
Moved to `research/legacy/` once the new path works: concurrency and systems experiment runners, GPU telemetry, adaptive policy, old memory strategies. Nothing is deleted.

## 12. Milestones

| | Deliverable | Done when |
|---|---|---|
| M0 | gpt-oss-20b smoke test on the 4090 | streaming, schema output and tool calls work; KV capacity recorded |
| M1 | engine core, trigger, replay, trace, S0-post and S0 | offline tests with a fake LLM pass; one PriMock57 case runs end to end |
| M2 | S1 and S2 | the correction example resolves correctly in S2 |
| M3 | S3 | tool loop runs with the step cap; failures are recorded |
| M4 | ACI-Bench adapter, correction augmentation, judge, metrics | one test split scored for all strategies |
| M5 | web Playground | pick a case, replay strategies side by side, inspect facts and citations |
| M6 | full runs and report | all metrics for ACI-Bench test and PriMock57 |
| Later | live audio, user study, cross-visit memory | |

## 13. Risks

- vLLM support for gpt-oss structured output and tool parsing may require the Responses API or a specific vLLM version.
- A 20B MoE model may still be unreliable in multi-step tool use; this is measured, not assumed away.
- The judge is a model; calibration against manual labels is required before reporting.
