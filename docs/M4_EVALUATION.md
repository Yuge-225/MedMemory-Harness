# M4: Dataset Evaluation Runbook

M4 scores the five strategies on ACI-Bench test1 and its correction-augmented copy. It has three steps:

| Step | Runs on | What it produces |
|---|---|---|
| 1. Prepare case sets | Mac | `data/eval/<set>/` (gitignored) |
| 2. Replay | RTX 4090 pod, gpt-oss-20b | `results/scribe/<run_id>/` |
| 3. Judge | 80 GB pod, gpt-oss-120b | `results/eval/<eval_id>/report.md` |

Steps 2 and 3 need different GPUs. gpt-oss-120b (about 65 GB of MXFP4 weights) does not fit in 24 GB.

### Final M4 runs (v3, decided 2026-12-10)

All strategies use `max_tokens` 8192 (the replay default), so no strategy fails for lack of output budget. The runs are independent and can use separate pods in parallel:

| Pod | Job | Visits | Estimate |
|---|---|---|---|
| 4090-A | main replay: all five strategies, 8 workers; then the one-worker latency run | 285 + 25 | about 1.2 h |
| 4090-B | S3 step sweep: `--s3-max-steps` 4, 8, 12, 16 (6 comes from 4090-A), each a separate run with `--label s3_steps_<n>` | 4 × 57 | about 2 h |
| A100 | judge 4090-A's run as soon as it finishes, then the sweep runs | | about 2.5 h |

Latency is compared only within one pod: strategies within 4090-A, step caps within 4090-B. Quality scores do not depend on the pod.

What actually ran (RTX 4090s were out of stock): the main replay and latency run on an **RTX A6000** (48 GB, $0.70/h), the step sweep on an RTX 4090, the judge on an A100 SXM. Step cap 6 therefore comes from the A6000 run; its latency is not compared with the other caps. Results are in section 5.

## What is measured

| Metric | Cases | How |
|---|---|---|
| Fact recall | original | The judge splits the reference note into atomic facts (cached per case). Pass 1 labels each fact as supported, contradicted or missing and must cite the note sentence IDs (S1, S2, …) behind a supported or contradicted label; a label without a valid citation becomes missing. Pass 2 shows the judge one fact with only its cited sentences and re-labels it; that label counts. Paraphrases still match, because the judge decides meaning and code only checks that the cited sentences exist. Recall = supported / judged |
| Fact contradiction | original | contradicted / judged |
| Unsupported-claim rate | all | Each note sentence is labelled against the transcript: supported, unsupported or contradicted |
| Transcript contradiction | all | contradicted sentences / judged sentences (a later correction wins) |
| ROUGE-1/2/L | original | Pure-Python F1 against the reference note. Lexical only; reported because ACI-Bench reports it |
| Correction accuracy | `_corr` | The judge decides whether the note keeps the corrected value, the original, both, or neither. A string check is stored next to it |
| System | all | note-ready latency, tick p95, draft lag, kept-up ratio, LLM calls, prompt/completion/reasoning tokens (from the replay) |

The judge never sees the strategy name. Labels the judge omits or gets wrong count as unjudged and are excluded; the report counts visits with judge errors.

**Real-time metrics** (`scripts/realtime_metrics.py`, no LLM): computed from the stored drafts, summaries and fact snapshots of each replayed visit.

| Metric | How |
|---|---|
| Draft lag | Seconds from the end of a segment until a draft that contains it is ready (p50 per visit) |
| Sentence churn | Share of a draft's sentences that the next draft does not keep word for word, averaged over updates |
| Dropped segments | Transcript segments some draft cited that the final note no longer cites. A correction can drop one on purpose, so it is reported on original visits |
| Citation accuracy | Every strategy cites transcript segments (S2 and S3 through fact IDs, resolved with the fact store). A citation with the right line number but the other speaker's prefix (`d058` for `p058`) is counted as wrong-speaker; one that points to nothing is unresolved |
| Superseded facts | S2/S3 only: facts replaced by a later value and kept in the store as history |

Not in M4: BERTScore, BLEURT and MEDCON (MEDCON needs a UMLS licence), and fact-extraction F1 for S2/S3 (there are no gold facts). Correction accuracy is the memory-layer metric.

### Correction augmentation

`app/datasets/corrections.py` inserts one scripted patient self-correction per visit:

1. Pick a patient duration in the first 70% of the visit, such as "for about three days". These are skipped:
   - ages
   - frequencies ("three times a week")
   - range ends ("two or three days")
   - vague amounts ("a few days", "a week")
   - patient questions
2. Insert "Sorry, I misspoke earlier. Where I said three days, it's actually six days." at least 45 s later. With the 30 s interval trigger, a draft has already used the original value by then.
3. Later restatements are rewritten to the new value; earlier mentions stay. Visits with no usable duration are skipped.

| Set | Original | Correction copies |
|---|---|---|
| ACI-Bench test1 | 40 | 17 |
| ACI-Bench test2 | 40 | 25 |
| ACI-Bench test3 | 40 | 15 |
| ACI-Bench train / valid | 67 / 20 | 28 / 8 |
| PriMock57 | 57 | 44 |

The reference note of a correction copy still has the original value. Correction copies are therefore scored on correction accuracy and transcript support only.

## 1. Prepare case sets (Mac)

```bash
git clone https://github.com/wyim/aci-bench.git /tmp/aci-bench   # CC BY 4.0
python3 scripts/prepare_eval_data.py \
  --aci-repo /tmp/aci-bench --aci-splits train,valid,test1,test2,test3 \
  --primock-transcripts <prepared PriMock57>/transcripts --primock-notes <primock57 repo>/notes \
  --corrections --output data/eval
```

ACI-Bench has no timestamps. The adapter estimates them at 2.5 words/s plus a 0.4 s gap between turns; a typical test1 visit lasts about 7 minutes and has about 44 turns.

## 2. Replay on the RTX 4090

Start the pod as in `docs/M0_GPU_SMOKE_TEST.md` (with `--enable-prompt-tokens-details`). Then run two replays.

**Quality run.** All visits run with 8 concurrent visits. Per-tick latency then includes GPU queueing, so do not report latency from this run.

```bash
set -a; . ./.env; set +a
POD=https://<pod-id>-8000.proxy.runpod.net/v1
python3 scripts/run_replay.py --llm openai --base-url $POD \
  --strategies s0_post,s0_full,s1_rolling,s2_facts,s3_agent --workers 8 \
  data/eval/aci_test1/transcripts/*.json data/eval/aci_test1_corr/transcripts/*.json
```

**Latency run.** One visit at a time, on a fixed subset:

```bash
python3 scripts/run_replay.py --llm openai --base-url $POD \
  --strategies s0_post,s0_full,s1_rolling,s2_facts,s3_agent --workers 1 \
  $(ls data/eval/aci_test1/transcripts/*.json | head -5)
```

**S3 step sweep.** One run per step cap; the final update always gets 4 extra steps:

```bash
for n in 4 8 12 16; do
  python3 scripts/run_replay.py --llm openai --base-url $POD_B --strategies s3_agent \
    --s3-max-steps $n --label s3_steps_$n --workers 8 \
    data/eval/aci_test1/transcripts/*.json data/eval/aci_test1_corr/transcripts/*.json
done
```

If a run is interrupted, continue it with `--resume results/scribe/<run_id>`; finished visits are skipped.

Estimate: 57 cases × 5 strategies = 285 visits. In M0 one visit took 4 s (S0-post) to about 90 s (S3) when run alone. With 8 workers the quality run should take about 1–1.5 h and the latency run about 25 min. At $0.90/h that is roughly $2.

## 3. Judge on an 80 GB GPU

Pod settings:
- 1 × A100 80 GB ($2.19/h), or H100 80 GB ($4.39/h) if the A100 cannot load the model
- image `vllm/vllm-openai:v0.34.0`
- container disk **at least 100 GB**

Start command:

```
--host 0.0.0.0 --port 8000 --model openai/gpt-oss-120b --served-model-name openai/gpt-oss-120b --reasoning-parser openai_gptoss --max-model-len 32768 --gpu-memory-utilization 0.92 --api-key <key>
```

Put the same key in `.env` as `MEDMEMORY_JUDGE_API_KEY`. The A100 path (Marlin MXFP4 on Ampere) is unverified: check the pod log for the MoE backend line and the KV cache size, as in M0.

```bash
set -a; . ./.env; set +a
python3 scripts/run_eval.py \
  --cases data/eval/aci_test1 data/eval/aci_test1_corr \
  --runs results/scribe/<quality run_id> \
  --judge openai --judge-base-url https://<judge-pod>-8000.proxy.runpod.net/v1 --workers 8
```

Estimate: about 1,000 judge calls (fact extraction once per case, then recall and support batches of 25 items). That is roughly 30–60 min plus 10–15 min to download and load the weights, about $3 on an A100.

Try the pipeline first without a GPU, using `--judge fake` (its labels mean nothing), and `--limit 10` against the real judge.

## 4. Calibrate the judge

```bash
python3 scripts/judge_calibration.py export results/eval/<eval_id> --n 40 --out judge_labels.csv
python3 scripts/judge_calibration.py packets results/eval/<eval_id> judge_labels.csv --out packets.txt
# fill human_label for each row from packets.txt (recall: numbered note; support: transcript)
python3 scripts/judge_calibration.py kappa results/eval/<eval_id> judge_labels.csv
```

The export is blind: it holds the item and the allowed labels, but not the judge's label. Report agreement and Cohen's kappa next to the quality metrics. If kappa is below about 0.6, change the judge prompts before trusting the numbers.

Decision for this project (2026-12-09): the second rater is a different LLM (Claude), not a human. Report the result as agreement between two LLM judges, never as human calibration. Two models can share the same errors (clinical abbreviations, patient report vs. doctor inference), so this checks the consistency of the judge, not its correctness. Human labels remain a possible later addition.

### First calibration result (2026-12-09, eval `20261209T180810Z`)

40 items (seed 7), labelled blind by Claude from the note or transcript only. Labels: `results/calibration/labels_claude.csv`.

| kind | n | agreement | Cohen's kappa |
|---|---|---|---|
| support | 20 | 100% | 1.00 |
| recall | 20 | 70% | 0.10 |

Five of the six recall disagreements go the same way: the judge says `supported` where the note does not contain the fact (3 cases) or states it with the wrong drug (1), or is lenient (1). The sixth is the reverse. A spot check of 10 more S2 facts that were judged `supported` while their section of the note was empty found about 6 to 7 false positives; the judge's `reason` repeats the fact instead of quoting the note. This inflates recall most for short, list-like notes (S2, S3), so **the first recall numbers are not reliable**. Fix (v3): the grounded two-pass recall judge described under "What is measured".

### Second calibration (2026-12-10, v3 eval `20261210T174815Z`)

60 new items (seed 11, 30 recall + 30 support), exported blind and labelled by Claude from `packets.txt` before any judge label was looked at. Labels: `results/calibration/v3_labels_claude.csv`. This is agreement between two LLM judges, not human calibration.

| kind | n | agreement | Cohen's kappa |
|---|---|---|---|
| recall | 30 | 93% | **0.82** |
| support | 30 | 97% | – (all 30 second-rater labels are `supported`, so kappa is undefined) |

Recall kappa rose from 0.10 to 0.82, above the 0.6 target. The three disagreements:
- two recall facts the judge called `missing` that the second rater called `supported`: a fact stated less specifically in the note (ankle injury landing awkwardly at basketball, without "right" or "layup"), and "patient has diabetes" where the note says "diabetic foot ulcer" and gives the A1c;
- one support sentence the judge called `unsupported` because it read the line as the doctor's; the transcript gives it to the patient.

The remaining judge errors now lean strict, so v3 recall is, if anything, slightly underestimated. v1 recall is not comparable with v3.


## 5. Results (v3, 2026-12-10)

Runs (all under `results/`, gitignored):

| What | Replay run | Eval |
|---|---|---|
| Main, 5 strategies, 57 visits, 8 workers (A6000) | `scribe/20261210T161958Z` | `eval/20261210T174815Z` |
| Latency, 5 cases, 1 worker (A6000) | `scribe/20261210T172704Z` | – |
| S3 max steps 4 / 8 / 12 / 16 (4090) | `20261210T162416Z` / `163756Z` / `165330Z` / `171033Z` | `20261210T185059Z` / `190411Z` / `191651Z` / `192922Z` |
| Real-time metrics | `realtime/20261210T161958Z` | |
| Comparisons and figure | `analysis/m4/` (`scripts/m4_analysis.py`) | |

No visit failed in any run (0 failed ticks; S2 had 13 truncated ticks in v2 at 2,048 output tokens). Judge: no visit errors; 0.6–4.4% of recall items per strategy got no label and are excluded (most for S3). Even if every unlabelled S3 item were `missing`, S3 recall would drop by at most 2.5 points; no ranking below changes.

### Strategies on every metric

Original visits (40) unless noted. Each cell: mean, then the tier against the best strategy for that metric: **best**, `=` no significant difference, `↓` significantly worse (paired bootstrap over the same cases, Holm-corrected across all 42 comparisons, alpha 0.05). The real-time metrics and this list were chosen on 2026-12-10 after a first look at the v3 scores; all of them are reported, including those where a strategy loses.

| dimension | metric | S0-post | S0 | S1 | S2 | S3 |
|---|---|---|---|---|---|---|
| completeness | fact recall | **69.7%** best | 69.7% = | 68.0% = | 52.5% ↓ | 61.3% ↓ |
| faithfulness | unsupported sentences | **2.3%** best | 2.8% = | 2.4% = | 4.9% = | 3.5% = |
| faithfulness | contradicts transcript | 0.96% = | 0.62% = | 0.47% = | 1.23% = | **0.34%** best |
| faithfulness | contradicts reference | 1.5% = | **1.4%** best | 1.4% = | 2.1% = | 2.1% = |
| corrections (17 visits) | correction applied | **88%** best | 82% = | 88% = | 88% = | 59% = |
| real time | draft lag p50 | 291 s ↓ | **23 s** best | 26 s ↓ | 29 s ↓ | 29 s ↓ |
| real time (5 visits) | note ready, 1 worker | 5.7 s = | 5.8 s ↓ | 6.8 s ↓ | **1.7 s** best | 10.8 s ↓ |
| stability | sentence churn | – | 68.8% ↓ | **0.9%** best | 26.3% ↓ | 2.7% ↓ |
| stability | dropped segments | – | 26.6% ↓ | 6.6% = | 10.3% ↓ | **4.5%** best |
| traceability | wrong-speaker citations | 11.0% ↓ | 10.5% ↓ | 2.7% = | **0.5%** best | 1.2% = |
| cost | prompt tokens / visit | **1.8k** best | 13.9k ↓ | 13.7k ↓ | 26.0k ↓ | 104.4k ↓ |

Best or tied: S0-post 7/9, S0 6/11, **S1 8/11**, S2 6/11, S3 6/11. S0-post has no churn or dropped-segment value: it writes one draft. S2 and S3 also keep 2.6 and 2.2 superseded facts per visit as correction history, which the other strategies cannot.

Pareto fronts, fact recall against each other metric: tokens: S0-post; note-ready latency: S0-post, S2; sentence churn: S0, S1; dropped segments: S0, S1, S3; unsupported sentences: S0-post. Every strategy is on at least one front.

Reading:
- **S0-post and S0** write the most complete notes. S0-post is by far the cheapest but has no draft during the visit; S0 rewrites two thirds of the draft on every update and loses a quarter of what earlier drafts held.
- **S1** is the most balanced: complete, the most stable draft, good corrections.
- **S2** delivers the final note fastest (the facts are already extracted) and cites most accurately, but its notes are the least complete.
- **S3** keeps what it wrote (fewest dropped segments) and contradicts the transcript least, at the highest token cost and with middling recall. Its correction rate is the lowest, but with 17 visits that difference is not significant.

### S3 step sweep

| max steps | fact recall (95% CI) | unsupported | correction (17) | prompt tokens / visit | steps used | updates that hit the cap |
|---|---|---|---|---|---|---|
| 4 | 60.9% (57–65%) | 3.8% | 71% | 96k | 3.3 | 19% |
| 6 | 61.3% (57–66%) | 3.5% | 59% | 107k | 3.5 | 9% |
| 8 | 60.1% (55–65%) | 4.6% | 65% | 115k | 3.8 | 8% |
| 12 | 61.6% (57–66%) | 3.8% | 88% | 121k | 3.9 | 4% |
| 16 | 61.1% (57–66%) | 3.5% | 76% | 131k | 4.1 | 3% |

![S3 step sweep](figures/m4_s3_step_sweep.png)

The step budget is not what limits S3. Recall stays at 60–62% for every cap, while tokens grow by 36% from 4 to 16 steps. The agent stops by itself after 3–4 steps on most updates; raising the cap only removes the 19% of updates that hit it at 4. Correction rates move between 59% and 88% without a trend, which is within the noise of 17 visits. S3's gap in recall comes from when it decides an update is finished, not from running out of steps.

### Limits

- One test split (40 + 17 visits). Correction accuracy (17 visits) and note-ready latency (5 visits) have wide intervals; M6 adds test2, test3 and PriMock57.
- The judge and the second rater are both LLMs; their agreement checks consistency, not correctness.
- Latency was measured on an RTX A6000 (main) and an RTX 4090 (sweep), not the M0 4090; compare latencies only within a run.
- Real-time metrics use segment citations as a proxy for content; they do not judge meaning.

## Done when

- [x] `report.md` lists all five strategies on `aci_test1` and `aci_test1_corr`, with no judge errors or only a few that are counted
- [x] the latency subset is replayed with one worker
- [x] judge labels are relabelled blind by a second LLM rater and the agreement (kappa) is reported as LLM–LLM agreement; recall kappa reaches about 0.6 with the grounded recall judge (0.82)
- [x] the S3 step sweep (4, 6, 8, 12, 16) is scored, with a steps vs quality and cost figure

M4 is complete (2026-12-10).
