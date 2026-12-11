# M6: full runs and results

Status: complete (2026-12-10). All five strategies ran on every ACI-Bench test split
(test1 from M4, test2 and test3 here) and on all 57 PriMock57 visits, each with its
correction copies, and were scored by the same judge. This file records what ran, what
went wrong on the way, and the results. Method and metric definitions are in
`docs/M4_EVALUATION.md`; this file only adds what changed.

## 1. What ran

| | ACI-Bench test2 + test3 | PriMock57 |
|---|---|---|
| visits (original + correction copies) | 80 + 40 | 57 + 44 |
| notes (x 5 strategies) | 600 | 505 |
| scribe | gpt-oss-20b, vLLM, A40, 8 visits at a time | gpt-oss-20b, vLLM, RTX 4090, 8 visits at a time |
| scribe run | `results/scribe/20261210T213159Z` (`m6_aci23_a40`) | `results/scribe/20261210T213600Z` (`m6_pm57_4090`) |
| judge | gpt-oss-120b, A100 SXM, reasoning effort medium | same |
| evaluation | `results/eval/20261211T020109Z` | `results/eval/20261211T011039Z` |
| real-time metrics | `results/realtime/20261210T213159Z` | `results/realtime/20261210T213600Z` |

ACI-Bench test1 comes from M4 v3 (scribe `20261210T161958Z`, evaluation
`20261210T174815Z`). It can be pooled with test2 and test3: the M6 runs are at commit
`92a68ca`, which differs from the v3 commit `211b82e` only by `app/eval/realtime.py`
(metrics computed after the fact). Scribe prompts, strategies, trigger (2 s pause, 3 new
segments, 30 s interval), sampling (reasoning effort low, 8,192 output tokens), judge
prompts, judge model and batch size are the same. So ACI-Bench below means the full
test set: 120 visits and 57 correction copies.

Transcript length differs between the data sets: median 1,055 words for test1, 1,221 and
1,226 for test2 and test3, and 1,523 for PriMock57.

Cost: about 7 GPU hours of scribe time (RTX 4090 $0.90/h, A40 $0.60/h, including about an
hour of idle time) and about 3.6 A100 hours of judging ($2.21/h), roughly $13 in all. The
two scoring jobs shared one A100. Running both at once raised throughput by about 20%
over running them one after the other.

## 2. Failures and reruns

The final data has 0 failed updates and 0 judge errors. Getting there took four fixes.
All replaced files are kept next to the run.

- **Client sleep (17:03–17:15).** The Mac that drives the replays slept for about 12
  minutes. Model responses that were in flight were cut off, and 9 updates in 9 visits
  failed with truncated JSON. Every final update had succeeded. Those visits were rerun.
  The machine was then kept awake.
- **Scribe server outage on the A40 (about 19:11–19:30).** The vLLM endpoint returned
  HTTP 404 to every request. Updates failed quickly, so the run "finished" with 349
  failed updates in 46 visits. Most of them were the last ten test3 cases. The server
  came back on its own, and those 46 visits were rerun on the same pod with 0 failures.
- **One S2 visit failed twice** (`pm57_day5_consultation06__corr`). The third update's
  fact extraction returned invalid JSON in the first run and in the first rerun. The
  second rerun was clean. This is the only failure that was not caused by the
  infrastructure; it shows that S2's extraction step can be brittle on some
  transcripts.
- **One judge error.** For `aci_test2_D2N137` × S1, one recall batch returned empty
  output. That visit was scored again on the same judge and merged into the
  evaluation. The manifest records this under `rejudged`.

Reruns: original files are kept in `visits_failed_original/` and
`visits_failed_retry1/` in the scribe runs, and in `visits_judge_error_original/` and
`rejudge_20261211T043759Z/` in the ACI evaluation. Rerunning a visit replays it from
the start, so a rerun visit is a fresh sample, not a patched one.

## 3. Results

`scripts/m6_analysis.py` uses the M4 method:
- every metric is paired per visit;
- each strategy is compared against the best strategy for that metric with a paired
  bootstrap;
- p-values are Holm-corrected across all comparisons within a data set (alpha 0.05).

In the tables, **best** marks the reference strategy, `=` means no significant
difference from it, and ↓ means significantly worse. Corrections are scored on the
correction copies; every other metric is scored on the original visits.

There is no single-worker latency run in M6: replays ran 8 visits at a time, so
"note ready" times would mostly measure queueing. M4's latency run still applies.

### ACI-Bench test1–3 (120 visits, 57 correction copies)

| dimension | metric | S0-post | S0 | S1 | S2 | S3 |
|---|---|---|---|---|---|---|
| completeness | fact recall | 70.2% = | 69.9% = | **71.1%** best | 54.9% ↓ | 63.7% ↓ |
| faithfulness | unsupported sentences | 2.3% = | 2.5% = | **2.3%** best | 4.5% ↓ | 3.7% ↓ |
| faithfulness | contradicts transcript | 0.51% = | 0.47% = | **0.40%** best | 1.68% ↓ | 0.83% = |
| faithfulness | contradicts reference | 2.2% = | 1.8% = | **1.7%** best | 2.5% = | 2.2% = |
| corrections | correction applied | 75% = | 77% = | **88%** best | 74% = | 67% = |
| real time | draft lag p50 (s) | 319 ↓ | **23** best | 27 ↓ | 30 ↓ | 30 ↓ |
| stability | sentence churn | – | 67.7% ↓ | **0.6%** best | 24.4% ↓ | 2.3% ↓ |
| stability | dropped segments | – | 29.1% ↓ | **3.8%** best | 10.1% ↓ | 6.2% = |
| traceability | wrong-speaker citations | 11.0% ↓ | 10.7% ↓ | 3.4% ↓ | **0.7%** best | 1.9% = |
| cost | prompt tokens / visit | **1,902** best | 15,472 ↓ | 15,216 ↓ | 28,237 ↓ | 112,185 ↓ |

Best or tied: S0-post 6/8, S0 6/10, S1 7/10, S2 3/10, S3 5/10.

### PriMock57 (57 visits, 44 correction copies)

| dimension | metric | S0-post | S0 | S1 | S2 | S3 |
|---|---|---|---|---|---|---|
| completeness | fact recall | 55.9% ↓ | 57.7% ↓ | **66.2%** best | 44.6% ↓ | 60.8% = |
| faithfulness | unsupported sentences | 5.1% ↓ | 4.8% ↓ | **2.1%** best | 7.7% ↓ | 4.5% ↓ |
| faithfulness | contradicts transcript | 2.45% ↓ | 2.15% = | **0.84%** best | 3.51% ↓ | 1.62% = |
| faithfulness | contradicts reference | **3.7%** best | 4.0% = | 4.5% = | 7.5% ↓ | 5.4% = |
| corrections | correction applied | **89%** best | 89% = | 89% = | 68% = | 73% = |
| real time | draft lag p50 (s) | 277 ↓ | **16** best | 21 ↓ | 22 ↓ | 20 ↓ |
| stability | sentence churn | – | 66.2% ↓ | **0.5%** best | 24.0% ↓ | 1.5% = |
| stability | dropped segments | – | 34.2% ↓ | **4.5%** best | 8.5% = | 5.6% = |
| traceability | wrong-speaker citations | **0.4%** best | 0.4% = | 0.5% = | 0.6% = | 0.4% = |
| cost | prompt tokens / visit | **2,843** best | 33,637 ↓ | 24,391 ↓ | 42,063 ↓ | 164,877 ↓ |

Best or tied: S0-post 4/8, S0 5/10, S1 8/10, S2 3/10, S3 7/10.

![Fact recall by strategy and data set](figures/m6_recall_by_dataset.png)

### Pareto fronts (fact recall against each metric)

| against | ACI-Bench | PriMock57 |
|---|---|---|
| prompt tokens | S0-post, S1 | S0-post, S1 |
| draft lag | S0, S1 | S0, S1, S3 |
| sentence churn | S1 | S1 |
| dropped segments | S1 | S1 |
| unsupported sentences | S1 | S1 |

### Do the ACI-Bench splits agree?

Fact recall by split (40 visits each):

| split | S0-post | S0 | S1 | S2 | S3 |
|---|---|---|---|---|---|
| test1 (M4) | 69.7% | 69.7% | 68.0% | 52.5% | 61.3% |
| test2 | 70.7% | 69.9% | 74.2% | 55.2% | 64.9% |
| test3 | 70.1% | 70.3% | 71.0% | 56.9% | 64.9% |

Across the three splits, S0-post, S0 and S1 stay within a few points of each other, S3
comes next, and S2 is last. In other words, the M4 result on test1 holds on test2 and
test3.

## 4. Findings

1. **S1 is the most balanced strategy on both data sets.**
   - It is best or tied on 7 of 10 metrics on ACI-Bench and 8 of 10 on PriMock57.
   - It is the only strategy on every recall Pareto front.
   - Its drafts barely change between updates: under 1% of sentences churn and about 4%
     of cited segments are dropped.
2. **On the longer PriMock57 visits, writing once loses content.**
   - On ACI-Bench, S0-post, S0 and S1 are tied on recall: S1 minus S0-post is
     +0.9 points (95% CI −2.2 to +3.8).
   - On PriMock57, S1 leads S0-post by 10.3 points (CI 5.6 to 14.5) and S0 by 8.5 points
     (CI 3.8 to 12.6), both significant after Holm. S0-post and S0 also have more
     unsupported sentences there (5.1% and 4.8% against S1's 2.1%).
   - S3 ties S1 on PriMock57 (−5.5 points, Holm p = 0.20), although it is significantly
     behind on ACI-Bench.
   - One reading: a draft kept up during the visit holds content that a single pass over
     a long transcript misses.
   - But the two data sets also differ in setting (UK primary-care mock consultations
     against US specialty visits), in speaker labels and in reference-note style. So this
     is an observed difference between data sets, not a measured effect of length.
3. **S2 trails on content, S3 on cost.**
   - S2 has the lowest recall on both data sets, 16 to 22 points below S1, and the most
     unsupported sentences.
   - S3 uses 7 times S1's prompt tokens per visit.
   - S2 has the most precise citations on ACI-Bench (0.7% wrong-speaker), but
     on PriMock57 every strategy cites almost perfectly.
4. **Corrections.**
   - S1 applies 88% of corrections on ACI-Bench and 89% on PriMock57.
   - On ACI-Bench the others apply 67–77%; on PriMock57, S0-post and S0 match S1, while
     S2 and S3 apply 68–73%.
   - S2 and S3 most often keep the original value alongside or instead of the correction.
   - None of these gaps is significant after Holm. With 44–57 correction copies per data
     set, a 15–20 point gap is still within reach of chance at this correction strength.
5. **Real time.**
   - S0-post's note comes about 5 minutes after the segments it covers (it waits for the
     visit to end).
   - S0 has the freshest drafts (16–23 s) but rewrites two thirds of the sentences at
     every update and drops about 30% of the segments it once cited.
   - S1 is 4–5 s behind S0 and stable.

## 5. Limits

- The judge is an LLM (gpt-oss-120b). Its calibration is the second calibration in
  `docs/M4_EVALUATION.md`: recall κ 0.82 against a second LLM rater. That is agreement
  between two LLMs, not a human calibration.
- Recall items the judge left without a label are excluded from the denominator. They
  are 1.2–3.5% per strategy on ACI test2/test3 and 1.9–6.3% on PriMock57, highest for S2
  and S3. If every unlabelled item were counted as missing, S1 would still have the
  highest recall on both data sets, because it has the fewest unlabelled items.
- The metric list was fixed after a first look at M4 v3. M6 applies it unchanged to new
  data, which makes M6 the first test of it on data it was not chosen on.
- Each visit is one sample at the sampling settings above. There were no repeated seeds,
  so run-to-run variance within a visit is not measured.
- Wrong-speaker citations are about 11% for S0-post and S0 on ACI-Bench but under 1% on
  PriMock57. Speaker labels are formatted differently in the two data sets, so this
  metric is not comparable across them.

## 6. Reproduce

Replays need a vLLM server with gpt-oss-20b; scoring needs one with gpt-oss-120b (see
`docs/M4_EVALUATION.md`). Write the transcript paths out in zsh; an unquoted `$VAR` is not
split into several paths.

```bash
python3 scripts/run_replay.py --llm openai --base-url $POD --model openai/gpt-oss-20b \
  --reasoning-effort low --strategies s0_post,s0_full,s1_rolling,s2_facts,s3_agent \
  --workers 8 --label m6_pm57 data/eval/pm57/transcripts/*.json data/eval/pm57_corr/transcripts/*.json
```

```bash
python3 scripts/run_eval.py --cases data/eval/pm57 data/eval/pm57_corr \
  --runs results/scribe/<run_id> --judge openai --judge-base-url $JUDGE --workers 8
```

```bash
python3 scripts/realtime_metrics.py --cases data/eval/pm57 data/eval/pm57_corr --runs results/scribe/<run_id>
```

```bash
python3 scripts/m6_analysis.py \
  --group aci=20261210T174815Z+20261211T020109Z:20261210T161958Z+20261210T213159Z \
  --group pm57=20261211T011039Z:20261210T213600Z
```

`run_replay.py --resume <run_dir>` replays only the visits that have no result file. To
redo failed visits, move their files out of `visits/` and their rows out of
`summary.jsonl` first.
