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
# fill human_label for each row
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

Five of the six recall disagreements go the same way: the judge says `supported` where the note does not contain the fact (3 cases) or states it with the wrong drug (1), or is lenient (1). The sixth is the reverse. A spot check of 10 more S2 facts that were judged `supported` while their section of the note was empty found about 6 to 7 false positives; the judge's `reason` repeats the fact instead of quoting the note. This inflates recall most for short, list-like notes (S2, S3), so **the first recall numbers are not reliable**. Planned fix: the recall judge must return a verbatim quote from the note, and a `supported` label whose quote is not found in the note is counted as `missing`.


## Done when

- `report.md` lists all five strategies on `aci_test1` and `aci_test1_corr`, with no judge errors or only a few that are counted
- the latency subset is replayed with one worker
- 40 judge labels are relabelled blind by a second LLM rater and the agreement (kappa) is reported as LLM–LLM agreement; recall kappa should reach about 0.6 with the grounded recall judge
- the S3 step sweep (4, 6, 8, 12, 16) is scored, for a steps vs quality and cost figure
