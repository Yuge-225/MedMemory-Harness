# Scribe Playground (M5)

A local web page for replaying stored visits and comparing strategies side by side. It reads the files the scripts write and calls no model, so it needs no GPU.

```bash
python3 scripts/run_playground.py          # http://127.0.0.1:8765
```

The main app (`uvicorn app.main:app`) also serves it at `/playground`.

## What it shows

- **Timeline.** A virtual clock over the visit, with play at 5–100× speed, a slider and a Final button. Each strategy has one lane of update ticks: a tick starts when it fires and ends when its draft is ready. Failed ticks are red. Click a tick to jump to the moment its draft is ready.
- **Transcript.** The turns spoken so far. Turns still to come are hidden, or greyed out when "show upcoming" is ticked. In correction visits, the original value and the inserted correction are marked.
- **One column per strategy.** Each column shows:
  - the draft as it stood at the current time: version, the time it became ready, and how many turns it covers
  - "Updating…" while a tick is running
  - sentences that are new since the previous version, highlighted
- **Citations.** Click a citation chip or a sentence to highlight its source turns in the transcript.
- **Correction badges.** For correction visits: whether the draft contains the corrected value, and whether it still contains the original.
- **Fact store (S2, S3).** The facts known at the current time. Superseded facts are struck through, and facts from the latest tick are highlighted.
- **Last update.** Tokens, the memory operations (rejected ones with the reason), and the S3 agent's steps.
- **Reference and evaluation.** The reference note and the scripted correction. If `scripts/run_eval.py` has judged the run, the judge scores per strategy are shown too: fact recall, missed facts, contradictions, unsupported rate, correction label and ROUGE-L. The final note then marks unsupported sentences (wavy underline) and contradicted ones (red), with the judge's reason as a tooltip.

## Timing rule

A draft is ready at `fire_time_s + wall_ms / 1000`. This is the same rule the engine uses for draft lag. Wall time comes from the replay, so a run with `--workers > 1` includes GPU queueing.

## Data it reads

| Path | Written by |
|---|---|
| `results/scribe/<run_id>/` | `scripts/run_replay.py` |
| `results/eval/<eval_id>/` (optional; the latest evaluation of the run is used) | `scripts/run_eval.py` |
| transcripts and references listed in the run manifest | `scripts/prepare_eval_data.py` |

Live audio input is not part of v1.
