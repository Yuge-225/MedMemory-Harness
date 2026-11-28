# Architecture

## System view

```text
Transcript/audio input
        |
        v
Canonical event log and deterministic replay
        |
        v
+--------------------------------------------------+
| Context Manager                                  |
| token budget | fact state | corrections | layout |
+-------------------------+------------------------+
                          |
                          v
+--------------------------------------------------+
| Agent Harness                                    |
| scheduler | executor | auditor | trace | manifest |
+-------------------------+------------------------+
                          |
                          v
+--------------------------------------------------+
| Systems Backend                                  |
| vLLM stream | Prometheus | GPU sidecar | KV/cache |
+-------------------------+------------------------+
                          |
                          v
Note + evidence + quality report + systems metrics
```

## Context Manager

The immutable transcript preserves source evidence. A memory policy turns transcript events into a `ContextPackage` under a `ContextBudget`. Policies share the same contract so experiments can hold the model, data, task, and decoding settings fixed.

Implemented policies include:

- `full_transcript`
- `token_sliding_window`
- `rolling_summary`
- `correction_aware_structured`
- `stable_prefix_ledger`

The correction-aware policy keeps active resolved state. The stable-prefix ledger appends `ASSERTS`, `SUPERSEDES`, `CONFIRMS`, and `CONFLICTS` records to avoid rewriting earlier prompt tokens.

## Agent Harness

The harness provides deterministic replay, configuration hashing, per-run traces, failure isolation, quality auditing, and comparable run summaries. Each experiment produces:

```text
manifest.json       configuration, hashes, environment, completion status
runs.jsonl          compact per-run metrics and quality results
traces/<run>.json   nested stage timings and trace attributes
```

The current execution is a bounded one-generation pipeline. Retrieval, automatic repair, and multi-step execution remain future agent-loop work.

The concurrency harness adds barrier-synchronized request waves. It stores request-level results separately from wave-level makespan and throughput so one failed request does not erase the behavior of its peers. Warm-up and measured phases are explicit.

The first adaptive controller sits above the context-policy interface:

```text
queue + KV + GPU + context + prefix + quality signals
                         |
                         v
           normal / pressure / critical state
                         |
                         v
             strategy + input-token budget
```

It is stateful only for hysteresis; every decision records reason codes. Offline replay validates decision behavior, while real benefit requires an online controlled comparison.

## Systems Backend

The vLLM adapter uses the OpenAI-compatible streaming API and measures TTFT, E2E latency, content intervals, and estimated time per output token. Prometheus snapshots provide server-wide queue, prefill, decode, token, KV-cache, prefix-cache, and preemption deltas.

For remote GPU measurement, `scripts/gpu_telemetry_server.py` runs beside vLLM and exposes authenticated `nvidia-smi` data. The benchmark client polls it over an SSH tunnel and records a request-aligned timeline containing:

- Wall-clock timestamps from client and server
- GPU and memory utilization
- Used and total VRAM
- Power draw and temperature

Aggregate values are promoted into run metrics, while the complete timeline remains in the stored run record.

## Trust and measurement boundaries

- Client TTFT/E2E is request-specific.
- vLLM Prometheus deltas are server-wide between snapshots; per-request attribution is valid only on an otherwise idle server.
- GPU telemetry is sampled and time-aligned, not causal attribution by itself.
- Under concurrency, overlapping Prometheus deltas are workload-scoped and cannot be assigned independently to each request.
- Offline adaptive replay cannot infer the outcome of an action that was not executed.
- Regex token counts are approximate. Formal model experiments must use the served model's tokenizer.
- Structural evidence checks do not prove semantic entailment.
