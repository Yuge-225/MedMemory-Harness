# Development Plan

## Dependency-ordered roadmap

| Phase | Deliverable | Status |
|---|---|---|
| 1 | Benchmark and tracing harness | Complete |
| 2 | Streaming transcript replay | Complete |
| 3 | Token-budgeted context interface | Complete |
| 4 | Stable-prefix context policies | Complete |
| 5 | Evidence and quality guardrails | Complete, automatic repair pending |
| 6A | Real vLLM connection and streaming latency | Complete |
| 6B | Request-aligned GPU/KV telemetry | Complete |
| 6C | Controlled cache and memory experiments | Next |
| 6D | Automated analysis and visualization | Pending |
| 7 | Concurrency deployment experiments | Pending |
| 8 | Latency-aware adaptive context policy | Pending |

## Phase 6C: controlled systems experiments

Vary one factor at a time while holding model and decoding fixed:

- Cold start versus warmed model
- Prompt length and output length
- Prefix caching enabled versus disabled
- Stable prefix versus intentionally invalidated prefix
- KV-cache utilization and preemption pressure
- GPU-memory boundary and OOM behavior

Required output: reproducible configurations, raw traces, repeated measurements, failure classification, and a clear distinction between measured and inferred quantities.

## Phase 6D: analysis and visualization

Add a result aggregator that emits JSON/CSV summaries and figures for:

- TTFT, E2E, prefill, decode, and queue distributions
- GPU utilization, VRAM, power, and temperature timelines
- KV utilization and prefix-cache hit rate
- Quality-latency and quality-cost Pareto comparisons
- Cold/warm separation and confidence intervals

## Phase 7: concurrency

Run controlled concurrency levels such as 1, 2, 4, and 8 streaming sessions. Report P50/P95/P99 latency, throughput, queue time, GPU saturation, preemption, cache pressure, errors, and session isolation. Randomize or counterbalance policy order to avoid warm-cache confounding.

## Phase 8: adaptive policy

Create a transparent first policy using token budget, correction history, prefix stability, queue delay, TTFT, KV use, and GPU pressure. Optimize under explicit quality constraints. Reinforcement learning is optional and should not precede a rule-based or offline-optimized baseline.

## Immediate backlog

1. Replace regex token counting in GPU experiments with the native Qwen tokenizer.
2. Add multiple synthetic and PriMock57-derived cases with corrections and negation.
3. Add warm-up and randomized measurement order to the harness.
4. Implement 6C experiment configurations.
5. Build 6D aggregation and plotting scripts.
6. Add a bounded evidence-repair loop.
7. Run concurrency experiments and adaptive-policy evaluation.
