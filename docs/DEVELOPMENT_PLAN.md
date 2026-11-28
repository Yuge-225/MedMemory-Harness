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
| 6C | Controlled cache and memory experiments | Framework complete; formal GPU runs pending |
| 6D | Automated analysis and visualization | Framework complete; formal GPU analysis pending |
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

Implemented: deterministic stress-case generation, warm-up/measured separation, seeded condition randomization, deep configuration overrides, suite manifests, and deployment metadata. The remaining task is to execute the protocol on the real deployment, including a separate server restart for the cache-disabled control.

## Phase 6D: analysis and visualization

Add a result aggregator that emits JSON/CSV summaries and figures for:

- TTFT, E2E, prefill, decode, and queue distributions
- GPU utilization, VRAM, power, and temperature timelines
- KV utilization and prefix-cache hit rate
- Quality-latency and quality-cost Pareto comparisons
- Cold/warm separation and confidence intervals

Implemented: recursive result discovery, warm-up exclusion, CSV/JSON/Markdown output, P50/P95/P99 aggregation, bootstrap intervals for median TTFT/E2E, and SVG latency/GPU/quality-latency figures. Statistical interpretation remains blocked on the formal GPU dataset.

## Phase 7: concurrency

Run controlled concurrency levels such as 1, 2, 4, and 8 streaming sessions. Report P50/P95/P99 latency, throughput, queue time, GPU saturation, preemption, cache pressure, errors, and session isolation. Randomize or counterbalance policy order to avoid warm-cache confounding.

## Phase 8: adaptive policy

Create a transparent first policy using token budget, correction history, prefix stability, queue delay, TTFT, KV use, and GPU pressure. Optimize under explicit quality constraints. Reinforcement learning is optional and should not precede a rule-based or offline-optimized baseline.

## Immediate backlog

1. Execute 6C cache-enabled context-length runs on the real GPU deployment.
2. Restart vLLM without prefix caching and execute the cache-disabled control.
3. Run 6D analysis and check confidence intervals, quality thresholds, and deployment evidence.
4. Add multiple synthetic and PriMock57-derived cases with corrections and negation.
5. Add a bounded evidence-repair loop.
6. Run concurrency experiments and adaptive-policy evaluation.
