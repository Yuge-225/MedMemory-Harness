# MedMemory Harness: Project Overview

## Core idea

MedMemory Harness studies a systems problem in long-running AI agents: how to preserve the right context while reducing token cost, latency, KV-cache churn, and GPU pressure. Clinical conversations provide a controlled workload because they contain corrections, negation, evolving facts, and evidence requirements. The research contribution is the agent systems harness and context-management evaluation, not a clinical product.

The central hypothesis is that the smallest prompt is not always the fastest prompt. A compact policy may rewrite the prefix on every turn and lose KV-cache reuse, while a slightly larger append-only layout may reduce prefill work. The system therefore evaluates quality, context stability, latency, cache behavior, and GPU cost together.

## Research questions

1. How do full transcript, correction-aware state, and stable-prefix policies trade quality for latency and resource use?
2. When does stable-prefix reuse reduce TTFT or prefill cost despite a larger context?
3. How should an agent adapt its context policy under queue delay, token budget, KV pressure, and quality constraints?
4. Which measurements are required to distinguish client latency, server queueing, prefill, decode, and GPU saturation?

## Scope

In scope:

- Deterministic transcript replay and experiment manifests
- Token-budgeted context policies
- Correction-aware and stable-prefix memory
- Evidence/quality guardrails
- Streaming vLLM inference
- GPU, KV-cache, queue, and latency instrumentation
- Controlled concurrency and adaptive-policy experiments

Out of scope for the current research prototype:

- Clinical deployment or autonomous medical decisions
- Claims of clinical validity without an external evaluation protocol
- Treating hosted API latency as direct GPU evidence
- Committing private audio, runtime sessions, credentials, or raw patient data

## Current status

Phases 1–5 are implemented. Phase 6A (real vLLM connection) and 6B (request-aligned GPU telemetry) are implemented and validated. The phase 6C controlled experiment runner and phase 6D analysis pipeline are implemented and locally validated, but their formal real-GPU experiment is not yet complete. Phase 7 (concurrency) and phase 8 (latency-aware adaptation) remain.

See [ARCHITECTURE.md](ARCHITECTURE.md), [DEVELOPMENT_PLAN.md](DEVELOPMENT_PLAN.md), and [STATUS_AND_VALIDATION.md](STATUS_AND_VALIDATION.md).
