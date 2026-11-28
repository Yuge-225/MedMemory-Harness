# Phase 7/8 Load and Adaptive-Policy Protocol

## Scope

Phase 7 measures how fixed context policies behave at concurrency 1, 2, 4, and 8. Phase 8 uses the resulting queue, KV-cache, GPU, context, prefix-stability, and quality signals to define and test a transparent adaptive controller.

The code is locally testable without CUDA. All latency, throughput, queue, cache, GPU, and OOM conclusions require the real vLLM deployment.

## Preflight

Before starting paid GPU time:

1. Clone or pull the repository on the client.
2. Create the SSH tunnels for vLLM, Prometheus, and the telemetry sidecar.
3. Export secrets instead of placing them in versioned JSON:

   ```bash
   export MEDMEMORY_VLLM_API_KEY='<server-api-key>'
   export MEDMEMORY_GPU_TELEMETRY_TOKEN='<telemetry-token>'
   ```

4. Verify `/v1/models`, `/metrics`, and `/telemetry` independently.
5. Record GPU model, vLLM version/image, model, precision, maximum model length, command, region, and hourly price.
6. Confirm no unrelated traffic reaches the server during controlled runs.

## Phase 7 execution

Run the fixed-policy load matrix:

```bash
python3 scripts/run_concurrency_experiments.py \
  --plan configs/concurrency_experiments.example.json
```

The default matrix contains three policies and four concurrency levels and explicitly selects the `medium_high_corrections` case from the six-case suite. Each condition has one warm-up wave and five measured waves. Requests in a wave synchronize at a client barrier. Condition order is randomized with a recorded seed. One telemetry sampler covers the complete wave; starting one `nvidia-smi` sampler per request would add concurrency-dependent monitoring overhead.

Analyze the common results directory:

```bash
python3 scripts/analyze_concurrency.py \
  --input results/concurrency \
  --output results/concurrency-analysis
```

Primary outputs:

- Request P50/P95/P99 TTFT and E2E latency
- Mean and median wave throughput
- Queue, KV-cache, GPU utilization, and VRAM summaries
- Execution success and evidence-quality pass rates
- Raw request and wave JSONL files
- One GPU timeline and aggregate per wave, not per overlapping request

Prometheus snapshots overlap when requests overlap. Treat their deltas as server-scoped workload evidence, not independent per-request measurements. Request-aligned client TTFT/E2E remains per request.

## Phase 7 acceptance

1. Every condition has the configured warm-up and measured waves.
2. Every wave records its requested and completed request counts.
3. Failures retain error type/message and do not cancel successful peers.
4. Default analysis excludes warm-ups.
5. No absent GPU/cache metric is replaced with zero.
6. Tail latency is reported with sample count and not overinterpreted at small `n`.
7. OOM, timeout, malformed output, and quality rejection are distinguishable.
8. The server command and deployment metadata are retained with the experiment.

## Phase 8 policy

The initial controller has three states:

- `normal`: use full context for short conversations; use a stable or correction-aware policy for long conversations.
- `pressure`: use correction-aware context with a 4,096-token input budget.
- `critical`: use correction-aware context with a 2,048-token input budget.

Inputs are observed queue delay, KV-cache use, GPU utilization, context length, prefix reuse, and the previous quality result. Enter and recovery thresholds differ, providing hysteresis.

The committed thresholds are starting hypotheses. They must be tuned only on development results and evaluated on held-out workloads.

## Offline replay

Replay measured phase-7 signals:

```bash
python3 scripts/evaluate_adaptive_policy.py \
  --input results/concurrency/<suite>/requests.jsonl \
  --config configs/adaptive_policy.example.json \
  --output results/adaptive-replay
```

Replay verifies that decisions are deterministic, explainable, and stable. It does not provide counterfactual latency or quality: observing a fixed-policy request does not reveal what a different policy would have produced at that moment.

## Online phase-8 validation

After phase-7 results identify defensible thresholds, run a held-out online comparison between:

- Fixed full transcript
- Fixed correction-aware context
- Fixed stable-prefix context
- Adaptive controller

Use the same arrival trace, transcript set, model, decoding, server configuration, and randomized/counterbalanced order. Report quality constraints first, followed by P50/P95/P99 TTFT/E2E, throughput, queue, KV use, GPU use, error rate, and policy-switch rate.

The adaptive policy passes only if it improves a preregistered latency/resource endpoint without violating the specified quality floor. A reduction in token count alone is not sufficient.

## Stop condition

After artifacts are copied and checksums verified, stop the Pod and confirm the RunPod console reports `$0.00/hr`.
