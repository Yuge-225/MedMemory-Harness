# Status, Tests, and Acceptance Criteria

Status date: 2026-11-30.

The [PriMock57 GPU evaluation](results/PRIMOCK57_GPU_2026-11-30.md) completed 18 final pilot requests and 153 held-out requests with zero execution failures. The report includes the latency comparison, quality audit, and content spot-check.

## Completed implementation

- Canonical transcript schema and optional ASR path
- Replaceable memory/context strategies
- Deterministic batch replay and nested tracing
- Token budgets and overflow policies
- Correction-aware fact state and stable-prefix ledger
- Evidence ID, correction, negation, precision, and coverage guardrails
- OpenAI and streaming vLLM generation backends
- Client TTFT/E2E measurement and vLLM Prometheus deltas
- Remote request-aligned GPU telemetry sampler and `nvidia-smi` sidecar
- Seeded warm-up/measured systems experiment suites with condition overrides
- Recursive result aggregation with CSV/JSON/Markdown output and SVG figures
- Barrier-synchronized concurrency waves and tail-latency/throughput aggregation
- Stateful latency-aware context policy with hysteresis and offline signal replay
- Six-case deterministic synthetic suite covering context length and correction frequency
- Reproducible manifests, hashes, environment snapshots, run records, and traces

## Verification performed

### Local verification

- `python3 -m unittest discover -s tests -v`
- Result: 53/53 tests passed during the PriMock57 benchmark preparation and GPU-container verification

Phase 6C/6D offline validation:

- The suite runner completed warm-up and measured phases for two deterministic conditions.
- The analyzer discovered 20 measured rows across 10 condition/strategy groups.
- Warm-up rows were excluded by default.
- CSV, JSON, Markdown, and three SVG outputs were generated.
- This validates orchestration and artifact generation only; it is not GPU performance evidence.

Phase 7/8 offline validation:

- Two concurrency conditions completed one warm-up and two measured waves each.
- Nine total requests completed with zero execution failures; six measured requests and four measured waves were analyzed.
- Request/wave JSONL, CSV/JSON/Markdown summaries, and adaptive decision artifacts were generated.
- Synthetic offline throughput is not reported as deployment performance; GPU metrics correctly remained missing.

### Real vLLM verification

- Provider: RunPod
- GPU: NVIDIA GeForce RTX 4090, 24 GB
- Rate observed during the experiment: approximately USD 0.90/hour
- Image: `vllm/vllm-openai:latest`
- Model: `Qwen/Qwen2.5-7B-Instruct`
- Served model name: `medmemory-qwen-7b`
- Precision: bfloat16
- Maximum model length: 8192
- Prefix caching: enabled

Initial pipeline benchmark:

- 9/9 inference runs completed
- Three context policies, three repetitions each
- Full transcript median TTFT: 336.4 ms; median E2E: 3123.3 ms; audit 0/3
- Correction-aware median TTFT: 260.4 ms; median E2E: 1526.9 ms; audit 3/3
- Stable-prefix median TTFT: 184.7 ms; median E2E: 2277.8 ms; audit 3/3

These values are smoke-test evidence, not a final comparison: there was one synthetic case, fixed policy order, approximate regex tokenization, and only three repetitions.

Phase 6B request-aligned GPU check:

- Request duration: 2910.5 ms
- Sampling interval: approximately 100 ms
- Samples inside request interval: 29
- Peak GPU utilization: 100%
- Mean GPU utilization: 79.31%
- Peak memory utilization: 100%
- Peak VRAM reported by `nvidia-smi`: 21,108 MiB of 24,564 MiB
- Peak power: 297.43 W
- Peak temperature: 46 C

## Acceptance criteria

### Phases 1–5

- Deterministic replay and repeatable configuration hashes
- Every run produces a manifest, summary, and trace
- Context never silently exceeds its configured budget
- Corrections and evidence IDs are retained and auditable
- Execution failures and quality rejections are reported separately

### Phase 6A

- A real vLLM deployment serves the configured model
- Streaming inference returns valid structured output
- TTFT/E2E and vLLM server metrics are captured
- At least one end-to-end benchmark completes without execution failure

### Phase 6B

- Remote GPU measurements come from the actual inference host
- Samples use wall-clock timestamps and are aligned to the request interval
- GPU utilization, VRAM, power, and temperature are captured
- Aggregate metrics and raw timeline samples are stored
- Telemetry failure does not silently become a zero value
- Unit tests cover parsing, aggregation, and timeline retention

Phase 6B meets these criteria in code and in a real RTX 4090 validation. The SSH-tunnel path is documented; the current automation environment prevented a direct non-HTTP tunnel, so the real-host validation used the RunPod web terminal while the client protocol was covered by tests.

### Phases 6C and 6D

- Warm-up and measured runs are stored separately.
- Condition order is reproducibly randomized and the seed is recorded.
- Every condition records materialized configuration and deployment declarations.
- Cache-disabled measurements require a separately restarted and verified vLLM server.
- Default analysis excludes warm-ups and reports run count, execution success, and quality pass rate.
- Latency and resource summaries include P50/P95/P99; median TTFT/E2E include bootstrap intervals.
- Missing metrics remain missing rather than being imputed as zero.

The framework meets these criteria in unit and offline end-to-end tests. The November 29 synthetic GPU runs produced 324 cache-enabled and 108 comparison requests. The comparison deployment omitted the enable flag and its effective cache-off state was not verified. A controlled cache effect still requires an explicitly disabled and verified deployment.

### Phases 7 and 8

- Concurrent clients are synchronized at a barrier and failures are isolated per request.
- Warm-up and measured waves are distinguished and condition order is seeded.
- Request and wave artifacts retain concurrency, strategy, budget, and deployment metadata.
- Analysis reports P50/P95/P99 latency, throughput, execution success, and quality pass rate.
- Adaptive decisions record the input signals, selected strategy, budget, state, and reason codes.
- Recovery hysteresis prevents immediate oscillation between compact and full contexts.
- Offline replay explicitly refuses to claim unobserved counterfactual performance.

The November 29 Phase 7 run completed 270 RTX 4090 requests with zero execution failures across 12 conditions on one synthetic case. Phase 8 replayed 225 measured requests, with zero switches under the configured thresholds. Phase 8 still requires online adaptive-versus-fixed validation on held-out workloads.

## Remaining risks

- The PriMock57 latency comparison covers 51 held-out acted cases at concurrency 1. Its content spot-check covers three of those cases.
- Full-transcript output produced invalid timestamp-like evidence IDs in the initial test.
- Fixed run order can confound policy effects with cache warming.
- Prometheus deltas are server-wide, not inherently request-specific.
- The current heuristic fact extractor is not a general clinical information-extraction system.
- No semantic entailment evaluator or automatic repair loop exists yet.
- OOM boundaries, cache eviction, and concurrent PriMock57 requests remain unmeasured.
- The formal cache-disabled control needs a verified rerun.
- The current thresholds produced zero adaptive switches in replay.
