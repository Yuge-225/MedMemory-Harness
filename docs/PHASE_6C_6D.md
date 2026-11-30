# Phase 6C/6D Experiment Protocol

## Objective

Phase 6C measures how context length, context policy, and vLLM prefix caching affect latency, cache behavior, GPU use, and evidence quality. Phase 6D turns the raw benchmark artifacts into auditable comparisons. The framework is implemented and locally validated; results should not be presented as real GPU findings until the protocol below has run against the target deployment.

## Controlled variables

Hold these fixed within a comparison:

- Model and served-model name
- vLLM image and command, except the explicit prefix-cache intervention
- GPU type and count
- Precision and maximum model length
- Sampling and output-token settings
- Transcript, task, strategies, and repetition count
- GPU telemetry interval

The cache-enabled context-length suite changes only the input budget: 1,024, 4,096, or 7,168 tokens. The 7,168-token condition leaves room for a 384-token response and instructions under an 8,192-token model limit.

The cache-disabled control is a separate suite because vLLM prefix caching is a process-level deployment setting, not a request option. RunPod with one 24 GB GPU should run one Qwen 7B server at a time. Do not run cache-on and cache-off servers concurrently unless memory capacity has been independently verified.

## Inputs and artifacts

- `examples/synthetic_suite/`: six deterministic short/medium/long cases with low/high correction frequency
- `configs/benchmark.vllm.stress.json`: common benchmark and native Qwen tokenizer
- `configs/systems_experiments.example.json`: cache-enabled context-length suite
- `configs/systems_experiments.cache_off.example.json`: cache-disabled medium-context control

Each suite records:

- Original plan and condition order
- Randomization seed
- Warm-up versus measured phase
- Materialized benchmark configuration
- Deployment declaration
- Experiment manifest, runs, and traces
- Completion or failure status

Deployment declarations are provenance, not proof. Preserve the actual server command or deployment log with the results and verify that it agrees with the declaration.

## Execution

1. Start Qwen2.5-7B-Instruct with the fixed model length, precision, and prefix caching enabled.
2. Start the request-aligned GPU telemetry sidecar.
3. Confirm the model, metrics endpoint, telemetry endpoint, GPU identity, and vLLM command.
4. Run the cache-enabled plan:

   ```bash
   python3 scripts/run_systems_experiments.py \
     --plan configs/systems_experiments.example.json
   ```

5. Stop vLLM and restart it with the same settings and the explicit cache-disable flag for the pinned version. Preserve the command and verify the effective cache configuration before measurement. [vLLM engine arguments](https://docs.vllm.ai/en/stable/configuration/engine_args/)
6. Run the cache-disabled plan:

   ```bash
   python3 scripts/run_systems_experiments.py \
     --plan configs/systems_experiments.cache_off.example.json
   ```

7. Analyze the common parent directory:

   ```bash
   python3 scripts/analyze_results.py \
     --input results/systems \
     --output results/analysis \
     --bootstrap-samples 2000
   ```

## Measurements

The primary latency endpoints are TTFT and end-to-end inference latency. Secondary endpoints are server prefill, decode, and queue time. Resource endpoints include KV-cache use, prefix-cache hit rate, GPU utilization, peak VRAM, power, and temperature. Quality endpoints include audit pass rate and execution success rate.

P50, P95, and P99 are descriptive statistics. With five measured repetitions per group, tail percentiles are unstable and must not be treated as population estimates. Bootstrap intervals are emitted for median TTFT and E2E, but a narrow interval from a small or non-independent sample is not evidence of external validity.

## Acceptance criteria

The 6C/6D formal run passes only if all of the following hold:

1. Every suite contains one warm-up phase and at least five measured repetitions per strategy and condition.
2. Warm-up rows are excluded from the default analysis.
3. The native Qwen tokenizer is recorded as the token counter.
4. The actual model, GPU, precision, maximum model length, and server command are preserved.
5. Cache-on and cache-off results come from separately verified server configurations.
6. No execution failure is silently converted to a zero metric.
7. Raw traces, suite manifests, flattened runs, summaries, and figures are retained.
8. Latency comparisons are accompanied by run counts, confidence intervals, quality pass rate, and deployment metadata.
9. Any missing Prometheus or GPU metric remains missing rather than being imputed.
10. Conclusions are limited to the tested workload and hardware.

## Interpretation constraints

- Prometheus deltas can be server-wide. Do not attribute them to one request if concurrent traffic exists.
- A declared deployment setting is not measured evidence; use the captured server command.
- Context-policy order is randomized, but all runs on one server remain temporally correlated.
- The synthetic suite validates controlled systems behavior, not clinical validity.
- Cache hit rate alone does not establish lower user-visible latency; compare it with TTFT, prefill, and queue time.
