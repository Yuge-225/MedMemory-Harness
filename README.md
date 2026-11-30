# MedMemory Harness

MedMemory Harness is a research prototype for studying context management in long-running clinical language-model workflows. The system uses clinical visit transcription as a controlled workload, but the main research question is a systems question:

> How should an agent select, update, verify, and lay out context so that it preserves factual accuracy while reducing token use, latency, and inference-memory cost?

The project contains a working end-to-end pipeline for transcript ingestion, interchangeable memory strategies, evidence-audited SOAP-note generation, reproducible replay, and an instrumented vLLM backend. GPU experiments cover synthetic concurrent requests and single-request inference on PriMock57. Live adaptive switching and a verified cache-off comparison remain open.

This repository is research software. It is not intended for patient care or clinical decision-making.

Project documentation:

- [Core idea and research scope](docs/PROJECT_OVERVIEW.md)
- [Architecture](docs/ARCHITECTURE.md)
- [Development plan](docs/DEVELOPMENT_PLAN.md)
- [Phase 6C/6D experiment protocol](docs/PHASE_6C_6D.md)
- [Phase 7/8 load and adaptive-policy protocol](docs/PHASE_7_8.md)
- [Current status, tests, GPU experiment, and acceptance criteria](docs/STATUS_AND_VALIDATION.md)
- [PriMock57 GPU results and reproduction](docs/results/PRIMOCK57_GPU_2026-11-30.md)
- [Repository and data policy](docs/REPOSITORY_POLICY.md)

## Latest benchmark results

On one RTX 4090 running Qwen2.5-7B-Instruct, all 153 requests on 51 held-out PriMock57 manual transcripts completed at concurrency 1. Both structured policies reduced time to first token. Completion-time differences were inconclusive in the paired comparison.

| Policy | Median first-token wait | Median note completion | Automatic audit |
|---|---:|---:|---:|
| Full transcript | 575 ms | 6.24 s | 51/51 |
| Correction-aware | 537 ms | 6.37 s | 51/51 |
| Stable prefix | 524 ms | 6.41 s | 49/51 |

An assistant-led spot-check found factual errors in notes that passed the automatic audit. The [detailed results](docs/results/PRIMOCK57_GPU_2026-11-30.md) include the spot-check, paired confidence intervals, all request metrics, and the reproduction steps.

## Project status

The distinction between implemented and planned functionality is important.

### Implemented today

- Audio upload and browser microphone recording
- Direct canonical-transcript ingestion
- Optional `faster-whisper` ASR backend
- A common transcript schema with segment IDs and timestamps
- A replaceable `MemoryStrategy` interface
- Legacy strategies: `full_transcript`, `rolling_window`, and `append_only_structured`
- Latency-oriented policies: `token_sliding_window`, `rolling_summary`, `correction_aware_structured`, and `stable_prefix_ledger`
- Deterministic offline note generator for smoke tests
- OpenAI Responses API note generator with structured output
- JSON persistence for sessions, transcripts, run records, notes, and basic metrics
- Reproducible benchmark configuration and batch runner for canonical transcripts
- Per-run nested traces for memory, generation, and persistence stages
- Run manifests with configuration, input hashes, runtime environment, and completion status
- Token-budgeted context compilation with explicit overflow policies
- Pluggable approximate-regex and `tiktoken` token counters
- Token sliding-window and rolling-summary baselines
- Heuristic correction-aware fact state and append-only stable-prefix ledger
- Per-round prefix reuse, invalidation, and new-prefill estimates
- Deterministic evidence auditing and configurable quality rejection
- OpenAI-compatible streaming vLLM client with client-side TTFT and E2E timing
- Prometheus vLLM metric snapshots, optional local NVML sampling, and remote request-aligned GPU telemetry
- Hugging Face tokenizer adapter for served open-weight models
- A validated RunPod RTX 4090 deployment serving Qwen2.5-7B-Instruct
- Controlled warm-up/measured experiment suites with randomized condition order
- Automated CSV/JSON/Markdown aggregation, bootstrap intervals, and SVG figures
- Synchronized concurrency waves, tail-latency/throughput aggregation, and failure isolation
- A stateful latency-aware policy with hysteresis and offline signal replay
- A six-case synthetic factorial dataset spanning short/medium/long context and low/high correction frequency
- PriMock57 manual-transcript adapter and held-out GPU evaluation
- Fifty-three unit tests covering the pipeline, harness, policies, guardrails, datasets, experiments, analysis, and backend instrumentation

### Not implemented yet

- Real-time audio/VAD replay for PriMock57
- Model-assisted clinical fact extraction beyond the current transparent heuristic baseline
- Retrieval-based context policy
- Automatic evidence retrieval and note repair after a guardrail failure
- Multi-step streaming agent execution
- Explicit cache-disabled GPU control with verified effective settings
- Multi-case PriMock57 concurrency measurements and online adaptive-policy validation
- Independent semantic quality evaluation across the dataset

The current `append_only_structured` strategy is only a structured serialization baseline. It stores one observation per segment but does not yet extract entities, merge facts, or resolve corrections.

## Current pipeline

The existing pipeline performs one final generation after processing a transcript:

```text
Audio or transcript
        |
        v
ASR provider, if needed
        |
        v
CanonicalTranscript
        |
        v
MemoryStrategy.update(...)
        |
        v
ContextPackage
        |
        v
NoteGenerator
        |
        v
ClinicalNote + evidence map + run metrics
```

The implementation deliberately separates the memory strategy from transcription and note generation. This makes it possible to compare context policies while holding the dataset, model, decoding settings, and output schema fixed.

## Target architecture

The upgraded system has three major layers: the Context Manager, the Agent Harness, and the Systems Backend.

```text
                         MedMemory Harness

 Transcript events
        |
        v
+---------------------+        +--------------------------+
| Immutable event log |<-------| Dataset / streaming input|
+----------+----------+        +--------------------------+
           |
           v
+---------------------------------------------------------+
| Context Manager                                         |
|                                                         |
|  Fact/state updater     Recent-turn buffer               |
|  Correction graph      Summary store                    |
|  Retrieval index       Token-budget planner             |
|  Stable-prefix layout  Context policy                   |
+---------------------------+-----------------------------+
                            |
                            v
+---------------------------------------------------------+
| Agent Harness                                           |
|                                                         |
|  Replay scheduler       Executor                         |
|  Run manifest           Evidence auditor                |
|  Step/round controller  Repair and retry policy         |
|  Trace recorder         Evaluators                      |
+---------------------------+-----------------------------+
                            |
                            v
+---------------------------------------------------------+
| Systems Backend                                         |
|                                                         |
|  OpenAI adapter         vLLM adapter                    |
|  Token accounting       Latency instrumentation         |
|  GPU monitoring         KV/prefix-cache metrics         |
+---------------------------+-----------------------------+
                            |
                            v
              Note + evidence + trace + metrics
```

### Context Manager

The Context Manager owns the logical memory of a visit. It answers two different questions:

1. What does the system currently know?
2. Which subset and representation of that knowledge should be sent to the model now?

These questions must remain separate. The immutable event log preserves all original transcript segments, while the active state contains only the currently valid interpretation.

A correction-aware fact may look like this:

```json
{
  "fact_id": "fact_0018",
  "entity": "patient",
  "attribute": "diarrhea_duration",
  "value": "five days",
  "status": "active",
  "confidence": 0.98,
  "source_segment_ids": ["seg_0042"],
  "supersedes_fact_id": "fact_0007"
}
```

The older fact is retained for provenance but marked `superseded`. This prevents an early statement and its later correction from being presented as equally valid facts.

The Context Manager will eventually support several interchangeable policies:

- Full transcript
- Token-based sliding window
- Rolling summary plus recent turns
- Correction-aware structured state
- Retrieval from the immutable transcript
- Cache-aware adaptive hybrid

### Agent Harness

The harness is the control and experiment layer. It is not the language model and it is not the memory policy.

Its responsibilities are:

- Load a visit and replay transcript events in a deterministic order
- Run the same visit under different context policies
- Enforce token and step budgets
- Trigger model calls at configured checkpoints
- Record every input, output, state transition, and metric
- Audit generated claims against source evidence
- Retrieve additional evidence and retry when an audit fails
- Produce comparable dataset-level results

The target execution loop is:

```text
Manage -> Execute -> Audit -> Commit or Repair
```

- **Manage:** update state and compile a budgeted context package.
- **Execute:** generate or revise the requested note section.
- **Audit:** verify evidence IDs, corrections, negations, and unsupported claims.
- **Commit:** persist verified state and output.
- **Repair:** retrieve source segments and request a corrected output when necessary.

This loop turns the current one-shot LLM pipeline into a bounded, observable agent workflow.

### Systems Backend

The Systems Backend provides a common interface to hosted and local inference engines.

The OpenAI backend remains useful for quality experiments. A local vLLM backend is needed for direct systems measurements such as:

- Time to first token (TTFT)
- Prefill and decode latency
- Tokens per second
- Peak GPU memory
- KV-cache allocation and utilization
- Prefix-cache hit rate
- Cache eviction or recomputation
- Throughput under concurrency

Context length alone does not determine performance. A rolling summary may use fewer tokens but rewrite the beginning of the prompt on every round, reducing prefix-cache reuse. A stable-prefix layout may retain slightly more tokens while achieving lower prefill cost. The project will measure this trade-off instead of assuming that fewer prompt tokens always means lower systems cost.

## Core data flow

The upgraded pipeline processes a visit as a stream rather than only as a completed transcript.

```text
1. Receive one or more transcript segments.
2. Append them to the immutable event log.
3. Update the active fact state and correction graph.
4. Ask the context policy to build a package under a token budget.
5. Execute a note-update or final-note task.
6. Audit every generated claim and cited segment ID.
7. Commit valid output, or retrieve evidence and repair invalid output.
8. Record the complete trace and systems metrics.
9. Continue at the next configured transcript checkpoint.
```

## Implementation roadmap

The latency-oriented roadmap is ordered by dependency. Later phases must use the measurement and execution contracts established earlier.

### 1. Benchmark and tracing harness

**Status: implemented.**

The generic canonical-transcript benchmark now provides:

- JSON experiment configuration
- Batch execution over cases, strategies, and repetitions
- Input and configuration hashes
- Runtime and source-environment manifests
- Per-run result summaries
- Nested spans for memory, generation, persistence, and total pipeline latency
- Failure isolation so one failed run does not discard the experiment

Run the offline smoke benchmark with:

```bash
python3 scripts/run_benchmark.py --config configs/benchmark.example.json
```

The example explicitly selects the deterministic generator, so it does not use an API key. Each execution writes a unique directory under `results/`:

```text
manifest.json       Experiment configuration, hashes, environment, and status
runs.jsonl          One compact result summary per run
traces/<run>.json   Nested latency spans for one pipeline execution
```

### 2. Streaming transcript replay

**Status: deterministic virtual-time replay implemented.**

Completed transcripts can be replayed using:

- `all_at_once`
- fixed-size `segment_batches`
- fixed `time_windows`

Replay preserves segment order and records an emission span for every batch. It intentionally does not sleep in real time, so policy experiments remain fast and reproducible. Real audio pacing, VAD, and endpointing latency will be measured separately rather than mixed into virtual replay.

Example configuration:

```json
{
  "replay": {
    "mode": "segment_batches",
    "batch_size": 2
  }
}
```

### 3. Token-budgeted context interface

**Status: implemented.**

Replace segment-count and character-count assumptions with model-token accounting.

Deliverables:

- Tokenizer adapter
- Input and output token budgets
- Budget-aware context compilation
- Separate accounting for instructions, state, recent turns, and evidence
- Overflow, truncation, and budget-compliance tests

Every later context policy must obey this common resource contract.

Benchmark configuration example:

```json
{
  "tokenizer": {
    "kind": "regex"
  },
  "context_budget": {
    "max_input_tokens": 4096,
    "max_output_tokens": 1024,
    "reserved_instruction_tokens": 256,
    "overflow_policy": "drop_oldest"
  }
}
```

Supported overflow policies are `error`, `drop_oldest`, and `drop_newest`. A budgeted `full_transcript` run with a drop policy is explicitly marked as truncated; use `error` when the full-transcript baseline must remain semantically strict.

The dependency-free regex counter is suitable for tests and plumbing checks only and is recorded with `exact: false`. For OpenAI experiments, configure `tiktoken` with a recognized model mapping. If the model is unknown and the counter falls back to a generic encoding, it is also recorded as approximate. Later vLLM experiments must use the served model's native tokenizer.

### 4. Stable-prefix context policies

**Status: baseline policies and prefix-stability analysis implemented.**

Implement and compare policies whose prompt layout has an explicit cache-stability contract:

- Full transcript
- Token sliding window
- Rolling summary
- Correction-aware structured state
- Stable verified prefix plus append-only delta

Metrics will include token count and token churn between consecutive rounds. Correction status, provenance, and uncertainty belong to this phase because they determine which state can safely remain in the stable prefix.

Implemented strategy names:

```text
full_transcript
token_sliding_window
rolling_summary
correction_aware_structured
stable_prefix_ledger
```

`correction_aware_structured` renders only the resolved active state. It is compact, but changing an existing fact rewrites earlier prompt tokens. `stable_prefix_ledger` instead appends `ASSERTS`, `SUPERSEDES`, `CONFIRMS`, and `CONFLICTS` records without rewriting previous records. This produces a larger context but preserves a reusable prefix until budget truncation occurs.

The current fact extractor is intentionally transparent and limited. It recognizes medication-dose and duration patterns and otherwise preserves a segment as a generic observation. It is a controlled systems baseline, not a general clinical information-extraction model.

Every replay round now records:

```text
shared_prefix_tokens
invalidated_tokens
new_prefill_tokens
prefix_reuse_ratio
```

These are tokenizer-level estimates of prefix reuse. Direct KV-cache hits will be measured only after the vLLM backend is added.

### 5. Evidence and quality guardrails

**Status: deterministic audit and benchmark quality gate implemented; automatic repair remains for the later agent loop.**

Prevent latency optimization from silently degrading correctness.

Deliverables:

- Segment-ID validation
- Claim-to-evidence validation
- Superseded-fact and negation checks
- Unsupported-claim reporting
- Minimum quality thresholds for benchmark acceptance
- Retrieval and repair requests for failed audits (not yet implemented)

The implemented auditor checks:

- Common `claim` plus `segment_ids` evidence schema
- Evidence IDs exist in the source transcript
- Cited evidence was actually included in the generated context
- Claims have at least one valid citation
- Evidence precision and claim-coverage thresholds
- Superseded values do not remain in the final note
- Lexical negation is not silently removed, reported as a heuristic warning

Benchmark configuration supports report-only and strict modes:

```json
{
  "quality_guardrails": {
    "enabled": true,
    "fail_on_error": false,
    "min_evidence_precision": 1.0,
    "min_claim_coverage": 1.0,
    "check_superseded_values": true,
    "check_negation_preservation": true
  }
}
```

With `fail_on_error: false`, a run is retained as completed but its `audit.passed` value can be false. With `fail_on_error: true`, the run is marked `quality_rejected`; its run record and trace are still preserved for error analysis. Manifest counts distinguish execution failures from quality rejections.

The current auditor establishes structural and lexical evidence validity. It does not claim to prove that arbitrary natural-language evidence semantically entails a claim. That requires an independently validated semantic evaluator in a later experiment.

### 6. vLLM and GPU/KV instrumentation

**Status: 6A and 6B were validated on a RunPod RTX 4090. The 6C/6D GPU measurements include a configured cache-on run and a comparison run whose effective cache-off setting remains unverified.**

Add an OpenAI-compatible local backend and direct systems measurements:

- TTFT, prefill, decode, and end-to-end latency
- GPU memory sampling
- KV-cache allocation and utilization
- Prefix-cache hits and recomputation
- Warm-up versus measured runs
- Reproducible model and serving configuration

Actual GPU claims require a CUDA-capable NVIDIA environment. Non-CUDA estimates must be labeled as estimates.

Install the optional client/GPU dependencies:

```bash
pip install -r requirements-vllm.txt
```

Start vLLM on a CUDA machine, replacing the model name with the selected instruct model:

```bash
vllm serve <model-name> \
  --port 8001 \
  --enable-prefix-caching \
  --enable-request-id-headers
```

### 6C/6D controlled experiment workflow

The committed synthetic suite contains six deterministic cases: short, medium, and long conversations crossed with low and high correction frequency. Regenerate the entire suite with:

```bash
python3 scripts/generate_synthetic_suite.py \
  --output-dir examples/synthetic_suite
```

`configs/benchmark.vllm.stress.json` uses all six cases. The concurrency plan explicitly selects `medium_high_corrections` so the 12-condition load matrix does not silently expand sixfold.

With a cache-enabled vLLM server and GPU telemetry sidecar running on the configured ports:

```bash
python3 scripts/run_systems_experiments.py \
  --plan configs/systems_experiments.example.json
```

This creates separate warm-up and measured benchmark directories, randomizes the context-length condition order with a recorded seed, and preserves the declared deployment metadata. Warm-ups are excluded from analysis by default.

Prefix caching is a deployment setting. To measure the cache-disabled control, restart vLLM with the explicit disable flag supported by the pinned version, such as `--disable-prefix-caching`, and verify the effective setting before running the control. [vLLM engine arguments](https://docs.vllm.ai/en/stable/configuration/engine_args/)

```bash
python3 scripts/run_systems_experiments.py \
  --plan configs/systems_experiments.cache_off.example.json
```

Aggregate one suite or a parent directory containing multiple suites:

```bash
python3 scripts/analyze_results.py \
  --input results/systems \
  --output results/analysis
```

The analyzer emits flattened runs and group summaries in CSV/JSON, a Markdown report, bootstrap confidence intervals for median TTFT/E2E, and SVG latency, GPU, and quality-latency figures. See [Phase 6C/6D experiment protocol](docs/PHASE_6C_6D.md).

Copy and edit `configs/benchmark.vllm.example.json` so that `note_model` and the Hugging Face tokenizer model exactly match the served model, then run:

```bash
python3 scripts/run_benchmark.py --config configs/benchmark.vllm.example.json
```

The backend records two evidence levels:

- Per-request client timing: TTFT, E2E latency, streamed-content intervals, and estimated time per output token.
- Server-wide Prometheus delta: queue, prefill, decode, KV usage, prefix-cache queries/hits, token counters, and preemptions.

Prometheus deltas cover all server activity between two snapshots. They approximate a single request only when the server is otherwise idle. During concurrency experiments, aggregate server counters must be analyzed at workload level rather than attributed to individual requests.

Local NVML sampling is optional and only measures the machine running the benchmark client. Leave it disabled when the vLLM server is remote and use server-side telemetry instead.

For request-aligned GPU telemetry on a remote server, run the sidecar beside vLLM:

```bash
export MEDMEMORY_GPU_TELEMETRY_TOKEN='<random-token>'
python3 scripts/gpu_telemetry_server.py --host 127.0.0.1 --port 9400
```

Keep the sidecar bound to loopback and forward it over SSH:

```bash
ssh -N -L 9400:127.0.0.1:9400 root@<gpu-host> -p <ssh-port>
```

Then configure the benchmark client without placing the token in the benchmark JSON:

```bash
export MEDMEMORY_GPU_TELEMETRY_URL=http://127.0.0.1:9400/telemetry
export MEDMEMORY_GPU_TELEMETRY_TOKEN='<random-token>'
export MEDMEMORY_VLLM_API_KEY='<server-api-key>'
```

Alternatively set `vllm_gpu_telemetry_url` in the inference section. The sampler records wall-clock timestamps, GPU and memory utilization, VRAM, power, and temperature throughout each inference request. The full timeline is stored in the run record; peak and mean values are promoted to benchmark metrics.

### 7. Concurrency deployment experiments

**Status: the synthetic RTX 4090 concurrency study completed 270 requests with zero execution failures. The workload used one high-correction case.**

Evaluate steady-state and tail latency under multiple simultaneous streaming sessions.

Deliverables:

- Controlled concurrency levels
- P50, P95, and P99 latency
- Throughput and queue time
- Cold-start and warm-start separation
- GPU saturation, cache eviction, and OOM reporting
- Session isolation checks

The example plan covers three context policies at concurrency 1, 2, 4, and 8. Each wave uses a barrier so clients begin together; one failed request does not discard the remaining wave. GPU telemetry is sampled once per wave rather than once per concurrent request, avoiding monitoring-induced `nvidia-smi` load.

```bash
python3 scripts/run_concurrency_experiments.py \
  --plan configs/concurrency_experiments.example.json

python3 scripts/analyze_concurrency.py \
  --input results/concurrency \
  --output results/concurrency-analysis
```

Warm-up waves are excluded by default. Under concurrency, overlapping Prometheus deltas are server-scoped and must not be interpreted as per-request causal measurements.

### 8. Latency-aware adaptive policy

**Status: the controller processed 225 measured synthetic requests in offline signal replay and made zero strategy switches. Online outcomes remain unmeasured.**

Use measured signals to choose context dynamically under explicit quality constraints.

Candidate inputs include:

- Remaining token budget
- Fact importance and uncertainty
- Correction history
- Prefix stability and token churn
- Observed cache hit rate
- Queue delay, TTFT, and GPU memory pressure

The first implementation should use transparent rules or offline parameter optimization. Reinforcement learning is not required for the initial study.

The controller has `normal`, `pressure`, and `critical` states. It uses separate enter/recovery thresholds so small metric fluctuations do not cause rapid policy switching. Replay phase-7 request signals with:

```bash
python3 scripts/evaluate_adaptive_policy.py \
  --input results/concurrency/<suite>/requests.jsonl \
  --config configs/adaptive_policy.example.json \
  --output results/adaptive-replay
```

This replay validates deterministic decisions only. It cannot estimate the latency or quality of an action that was not actually executed; online controlled validation remains required.

## Evaluation plan

### Correctness metrics

- Clinical fact precision, recall, and F1
- Correction-resolution accuracy
- Negation accuracy
- Unsupported-claim rate
- Contradiction rate
- Evidence precision and recall
- Invalid evidence-ID rate

### Agent and harness metrics

- Audit pass rate
- Repair success rate
- Number of model calls and steps
- Retry count
- State drift
- Completion rate under a fixed budget

### Systems metrics

- Context and output tokens
- Token churn between rounds
- TTFT
- Prefill latency
- Time per output token
- End-to-end latency
- Peak GPU memory
- KV-cache utilization
- Prefix-cache hit rate
- Throughput and estimated cost

Results should be reported as paired comparisons on the same visits and as quality-cost Pareto frontiers, not only as a single average score.

## Proposed repository structure

The structure below describes the target organization. Some paths do not exist yet.

```text
app/
  context/
    base.py              # Context policy contract
    budget.py            # Token budget allocation
    tokenization.py      # Backend-aware token counters
    stability.py         # Prefix reuse and token-churn analysis
    facts.py             # Fact and correction schemas
    policies.py          # Baseline and adaptive policies
    retrieval.py         # Transcript evidence retrieval
    layout.py            # Stable-prefix prompt layout
  harness/
    replay.py            # Deterministic event replay
    runner.py            # Batch and streaming execution
    manifest.py          # Reproducibility metadata
    trace.py             # Per-step trace recording
  agents/
    executor.py          # Note update and generation
    auditor.py           # Evidence and contradiction checks
    repair.py            # Retrieval and revision flow
  backends/
    vllm.py              # Streaming OpenAI-compatible vLLM client
    vllm_metrics.py      # Prometheus parsing and deltas
    gpu.py               # Optional local NVML sampling
  evaluation/
    guardrails.py         # Deterministic evidence and quality checks
    grounding.py
    corrections.py
    quality.py
    aggregate.py
  metrics/
    latency.py
    gpu.py
    kv_cache.py
  memory/                # Existing baseline implementations
  domain.py
  pipeline.py
  storage.py
configs/
scripts/
tests/
data/
results/
```

## Current package architecture

The current implementation remains intentionally small:

```text
app/domain.py                Shared data classes
app/transcription.py         ASR provider adapters
app/context/budget.py        Input/output budgets and overflow handling
app/context/tokenization.py  Regex and tiktoken adapters
app/context/stability.py     Prefix reuse and invalidation metrics
app/context/facts.py         Append-only heuristic fact ledger
app/evaluation/guardrails.py Evidence validation and quality thresholds
app/backends/vllm.py         Streaming vLLM note generator
app/backends/vllm_metrics.py Prometheus metric snapshots and deltas
app/backends/gpu.py          Optional local NVML GPU sampler
app/harness/benchmark.py     Batch experiment runner
app/harness/replay.py        Deterministic transcript replay
app/harness/manifest.py      Reproducibility metadata
app/harness/trace.py         Nested latency traces
app/memory/base.py           MemoryStrategy contract
app/memory/strategies.py     Current baseline strategies
app/generation.py            Deterministic and OpenAI generators
app/pipeline.py              Current one-shot pipeline runner
app/storage.py               JSON session and run persistence
app/main.py                  FastAPI and WebSocket endpoints
```

## Quick start

```bash
cd <repository-directory>
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Open `http://127.0.0.1:8000`.

The base installation supports direct transcript ingestion. Audio transcription requires the optional ASR dependencies:

```bash
pip install -r requirements-asr.txt
MEDMEMORY_ASR_PROVIDER=faster-whisper uvicorn app.main:app --reload
```

Useful environment variables:

```text
MEDMEMORY_ASR_PROVIDER=unavailable|faster-whisper
MEDMEMORY_WHISPER_MODEL=small.en
MEDMEMORY_WHISPER_DEVICE=cpu
MEDMEMORY_WHISPER_COMPUTE_TYPE=int8
MEDMEMORY_NOTE_PROVIDER=auto|openai|vllm|deterministic
MEDMEMORY_NOTE_MODEL=<model-name>
MEDMEMORY_NOTE_REASONING_EFFORT=low
MEDMEMORY_VLLM_BASE_URL=http://127.0.0.1:8001/v1
MEDMEMORY_VLLM_API_KEY=EMPTY
MEDMEMORY_VLLM_METRICS_URL=http://127.0.0.1:8001/metrics
MEDMEMORY_VLLM_TIMEOUT_SECONDS=120
MEDMEMORY_VLLM_ENABLE_GPU_SAMPLING=false
MEDMEMORY_VLLM_GPU_DEVICE_INDEX=0
MEDMEMORY_GPU_TELEMETRY_URL=http://127.0.0.1:9400/telemetry
MEDMEMORY_GPU_TELEMETRY_TOKEN=<random-sidecar-token>
MEDMEMORY_GPU_TELEMETRY_INTERVAL_SECONDS=0.1
OPENAI_API_KEY=<project-api-key>
MEDMEMORY_DATA_DIR=<absolute-data-path>
```

Keep API keys outside source control.

## Current API

```text
GET  /api/health
POST /api/sessions
GET  /api/sessions/{session_id}
POST /api/sessions/{session_id}/transcript
POST /api/sessions/{session_id}/audio
WS   /api/sessions/{session_id}/live
POST /api/sessions/{session_id}/runs
GET  /api/sessions/{session_id}/runs/{run_id}
GET  /api/memory-strategies
```

## Current memory contract

Every existing strategy implements:

```python
initialize(session_id)
update(segments)
compile_context(task, budget=None, token_counter=None)
snapshot()
```

Calling `compile_context(task)` remains backward-compatible. Benchmark runs can additionally supply a `ContextBudget` and `TokenCounter`, and every strategy records the resulting token accounting in its `ContextPackage`.

## Run tests

```bash
python3 -m unittest discover -s tests -v
```

## Research boundaries

- Human PriMock57 transcripts should be used first to isolate context-management effects.
- ASR and diarization should be evaluated later as robustness conditions rather than mixed into the first memory experiment.
- Synthetic long-context and correction stress cases must be labeled as synthetic.
- Hosted-API latency cannot be presented as direct GPU or KV-cache measurement.
- Every generated clinical note requires clinician review; model output is not medical advice.
