# M0: gpt-oss-20b GPU Smoke Test

Goal: confirm, on the GPU used for all experiments, that vLLM serving `openai/gpt-oss-20b` supports what the scribe strategies need: streaming, schema-constrained JSON, tool calls, a working reasoning-effort setting, and prefix caching. Then replay one PriMock57 visit with all five strategies.

Expected cost: about one hour of one GPU (an RTX 4090 is roughly USD 0.35–1.15/hour on RunPod; check the console).

## What the vLLM recipe says, and what is unverified

From the [vLLM gpt-oss-20b recipe](https://recipes.vllm.ai/openai/gpt-oss-20b):

- Requires vLLM >= 0.10.1. Launch flags for tool calling and reasoning: `--tool-call-parser openai --reasoning-parser openai_gptoss --enable-auto-tool-choice`.
- The model loads in about 16 GB of VRAM.
- Listed GPUs are H100/H200/B200 (plus AMD and Intel). **The RTX 4090 (Ada, compute capability 8.9) is not listed.** Third-party reports say MXFP4 runs on Ampere/Ada through fallback kernels; this test is how we find out.
- The recipe selects reasoning level through the system prompt (`Reasoning: high`). It does not say whether the `reasoning_effort` request field works in Chat Completions, which streaming field carries reasoning text, or whether `response_format` JSON schemas work. The smoke test checks all three.

## 1. Start the server on RunPod

1. Create a **Network Volume** (30 GB is enough) in the same region as the GPU, so model weights are downloaded once.
2. Deploy a pod:
   - GPU: 1 x RTX 4090
   - Image: `vllm/vllm-openai` with an explicit version tag (pick the newest tag on Docker Hub and write it down; do not use `latest`, so the experiment can be reproduced)
   - Volume mounted at `/workspace`
   - Exposed HTTP port: `8000`
   - Environment variables:
     - `HF_HOME=/workspace/hf`
     - `VLLM_API_KEY=<a long random string>` (store it as a RunPod secret; the server then requires it)
   - Container start command (arguments to `vllm serve`):

     ```text
     openai/gpt-oss-20b --tool-call-parser openai --reasoning-parser openai_gptoss --enable-auto-tool-choice --enable-prefix-caching --enable-prompt-tokens-details --max-model-len 32768 --gpu-memory-utilization 0.92
     ```

3. Open the pod logs and wait for the server to report it is listening on port 8000. Record:
   - the vLLM version printed at startup
   - the KV cache capacity line (it contains `KV cache`, for example `GPU KV cache size: N tokens`)
   - any warning mentioning `MXFP4`, `Marlin` or `fallback`

If the model fails to load with an MXFP4 or compute-capability error, stop the pod and repeat on an **H100** (listed by the recipe). Record that the 4090 did not work; it changes the cost per visit in the report.

## 2. Run the smoke test from your Mac

The pod's public URL is `https://<pod-id>-8000.proxy.runpod.net`.

```bash
cd ~/Desktop/MedMemory-Harness
export MEDMEMORY_VLLM_API_KEY='<the VLLM_API_KEY value>'
python3 scripts/smoke_gpt_oss.py --base-url https://<pod-id>-8000.proxy.runpod.net/v1 --verbose
```

It takes a few minutes and writes `results/smoke/<time>.json`.

| Check | Passes when |
|---|---|
| models | `openai/gpt-oss-20b` is listed |
| stream | content streams; the report lists the delta and usage field names the server sends |
| reasoning | `low` and `high` produce clearly different amounts of reasoning, through the request field or the system prompt |
| note_schema | 3/3 schema-constrained SOAP notes parse and cite only real segment IDs |
| note_no_schema | the same without `response_format` (fallback path) |
| ops_schema | 3/3 S2 operation lists parse; the report shows whether the correction became an UPDATE of `f_0001` and whether fever was recorded as denied |
| tools | 3/3 agent steps return known tool names with valid JSON arguments |
| prefix_cache | the second identical long prompt reports cached tokens or reaches its first token clearly faster |

## 3. Replay one visit with all strategies

```bash
run_dir=$(mktemp -d)
dataset_rev=cd2ac707ad03cb4d2531f4ec6b90c659bf4357c5
GIT_LFS_SKIP_SMUDGE=1 git clone --no-checkout https://github.com/babylonhealth/primock57.git "$run_dir/source"
GIT_LFS_SKIP_SMUDGE=1 git -C "$run_dir/source" checkout --detach "$dataset_rev"
python3 scripts/prepare_primock57.py --dataset "$run_dir/source" --revision "$dataset_rev" \
  --base-config configs/benchmark.runpod.formal.json --output "$run_dir/pm57"

python3 scripts/run_replay.py --llm openai \
  --base-url https://<pod-id>-8000.proxy.runpod.net/v1 --model openai/gpt-oss-20b \
  --strategies s0_post,s0_full,s1_rolling,s2_facts,s3_agent \
  "$run_dir/pm57/transcripts/day1_consultation09.json"
```

Add `--reasoning-via system` if the smoke test showed that only the system-prompt line changes reasoning, and `--no-schema` if `note_schema` failed but `note_no_schema` passed.

This is a single visit through a proxy, so its latencies are not results. It shows whether every strategy completes, how many updates fail, and what the notes look like.

## 4. Stop the pod

Stop or terminate the pod when finished. The network volume keeps the weights (it is billed separately while it exists).

## 5. What to bring back

- `results/smoke/<time>.json`
- the `results/scribe/<run_id>/` directory from step 3
- the vLLM version, image tag, KV cache line and any MXFP4 warnings from the pod log

## Decisions that depend on the result

| Observation | Action |
|---|---|
| Model does not load on the 4090 | Use an H100 for all experiments; update the cost section of the plan |
| Only the system-prompt line changes reasoning | Run every experiment with `--reasoning-via system` |
| Schema checks fail, no-schema passes | Run with `--no-schema` and count JSON failures as a metric |
| Tool checks fail | Investigate the tool parser and vLLM version before S3 experiments |
| No cached tokens and no speed-up | Check that prefix caching is enabled; the cache metrics in the report are then unavailable |
| S2 does not produce the UPDATE | Revise the extraction prompt before M4 |

## Result of the first run (2026-12-09)

Setup: 1 x RTX 4090 (24 GB) on RunPod, image `vllm/vllm-openai:v0.34.0`, the start command above without `--enable-prompt-tokens-details`, `--api-key` set, no network volume. The server was ready about 9 minutes after deploy (image pull, 13-file weight download, load).

Pod log:

- `Using MARLIN Mxfp4 MoE backend`: the 4090 runs MXFP4 through the Marlin kernel. The model loads.
- `GPU KV cache size: 217,321 tokens, Maximum concurrency for 32,768 tokens per request: 6.63x`.
- Warning at start: `Auto-initialization of reasoning token IDs failed`. It had no visible effect: reasoning arrives in its own `reasoning` delta field.

Client note: the RunPod HTTP proxy returns 403 for Python's default `Python-urllib` user agent. The client now sends `User-Agent: MedMemory-Scribe/1`.

Smoke test: 8/8 checks passed.

| Check | Finding |
|---|---|
| stream | Delta keys `content`, `reasoning`, `role`; usage includes `reasoning_tokens` |
| reasoning | The `reasoning_effort` parameter works (low: 24 reasoning tokens, high: 267). The system-prompt line does not change reasoning. Use `--reasoning-via param` |
| note_schema / note_no_schema | 3/3 each; all citations valid; the "3 days → 1 week" correction is applied |
| ops_schema | 3/3; UPDATE of `f_0001` to 1 week and fever denied |
| tools | 3/3; valid tool name and JSON arguments (the model chose `fact_add` for "burning" with attribute `onset`) |
| prefix_cache | Second identical request: TTFT 689 ms → 239 ms. `cached_tokens` is not reported without `--enable-prompt-tokens-details`, now added to the start command |

Replay of PriMock57 `day1_consultation09` (about 9 minutes, gpt-oss-20b, reasoning low, default trigger). One visit only: these numbers show the system works end to end. They are not a benchmark.

| Metric | S0-post | S0 | S1 | S2 | S3 |
|---|---|---|---|---|---|
| LLM calls | 1 | 20 | 20 | 37 | 61 |
| Prompt tokens | 2,962 | 35,433 | 25,293 | 39,500 | 98,478 |
| Reasoning tokens | 13 | 265 | 1,846 | 4,301 | 9,835 |
| Tick wall p50 / p95 (s) | 3.5 | 2.2 / 3.2 | 3.7 / 6.7 | 3.4 / 5.5 | 3.3 / 10.8 |
| Kept-up ratio | n/a | 0.95 | 0.89 | 0.89 | 0.89 |
| Draft lag p50 (s) | 266 | 12.8 | 14.3 | 14.7 | 14.3 |
| Note ready after visit end (s) | 3.5 | 3.1 | 7.1 | 0.6 | 0.5 |
| Final sentences | 20 | 20 | 63 | 22 | 8 |

No tick failed, and every final sentence carries a valid citation. S3: 3.05 steps per tick, 54 tool calls, 0 tool errors; ended by `done` 12 times, without a tool call 7 times, at the step cap once.

Quality observations (read by hand, to be measured in M4):

- S1 grows without pruning (63 sentences, including filler such as "Patient reports hearing the doctor").
- S2 renders facts as fragments ("Antibiotic dose: 1 tablet twice daily") and has no assessment section.
- S3 is short (8 sentences), has no assessment section, and cites the doctor's summary (`d082`) for symptoms the patient reported earlier.

Decisions taken: keep the RTX 4090; use `--reasoning-via param`; keep schema-constrained output; add `--enable-prompt-tokens-details`.

