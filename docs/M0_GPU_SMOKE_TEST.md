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
     openai/gpt-oss-20b --tool-call-parser openai --reasoning-parser openai_gptoss --enable-auto-tool-choice --enable-prefix-caching --max-model-len 32768 --gpu-memory-utilization 0.92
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
