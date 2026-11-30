import json
import unittest
from unittest.mock import patch

from app.backends.vllm import VLLMNoteGenerator
from app.backends.vllm_metrics import (
    PrometheusSnapshot,
    VLLMMetricsClient,
    parse_prometheus_text,
)
from app.domain import ContextPackage
from app.generation import StructuredOutputError


class PrometheusMetricsTests(unittest.TestCase):
    def test_metrics_client_sends_explicit_user_agent(self):
        class Response:
            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, traceback):
                return None

            def read(self):
                return b"vllm:num_requests_running 0\n"

        with patch("urllib.request.urlopen", return_value=Response()) as urlopen:
            VLLMMetricsClient("https://vllm.test/metrics").snapshot()

        request = urlopen.call_args.args[0]
        self.assertEqual(request.get_header("User-agent"), "MedMemory-vLLM-Benchmark/1")

    def test_parser_aggregates_labeled_samples(self):
        snapshot = parse_prometheus_text(
            """
# HELP vllm:kv_cache_usage_perc KV cache usage
vllm:kv_cache_usage_perc{model_name="a"} 0.25
vllm:kv_cache_usage_perc{model_name="b"} 0.75
vllm:prefix_cache_queries{model_name="a"} 10
vllm:prefix_cache_hits{model_name="a"} 4
vllm:time_to_first_token_seconds_sum{model_name="a"} 1.5
"""
        )
        self.assertEqual(snapshot.get("vllm:kv_cache_usage_perc"), 1.0)
        self.assertEqual(snapshot.average("vllm:kv_cache_usage_perc"), 0.5)
        self.assertEqual(snapshot.get("vllm:prefix_cache_queries"), 10.0)

    def test_delta_computes_prefix_hit_rate_and_gauge(self):
        before = PrometheusSnapshot(
            captured_at_ns=0,
            samples={
                "vllm:prefix_cache_queries": 10.0,
                "vllm:prefix_cache_hits": 4.0,
                "vllm:kv_cache_usage_perc": 0.2,
            },
        )
        after = PrometheusSnapshot(
            captured_at_ns=1_000_000_000,
            samples={
                "vllm:prefix_cache_queries": 20.0,
                "vllm:prefix_cache_hits": 14.0,
                "vllm:kv_cache_usage_perc": 0.5,
            },
        )

        delta = VLLMMetricsClient.delta(before, after)

        self.assertEqual(delta["prefix_cache_queries"], 10.0)
        self.assertEqual(delta["prefix_cache_hits"], 10.0)
        self.assertEqual(delta["prefix_cache_hit_rate"], 1.0)
        self.assertEqual(delta["kv_cache_usage_after"], 0.5)


class _FakeMetricsClient:
    def __init__(self):
        self.calls = 0

    def safe_snapshot(self):
        self.calls += 1
        if self.calls == 1:
            return (
                PrometheusSnapshot(
                    captured_at_ns=0,
                    samples={
                        "vllm:prefix_cache_queries": 0.0,
                        "vllm:prefix_cache_hits": 0.0,
                    },
                ),
                None,
            )
        return (
            PrometheusSnapshot(
                captured_at_ns=2_000_000,
                samples={
                    "vllm:prefix_cache_queries": 20.0,
                    "vllm:prefix_cache_hits": 15.0,
                    "vllm:kv_cache_usage_perc": 0.4,
                },
            ),
            None,
        )


class _FakeSampler:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        return None

    def result(self):
        return {
            "available": True,
            "samples": 2,
            "peak_used_bytes": 1024,
        }


class VLLMNoteGeneratorTests(unittest.TestCase):
    def test_stream_transport_sends_explicit_user_agent(self):
        class Response:
            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, traceback):
                return None

            def __iter__(self):
                return iter([b"data: [DONE]\n"])

        generator = VLLMNoteGenerator(
            base_url="https://vllm.test/v1",
            model="test-model",
        )
        with patch("urllib.request.urlopen", return_value=Response()) as urlopen:
            list(generator._http_stream({"model": "test-model"}))

        request = urlopen.call_args.args[0]
        self.assertEqual(request.get_header("User-agent"), "MedMemory-vLLM-Benchmark/1")

    def test_streaming_generator_records_timing_usage_metrics_and_gpu(self):
        captured_payload = {}
        output = {
            "subjective": "Patient reports cough.",
            "objective": "",
            "assessment": "",
            "plan": "",
            "evidence_map": [
                {"claim": "Patient reports cough.", "segment_ids": ["seg_0000"]}
            ],
        }
        encoded = json.dumps(output)

        def transport(payload):
            captured_payload.update(payload)
            midpoint = len(encoded) // 2
            yield {"choices": [{"delta": {"content": encoded[:midpoint]}}]}
            yield {
                "choices": [
                    {
                        "delta": {"content": encoded[midpoint:]},
                        "finish_reason": "stop",
                    }
                ]
            }
            yield {
                "choices": [],
                "usage": {
                    "prompt_tokens": 30,
                    "completion_tokens": 20,
                    "total_tokens": 50,
                },
            }

        generator = VLLMNoteGenerator(
            base_url="http://vllm.test/v1",
            model="test-model",
            transport=transport,
            metrics_client=_FakeMetricsClient(),
            enable_gpu_sampling=True,
            gpu_sampler_factory=_FakeSampler,
        )
        context = ContextPackage(
            session_id="session",
            strategy="stable_prefix_ledger",
            task="generate_soap_note",
            context_text="Patient: cough [seg_0000]",
            evidence_segments=["seg_0000"],
            token_accounting={"max_output_tokens": 128},
        )

        note = generator.generate(context)
        metadata = generator.run_metadata()

        self.assertEqual(note.subjective, "Patient reports cough.")
        self.assertTrue(captured_payload["stream"])
        self.assertEqual(captured_payload["max_tokens"], 128)
        self.assertEqual(captured_payload["structured_outputs"]["json"]["type"], "object")
        self.assertEqual(metadata["finish_reason"], "stop")
        self.assertEqual(metadata["usage"]["completion_tokens"], 20)
        self.assertEqual(metadata["client_timing"]["content_chunks"], 2)
        self.assertIsNotNone(metadata["client_timing"]["ttft_ms"])
        self.assertEqual(metadata["server_metrics"]["prefix_cache_hit_rate"], 0.75)
        self.assertEqual(metadata["gpu"]["peak_used_bytes"], 1024)
        self.assertIn(
            "Allowed evidence segment IDs: seg_0000",
            captured_payload["messages"][1]["content"],
        )
        self.assertEqual(
            captured_payload["structured_outputs"]["json"]["properties"][
                "evidence_map"
            ]["maxItems"],
            4,
        )
        self.assertEqual(
            captured_payload["structured_outputs"]["json"]["properties"][
                "evidence_map"
            ]["items"]["properties"]["segment_ids"]["items"]["enum"],
            ["seg_0000"],
        )

    def test_truncated_json_retains_request_metrics(self):
        def transport(payload):
            yield {
                "choices": [
                    {
                        "delta": {"content": '{"subjective":"partial'},
                        "finish_reason": "length",
                    }
                ]
            }
            yield {
                "choices": [],
                "usage": {
                    "prompt_tokens": 30,
                    "completion_tokens": 16,
                    "total_tokens": 46,
                },
            }

        generator = VLLMNoteGenerator(
            base_url="http://vllm.test/v1",
            model="test-model",
            transport=transport,
            metrics_client=_FakeMetricsClient(),
            enable_gpu_sampling=True,
            gpu_sampler_factory=_FakeSampler,
        )
        context = ContextPackage(
            session_id="session",
            strategy="full_transcript",
            task="generate_soap_note",
            context_text="[segment_id=seg_0000] Patient: cough",
            evidence_segments=["seg_0000"],
            token_accounting={"max_output_tokens": 16},
        )

        with self.assertRaises(StructuredOutputError) as caught:
            generator.generate(context)

        metadata = generator.run_metadata()
        self.assertEqual(caught.exception.failure_class, "output_truncated")
        self.assertEqual(metadata["finish_reason"], "length")
        self.assertEqual(metadata["usage"]["completion_tokens"], 16)
        self.assertIsNotNone(metadata["client_timing"]["ttft_ms"])
        self.assertEqual(metadata["gpu"]["peak_used_bytes"], 1024)
        self.assertFalse(metadata["structured_output"]["json_valid"])
        self.assertEqual(
            metadata["structured_output"]["failure_class"], "output_truncated"
        )


if __name__ == "__main__":
    unittest.main()
