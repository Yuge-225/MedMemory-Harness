import time
import unittest

from app.backends.gpu import RemoteGPUTelemetrySampler


class RemoteGPUTelemetrySamplerTests(unittest.TestCase):
    def test_collects_request_aligned_timeline_and_aggregates(self):
        calls = 0

        def fetcher():
            nonlocal calls
            calls += 1
            return {
                "captured_at_unix_ns": 1000 + calls,
                "gpus": [
                    {
                        "index": 0,
                        "uuid": "GPU-test",
                        "gpu_utilization_percent": 10 * calls,
                        "memory_utilization_percent": 20,
                        "memory_used_mib": 1024 + calls,
                        "memory_total_mib": 24576,
                        "power_draw_watts": 100 + calls,
                        "temperature_celsius": 40 + calls,
                    }
                ],
            }

        sampler = RemoteGPUTelemetrySampler(
            "http://telemetry.test/telemetry",
            interval_seconds=0.005,
            fetcher=fetcher,
        )
        with sampler:
            time.sleep(0.018)
        result = sampler.result()

        self.assertTrue(result["available"])
        self.assertGreaterEqual(result["samples"], 2)
        self.assertEqual(result["source"], "remote_http_sidecar")
        self.assertGreater(result["peak_gpu_utilization_percent"], 0)
        self.assertEqual(len(result["timeline"]), result["samples"])
        self.assertIn("server_captured_at_unix_ns", result["timeline"][0])


if __name__ == "__main__":
    unittest.main()
