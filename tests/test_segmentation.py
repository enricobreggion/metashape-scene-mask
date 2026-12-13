import unittest
from types import SimpleNamespace

from scene_mask.segmentation import Prepared, Segmenter


class BatchRecoveryTests(unittest.TestCase):
    def model(self, device="cuda", error="CUDA out of memory"):
        model = Segmenter.__new__(Segmenter)
        model.device = device
        model.batch_size = 2 if device == "cuda" else 1
        model.calls = []
        model.clears = 0

        def forward(items):
            model.calls.append(len(items))
            if len(items) > 1 or device == "cpu":
                raise RuntimeError(error)
            return ["mask"]

        def clear():
            model.clears += 1

        model._forward, model.release_cache = forward, clear
        return model

    def inputs(self):
        return [
            Prepared(
                {"pixels": SimpleNamespace(shape=(1, 3, 4, 4), dtype="float32")},
                4,
                (0, 0, 4, 4),
                (4, 4),
            )
        ] * 2

    def test_gpu_memory_failure_reduces_batch_without_changing_inputs(self):
        model = self.model()
        self.assertEqual(model.predict_many(self.inputs()), ["mask", "mask"])
        self.assertEqual(model.calls, [2, 1, 1])
        self.assertEqual(model.clears, 1)

    def test_programming_errors_are_not_hidden_as_batch_retries(self):
        model = self.model(error="Tensor shape mismatch")
        with self.assertRaisesRegex(RuntimeError, "shape mismatch"):
            model.predict_many(self.inputs())
        self.assertEqual(model.calls, [2])

    def test_cpu_oom_does_not_retry_in_the_same_process(self):
        model = self.model(device="cpu", error="out of memory")
        with self.assertRaises(RuntimeError):
            model.predict_many(self.inputs())
        self.assertEqual(model.calls, [1])
