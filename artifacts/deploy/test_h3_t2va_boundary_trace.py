from contextlib import ExitStack
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from artifacts.deploy.h3_t2va_boundary_trace import BoundaryTrace, open_trace


class TraceTest(unittest.TestCase):
    def setUp(self):
        self.stream = io.StringIO()
        self.fences = []
        self.trace = BoundaryTrace(self.stream, 3, lambda: self.fences.append(True))

    def states(self):
        return [(x["boundary"], x["state"]) for x in map(json.loads, self.stream.getvalue().splitlines())]

    def test_host_return_is_distinct_from_device_ready(self):
        with self.trace.span("enqueue"):
            self.assertEqual(self.states(), [("enqueue", "enter")])
        with self.trace.span("fenced", fence=True):
            self.assertFalse(self.fences)
        self.assertEqual(self.states(), [("enqueue", "enter"), ("enqueue", "returned"),
                                        ("fenced", "enter"), ("fenced", "returned"), ("fenced", "ready")])
        self.assertEqual(self.fences, [True])

    def test_records_fence_failure_and_does_not_mark_ready(self):
        def fence():
            raise TimeoutError("private detail")
        self.trace.synchronize = fence
        with self.assertRaises(TimeoutError):
            with self.trace.span("launch", fence=True):
                pass
        self.assertEqual(self.states(), [("launch", "enter"), ("launch", "returned"), ("launch", "error")])
        self.assertNotIn("private detail", self.stream.getvalue())

    def test_returns_original_object_and_restores_method_on_failure(self):
        result = object()

        class Module:
            def forward(self, n, *, flag):
                if not flag or n != 42:
                    raise ValueError("test")
                return result

        layer = Module()
        checked = []
        with self.assertRaises(ValueError), ExitStack() as reset:
            self.trace.watch(reset, layer, "forward", "layer", observe=checked.append)
            self.assertIs(layer.forward(42, flag=True), result)
            layer.forward(1, flag=False)
        self.assertEqual(checked, [result])
        self.assertNotIn("forward", vars(layer))
        self.assertIs(layer.forward(42, flag=True), result)

    def test_requires_new_trace_file(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "rank1.jsonl"
            with open_trace(path, 1, lambda: None) as trace:
                trace.emit("test", "enter")
                self.assertEqual(json.loads(path.read_text())["rank"], 1)
            with self.assertRaises(FileExistsError):
                with open_trace(path, 1, lambda: None):
                    pass
