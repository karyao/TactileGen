"""Logging contract shared by the app collector and chart CLI."""

import io
import logging
import unittest

from src.diagnostics.pipeline_logging import PipelineRunLog
from src.diagnostics.tracking import AnalysisDiagnostics


class PipelineLoggingTests(unittest.TestCase):
    def setUp(self):
        self.stream = io.StringIO()
        self.logger = logging.Logger("pipeline-test")
        handler = logging.StreamHandler(self.stream)
        handler.setFormatter(logging.Formatter("%(levelname)s %(message)s"))
        self.logger.addHandler(handler)
        self.run = PipelineRunLog(self.logger, "test-run")

    def test_unexpected_stage_failure_has_one_traceback_and_run_context(self):
        def fail():
            raise RuntimeError("model unavailable")

        with self.assertRaisesRegex(RuntimeError, "model unavailable"):
            self.run.stage("detection", fail)
        output = self.stream.getvalue()
        self.assertIn("[run test-run] stage=detection outcome=failed", output)
        self.assertEqual(output.count("Traceback (most recent call last)"), 1)
        self.assertTrue(self.run.failure_logged)

    def test_expected_blocker_has_no_traceback(self):
        def block():
            raise ValueError("unclear chart")

        with self.assertRaisesRegex(ValueError, "unclear chart"):
            self.run.stage("reconstruction", block, blocked_errors=(ValueError,))
        output = self.stream.getvalue()
        self.assertIn("stage=reconstruction outcome=blocked", output)
        self.assertNotIn("Traceback", output)

    def test_app_collector_keeps_stage_traceback_without_duplicate_exception(self):
        collector = AnalysisDiagnostics(settings={})
        try:
            with collector.stage("ocr"):
                raise RuntimeError("engine unavailable")
        except RuntimeError as exc:
            collector.fail(exc)
        self.assertEqual(len(collector.record["exceptions"]), 1)
        evidence = collector.record["exceptions"][0]
        self.assertEqual(evidence["stage"], "ocr")
        self.assertIn("RuntimeError: engine unavailable", evidence["traceback"])


if __name__ == "__main__":
    unittest.main()
