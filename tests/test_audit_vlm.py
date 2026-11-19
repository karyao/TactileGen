import importlib.util
import unittest
from pathlib import Path

from src.contracts import BarSeries, HorizontalBarChart, VerticalBarChart

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "audit_vlm.py"
spec = importlib.util.spec_from_file_location("audit_vlm", SCRIPT)
vlm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vlm)

TRUTH = {"orientation": "vertical", "categories": ["2000", "2001"], "axis_max": 10.0,
         "series": [{"name": "Exports", "values": [2.0, 5.0]},
                    {"name": "Imports", "values": [3.0, 0.0]}]}


def vertical(categories=("2000", "2001"), series=None):
    series = series or (BarSeries("Exports", (2.05, 5.0)), BarSeries("Imports", (3.0, 0.0)))
    return VerticalBarChart("plotqa/1.png", "Trade", "Year", "Value", tuple(categories),
                            tuple(series))


class ScoreChartTest(unittest.TestCase):
    def test_values_within_one_percent_of_the_axis_are_correct(self):
        result = vlm.score_chart(vertical(), TRUTH)
        self.assertTrue(result["correct"])
        self.assertAlmostEqual(result["max_err_frac"], 0.005)

    def test_series_are_paired_by_name_whatever_their_order(self):
        swapped = (BarSeries("Imports", (3.0, 0.0)), BarSeries("Exports", (2.0, 5.0)))
        self.assertTrue(vlm.score_chart(vertical(series=swapped), TRUTH)["correct"])

    def test_first_failed_check_is_the_reason(self):
        off = (BarSeries("Exports", (2.0, 6.0)), BarSeries("Imports", (3.0, 0.0)))
        self.assertEqual(vlm.score_chart(vertical(series=off), TRUTH)["reason"], "values_wrong")
        self.assertEqual(vlm.score_chart(vertical(categories=("2000", "2002")), TRUTH)["reason"],
                         "labels_wrong")
        renamed = (BarSeries("Exp", (2.0, 5.0)), BarSeries("Imports", (3.0, 0.0)))
        self.assertEqual(vlm.score_chart(vertical(series=renamed), TRUTH)["reason"], "series_wrong")
        self.assertEqual(vlm.score_chart(None, TRUTH),
                         {"returned": False, "correct": False, "reason": "no_chart"})

    def test_wrong_orientation_is_wrong(self):
        chart = HorizontalBarChart("plotqa/1.png", "Trade", "Value", "Year", ("2000", "2001"),
                                   (BarSeries("Exports", (2.0, 5.0)), BarSeries("Imports", (3.0, 0.0))))
        self.assertEqual(vlm.score_chart(chart, TRUTH)["reason"], "orientation_wrong")

    def test_series_without_visible_bars_counts_as_zeros(self):
        truth = {**TRUTH, "series": [TRUTH["series"][0], {"name": "Imports", "values": [0.0, 0.05]}]}
        chart = vertical(series=(BarSeries("Exports", (2.0, 5.0)),
                                 BarSeries("Imports", (), has_bars=False)))
        self.assertTrue(vlm.score_chart(chart, truth)["correct"])


class SelectTest(unittest.TestCase):
    def test_a_smaller_subset_is_part_of_a_larger_one(self):
        records = [{"type": t, "image_index": i} for i in range(40)
                   for t in ("vbar_categorical", "hbar_categorical")]
        original = vlm.audit._select
        vlm.audit._select = lambda annotations, types, limit, seed: records
        try:
            small = vlm.select(None, ["vertical", "horizontal"], 2000, 0, 3)
            large = vlm.select(None, ["vertical", "horizontal"], 2000, 0, 10)
        finally:
            vlm.audit._select = original
        self.assertEqual(len(small), 6)
        self.assertEqual(len(large), 20)
        self.assertTrue(all(r in large for r in small))


class ReparseTest(unittest.TestCase):
    def setUp(self):
        try:
            import src.baseline.vlm_response  # noqa: F401  on the VLM branch only
        except ImportError:
            self.skipTest("needs src.baseline.vlm_response")

    def test_end_of_turn_marker_after_the_json_is_removed(self):
        raw = ('```json\n{"chart_type":"vbar_categorical","title":"Test","x_axis_title":null,'
               '"y_axis_title":null,"categories":["A","B"],"series":[{"name":null,"values":[3,7]}]}'
               '\n```<end_of_turn>')
        chart = vlm._reparse(raw, Path("1.png"))
        self.assertEqual(chart.categories, ("A", "B"))
        self.assertEqual(chart.series[0].values, (3.0, 7.0))

    def test_other_bad_responses_stay_failures(self):
        self.assertIsNone(vlm._reparse('{"chart_type": <end_of_turn>', Path("1.png")))
        self.assertIsNone(vlm._reparse("not json", Path("1.png")))
        self.assertIsNone(vlm._reparse(None, Path("1.png")))


class PromptTest(unittest.TestCase):
    def setUp(self):
        try:
            import src.baseline.gemma as gemma
        except ImportError:
            self.skipTest("needs src.baseline.gemma")
        self.gemma = gemma
        self.addCleanup(vlm.use_prompt, "v1")

    def test_v2_shows_several_values_per_series(self):
        prompt = vlm.use_prompt("v2")
        self.assertIn('"values":[1,2,3]', prompt)
        self.assertIn("exactly one value per category", prompt)
        self.assertEqual(self.gemma.EXTRACTION_PROMPT, prompt)

    def test_v1_is_the_extractor_prompt(self):
        vlm.use_prompt("v2")
        self.assertIn('"values":[1]}]}', vlm.use_prompt("v1"))


class FallbackTest(unittest.TestCase):
    def test_gemma_is_used_only_when_the_pipeline_blocks(self):
        self.assertTrue(vlm.combine(pipeline_built=False, pipeline_correct=False, vlm_correct=True))
        self.assertFalse(vlm.combine(pipeline_built=True, pipeline_correct=False, vlm_correct=True))
        self.assertTrue(vlm.combine(pipeline_built=True, pipeline_correct=True, vlm_correct=False))


if __name__ == "__main__":
    unittest.main()
