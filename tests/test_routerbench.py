import csv
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from tool_router.routerbench import cascade_gate, frontier, run_study, zero_probability


class RouterBenchTests(unittest.TestCase):
    def test_frontier_interpolates_and_discards_dominated_points(self):
        budget, accuracy, area = frontier([(1., .5), (2., .6), (2., .75), (3., .7)], 1., 3.)

        np.testing.assert_allclose(budget, [1., 2., 3.])
        np.testing.assert_allclose(accuracy, [.5, .75, .75])
        self.assertAlmostEqual(area, .6875)

    def test_zero_router_uses_expected_accuracy_and_cost(self):
        correct = np.array([[1, 1], [0, 1], [0, 1], [0, 0]])
        costs = np.tile([1., 3.], (4, 1))

        result, feasible = zero_probability(correct, costs, .625)

        self.assertTrue(feasible)
        self.assertAlmostEqual(result["parameter"], .75)
        self.assertAlmostEqual(result["avg_cost_usd"], 2.5)

    def test_cascade_gates_read_schema_and_generated_calls(self):
        parameters = {"type": "dict", "required": ["count"], "properties": {"count": {"type": "integer"}}}
        task = {"tools": [{"name": "lookup", "parameters": parameters}]}
        invalid_type = {"calls": [{"lookup": {"count": True}}]}

        self.assertFalse(cascade_gate(task, invalid_type, "structure"))
        self.assertTrue(cascade_gate(task, invalid_type, "types"))
        self.assertTrue(cascade_gate(task, {"calls": [{"lookup": {}}]}, "structure"))
        self.assertFalse(cascade_gate(task, {"calls": [{"lookup": {"count": 2}}]}, "types"))
        self.assertTrue(cascade_gate(task, {"finish_reason": "length"}, "parse"))

    def test_study_keeps_runs_separate_and_summarizes_tolerances(self):
        tolerances = [0, .005, .01, .02]
        result = {"validation_target": .69, "summary": [{"method": "knn_query_b", "accuracy": .74}]}
        with TemporaryDirectory() as directory, patch("tool_router.routerbench.run_comparison", return_value=result) as run:
            out = Path(directory)
            study = run_study([], {"accuracy_tolerance": .01}, out, tolerances)
            with (out / "summary.csv").open(newline="") as summary:
                self.assertEqual([float(row["tolerance_pp"]) for row in csv.DictReader(summary)], [0, .5, 1, 2])
            self.assertEqual(study["primary"], "tol_0.01")
            self.assertEqual([args[2].name for args, _ in run.call_args_list], list(study["runs"]))
            self.assertEqual([args[1]["accuracy_tolerance"] for args, _ in run.call_args_list], tolerances)
