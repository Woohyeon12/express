"""Exercise public solver APIs using the standard library only."""

import json
import unittest
from pathlib import Path

from solver import (
    Driver,
    Order,
    SolverParams,
    evaluate_schedule,
    load_drivers,
    load_orders,
    optimize_schedule,
)


class ScheduleTests(unittest.TestCase):
    def setUp(self):
        self.order = Order("A", 1, 1, 4, 5, 2)
        self.driver = Driver("X", 1, 1, 2)

    def test_route_distance_and_delivery(self):
        route = optimize_schedule([self.order], [self.driver])
        actual = evaluate_schedule([self.order], [self.driver], route)
        self.assertEqual((actual.delivered_orders, actual.makespan), (1, 5.0))

    def test_empty(self):
        self.assertEqual(evaluate_schedule([], [], {}).delivered_orders, 0)

    def test_ambiguous_or_infeasible_inputs(self):
        for orders, drivers in (
            ([self.order] * 2, [self.driver]),
            ([self.order], [self.driver] * 2),
            ([self.order], []),
            ([self.order], [Driver("X", 1, 1, 1)]),
            ([Order("", 1, 1, 4, 5, 1)], [self.driver]),
            ([Order("A", 1, 1, 4, 5, 0)], [self.driver]),
        ):
            with (
                self.subTest(orders=orders, drivers=drivers),
                self.assertRaises(ValueError),
            ):
                optimize_schedule(orders, drivers)

    def test_no_silent_unknown_routes_or_bad_actions(self):
        for schedule in (
            {"X": ["P:A", "D:A"], "ghost": []},
            {"X": [1]},
            {"X": "P:A"},
            {"X": ["D:A"]},
            {"X": ["P:A"]},
        ):
            with self.subTest(schedule=schedule), self.assertRaises(ValueError):
                evaluate_schedule([self.order], [self.driver], schedule)

    def test_parameter_types_and_bounds(self):
        for config in (
            {"driver_lookahead": 0},
            {"multi_start_count": 1.5},
            {"shuffle_driver_order": "false"},
            {"cluster_size_scale_base": float("nan")},
            {"cluster_size_scale_base": 0},
            {"recluster_interval": -1},
        ):
            with self.subTest(config=config), self.assertRaises(ValueError):
                SolverParams.from_dict(config)
        self.assertEqual(
            SolverParams.from_dict(SolverParams().to_dict()), SolverParams()
        )

    def test_reference_solution(self):
        root = Path(__file__).resolve().parents[1]
        SolverParams.from_dict(json.loads((root / "best_params.json").read_text()))
        orders = load_orders(root / "orders.csv")
        drivers = load_drivers(root / "delivers.csv")
        plan = json.loads((root / "submission.json").read_text())
        result = evaluate_schedule(orders, drivers, plan)
        self.assertEqual(result.delivered_orders, len(orders))
        expected = json.loads((root / "metrics.json").read_text())
        self.assertAlmostEqual(result.makespan, expected["makespan"], places=4)
        self.assertAlmostEqual(
            result.total_distance, expected["total_distance"], places=4
        )
