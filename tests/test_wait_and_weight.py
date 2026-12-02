"""
Automated Unit & Integration Tests for Phase 6 Wait and Weight Method Simulation
"""

import copy
import csv
import json
import math
import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.wait_and_weight import (
    calculate_ww_target_dpp,
    simulate_wait_and_weight,
    run_phase6_pipeline,
)
from src.drillers_method import (
    calculate_circ2_target_dpp,
    simulate_drillers_method,
)


class TestPhase6WaitAndWeight(unittest.TestCase):
    def setUp(self):
        self.base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        self.scen_a_path = os.path.join(self.base_dir, "data", "base_well_data.json")
        self.scen_b_path = os.path.join(self.base_dir, "data", "scenario_B_high_underbalance.json")
        self.geom_path = os.path.join(self.base_dir, "data", "well_geometry.csv")

        with open(self.scen_a_path, "r", encoding="utf-8") as f:
            self.scen_a_data = json.load(f)
        with open(self.scen_b_path, "r", encoding="utf-8") as f:
            self.scen_b_data = json.load(f)
        with open(self.geom_path, "r", encoding="utf-8") as f:
            self.geom_rows = list(csv.DictReader(f))

    def test_single_circulation_stroke_accounting_and_influx_milestones(self):
        """
        Verify Wait and Weight uses ONE continuous cumulative stroke counter (0 to 6937),
        Phase A = 1871 strokes (62.3667 min), Phase B = 5066 additional strokes (168.8667 min),
        and influx leading edge arrives at 6817 (Scenario A) and 6737 (Scenario B).
        """
        sum_a, sched_a = simulate_wait_and_weight(self.scen_a_data, self.geom_rows)
        sum_b, sched_b = simulate_wait_and_weight(self.scen_b_data, self.geom_rows)

        # Scenario A benchmarks
        self.assertAlmostEqual(sum_a.kill_mud_weight_ppg, 10.5769, places=4)
        self.assertAlmostEqual(sum_a.icp_psi, 750.0, places=2)
        self.assertAlmostEqual(sum_a.fcp_psi, 475.96, places=2)
        self.assertEqual(sum_a.phase_a_surface_to_bit_strokes, 1871)
        self.assertAlmostEqual(sum_a.phase_a_active_time_min, 1871.0 / 30.0, places=5)
        self.assertEqual(sum_a.phase_b_additional_strokes, 5066)
        self.assertAlmostEqual(sum_a.phase_b_active_time_min, 5066.0 / 30.0, places=5)
        self.assertEqual(sum_a.total_continuous_strokes, 6937)
        self.assertAlmostEqual(sum_a.total_active_time_min, 6937.0 / 30.0, places=5)
        self.assertEqual(sum_a.influx_top_to_surface_strokes, 6817)
        self.assertEqual(sum_a.post_kill_shut_in_sidpp_psi, 0.0)
        self.assertEqual(sum_a.post_kill_shut_in_sicp_psi, 0.0)

        # Scenario B benchmarks
        self.assertAlmostEqual(sum_b.kill_mud_weight_ppg, 11.1538, places=4)
        self.assertAlmostEqual(sum_b.icp_psi, 1050.0, places=2)
        self.assertAlmostEqual(sum_b.fcp_psi, 501.92, places=2)
        self.assertEqual(sum_b.phase_a_surface_to_bit_strokes, 1871)
        self.assertEqual(sum_b.phase_b_additional_strokes, 5066)
        self.assertEqual(sum_b.total_continuous_strokes, 6937)
        self.assertEqual(sum_b.influx_top_to_surface_strokes, 6737)

        # Verify key stroke milestones exist in schedule
        strokes_a = [p.cumulative_stroke for p in sched_a]
        self.assertIn(0, strokes_a)
        self.assertIn(1871, strokes_a)
        self.assertIn(6817, strokes_a)
        self.assertIn(6937, strokes_a)

        strokes_b = [p.cumulative_stroke for p in sched_b]
        self.assertIn(0, strokes_b)
        self.assertIn(1871, strokes_b)
        self.assertIn(6737, strokes_b)
        self.assertIn(6937, strokes_b)

    def test_pressure_schedule_phase_a_and_phase_b(self):
        """
        Verify Phase A reduces DPP linearly from ICP to FCP over 1871 strokes,
        and Phase B holds FCP constant over 5066 additional strokes to 6937.
        """
        sum_a, _ = simulate_wait_and_weight(self.scen_a_data, self.geom_rows)
        sum_b, _ = simulate_wait_and_weight(self.scen_b_data, self.geom_rows)

        # Scenario A
        self.assertAlmostEqual(
            calculate_ww_target_dpp(0, sum_a.icp_psi, sum_a.fcp_psi, 1871, 6937),
            750.0,
            places=4,
        )
        self.assertAlmostEqual(
            calculate_ww_target_dpp(935.5, sum_a.icp_psi, sum_a.fcp_psi, 1871, 6937),
            0.5 * (750.0 + sum_a.fcp_psi),
            places=4,
        )
        self.assertAlmostEqual(
            calculate_ww_target_dpp(1871, sum_a.icp_psi, sum_a.fcp_psi, 1871, 6937),
            475.961538,
            places=4,
        )
        for st in (1872, 3500, 6817, 6937):
            self.assertAlmostEqual(
                calculate_ww_target_dpp(st, sum_a.icp_psi, sum_a.fcp_psi, 1871, 6937),
                475.961538,
                places=4,
            )

        # Scenario B
        self.assertAlmostEqual(
            calculate_ww_target_dpp(0, sum_b.icp_psi, sum_b.fcp_psi, 1871, 6937),
            1050.0,
            places=4,
        )
        self.assertAlmostEqual(
            calculate_ww_target_dpp(1871, sum_b.icp_psi, sum_b.fcp_psi, 1871, 6937),
            501.923077,
            places=4,
        )
        self.assertAlmostEqual(
            calculate_ww_target_dpp(6937, sum_b.icp_psi, sum_b.fcp_psi, 1871, 6937),
            501.923077,
            places=4,
        )

    def test_agreement_with_drillers_method_second_circulation(self):
        """
        Verify that the idealised Wait and Weight pressure schedule and displacement
        requirements agree identically with Circulation 2 of the Driller's Method,
        while saving 6937 strokes (231.2333 min) compared to the two-circulation total.
        """
        for well_data in (self.scen_a_data, self.scen_b_data):
            ww_sum, ww_sched = simulate_wait_and_weight(well_data, self.geom_rows)
            dm_sum, dm_sched = simulate_drillers_method(well_data, self.geom_rows)

            self.assertTrue(ww_sum.agrees_with_drillers_circ2_schedule)
            self.assertEqual(ww_sum.phase_a_surface_to_bit_strokes, dm_sum.circ2_phase_a_surface_to_bit_strokes)
            self.assertEqual(ww_sum.phase_b_additional_strokes, dm_sum.circ2_phase_b_additional_strokes)
            self.assertEqual(ww_sum.total_continuous_strokes, dm_sum.circ2_total_continuous_strokes)
            self.assertAlmostEqual(ww_sum.total_active_time_min, dm_sum.circ2_total_active_time_min, places=6)
            self.assertAlmostEqual(
                ww_sum.pressure_drop_per_100_strokes_psi,
                dm_sum.circ2_pressure_drop_per_100_strokes_psi,
                places=6,
            )
            self.assertEqual(ww_sum.strokes_saved_vs_drillers_method, 6937)
            self.assertAlmostEqual(ww_sum.active_time_saved_vs_drillers_min, 6937.0 / 30.0, places=5)

            # Check point-by-point agreement across [0, 6937]
            for test_st in (0, 200, 1000, 1871, 2500, 5000, 6937):
                p_ww = calculate_ww_target_dpp(test_st, ww_sum.icp_psi, ww_sum.fcp_psi, 1871, 6937)
                p_dm2 = calculate_circ2_target_dpp(test_st, dm_sum.icp_psi, dm_sum.fcp_psi, 1871, 6937)
                self.assertAlmostEqual(p_ww, p_dm2, places=8)

    def test_invalid_inputs_and_unstabilised_rejection(self):
        """Verify rejection of invalid strokes, non-finite/Boolean pressures, and unstabilised readings."""
        with self.assertRaises(ValueError):
            calculate_ww_target_dpp(-1, 750.0, 475.96, 1871, 6937)
        with self.assertRaises(ValueError):
            calculate_ww_target_dpp(6938, 750.0, 475.96, 1871, 6937)
        with self.assertRaises(ValueError):
            calculate_ww_target_dpp(math.nan, 750.0, 475.96, 1871, 6937)
        with self.assertRaises(ValueError):
            calculate_ww_target_dpp(True, 750.0, 475.96, 1871, 6937)

        for bad_press in (math.nan, math.inf, -math.inf, True, False, 0.0, -100.0, "750", None):
            with self.assertRaises(ValueError):
                calculate_ww_target_dpp(500, bad_press, 475.96, 1871, 6937)
            with self.assertRaises(ValueError):
                calculate_ww_target_dpp(500, 750.0, bad_press, 1871, 6937)

        unstab = copy.deepcopy(self.scen_a_data)
        unstab["shut_in_pressures"]["pressure_stabilised"] = False
        with self.assertRaises(ValueError):
            simulate_wait_and_weight(unstab, self.geom_rows)

    def test_outputs_tables_and_graph_generated(self):
        """Verify wait_and_weight_schedule.csv, wait_and_weight_summary.csv, and graph are generated."""
        run_phase6_pipeline()
        sched_csv = os.path.join(self.base_dir, "outputs", "tables", "wait_and_weight_schedule.csv")
        sum_csv = os.path.join(self.base_dir, "outputs", "tables", "wait_and_weight_summary.csv")
        graph_png = os.path.join(self.base_dir, "outputs", "graphs", "wait_and_weight_pressure_schedule.png")

        self.assertTrue(os.path.isfile(sched_csv))
        self.assertTrue(os.path.isfile(sum_csv))
        self.assertTrue(os.path.isfile(graph_png))
        self.assertGreater(os.path.getsize(graph_png), 1000)

        with open(sum_csv, "r", encoding="utf-8") as f:
            rows = {r["scenario_id"]: r for r in csv.DictReader(f)}
        self.assertEqual(int(rows["A"]["phase_a_surface_to_bit_strokes"]), 1871)
        self.assertEqual(int(rows["A"]["phase_b_additional_strokes"]), 5066)
        self.assertEqual(int(rows["A"]["total_continuous_strokes"]), 6937)
        self.assertEqual(rows["A"]["agrees_with_drillers_circ2_schedule"], "True")


if __name__ == "__main__":
    unittest.main(verbosity=2)
