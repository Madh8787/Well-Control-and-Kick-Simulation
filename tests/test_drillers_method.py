"""
Automated Unit & Integration Tests for Phase 5 Driller's Method Simulation
"""

import copy
import csv
import json
import math
import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.drillers_method import (
    calculate_circ2_target_dpp,
    simulate_drillers_method,
    run_phase5_pipeline,
)


class TestPhase5DrillersMethod(unittest.TestCase):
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

    def test_first_circulation_full_system_displacement_and_influx_arrival(self):
        """
        Verify Circulation 1 displaces BOTH drillstring (187.049344 bbl) and annulus (506.604629 bbl)
        totaling 693.653973 bbl -> 6937 strokes (231.2333 min) at constant ICP, with influx leading-edge
        reaching surface at 6817 strokes (Scenario A, 12 bbl) and 6737 strokes (Scenario B, 20 bbl).
        """
        sum_a, sched_a = simulate_drillers_method(self.scen_a_data, self.geom_rows)
        sum_b, sched_b = simulate_drillers_method(self.scen_b_data, self.geom_rows)

        # Scenario A: V_ds + V_ann - 12 = 693.653973 - 12 = 681.653973 bbl -> ceil(6816.53973) = 6817 strokes
        self.assertAlmostEqual(sum_a.circ1_drillstring_volume_bbl, 187.049344, places=5)
        self.assertAlmostEqual(sum_a.circ1_annular_volume_bbl, 506.604629, places=5)
        self.assertAlmostEqual(sum_a.circ1_total_displacement_volume_bbl, 693.653973, places=5)
        self.assertAlmostEqual(sum_a.pit_gain_bbl, 12.0, places=4)
        self.assertAlmostEqual(sum_a.circ1_influx_top_to_surface_volume_bbl, 681.653973, places=5)
        self.assertEqual(sum_a.circ1_influx_top_to_surface_strokes, 6817)
        self.assertEqual(sum_a.circ1_total_strokes, 6937)
        self.assertAlmostEqual(sum_a.circ1_active_time_min, 6937.0 / 30.0, places=5)
        self.assertAlmostEqual(sum_a.circ1_active_time_min, 231.2333, places=4)
        self.assertAlmostEqual(sum_a.circ1_target_dpp_psi, 750.0, places=2)
        self.assertAlmostEqual(sum_a.post_circ1_shut_in_sidpp_psi, 300.0, places=2)
        self.assertAlmostEqual(sum_a.post_circ1_shut_in_sicp_psi, 300.0, places=2)

        # Scenario B: V_ds + V_ann - 20 = 693.653973 - 20 = 673.653973 bbl -> ceil(6736.53973) = 6737 strokes
        self.assertAlmostEqual(sum_b.pit_gain_bbl, 20.0, places=4)
        self.assertAlmostEqual(sum_b.circ1_influx_top_to_surface_volume_bbl, 673.653973, places=5)
        self.assertEqual(sum_b.circ1_influx_top_to_surface_strokes, 6737)
        self.assertEqual(sum_b.circ1_total_strokes, 6937)
        self.assertAlmostEqual(sum_b.circ1_active_time_min, 231.2333, places=4)
        self.assertAlmostEqual(sum_b.circ1_target_dpp_psi, 1050.0, places=2)
        self.assertAlmostEqual(sum_b.post_circ1_shut_in_sidpp_psi, 600.0, places=2)
        self.assertAlmostEqual(sum_b.post_circ1_shut_in_sicp_psi, 600.0, places=2)

        # Verify schedule milestones are present in Circulation 1
        c1_strokes_a = [p.stage_stroke for p in sched_a if p.circulation_number == 1]
        self.assertIn(1871, c1_strokes_a)
        self.assertIn(6817, c1_strokes_a)
        self.assertIn(6937, c1_strokes_a)

        c1_strokes_b = [p.stage_stroke for p in sched_b if p.circulation_number == 1]
        self.assertIn(1871, c1_strokes_b)
        self.assertIn(6737, c1_strokes_b)
        self.assertIn(6937, c1_strokes_b)

        for pt in [p for p in sched_a if p.circulation_number == 1]:
            self.assertAlmostEqual(pt.target_drillpipe_pressure_psi, 750.0, places=4)
        for pt in [p for p in sched_b if p.circulation_number == 1]:
            self.assertAlmostEqual(pt.target_drillpipe_pressure_psi, 1050.0, places=4)

    def test_second_circulation_and_combined_two_circulation_totals(self):
        """
        Verify Second Circulation uses ONE continuous stroke counter (0 to 6937),
        Phase A = 1871 strokes, Phase B additional = 5066 strokes, and combined
        two-circulation total = 6937 + 6937 = 13874 strokes (462.4667 min).
        """
        sum_a, sched_a = simulate_drillers_method(self.scen_a_data, self.geom_rows)
        self.assertEqual(sum_a.circ2_phase_a_surface_to_bit_strokes, 1871)
        self.assertEqual(sum_a.circ2_total_continuous_strokes, 6937)
        self.assertEqual(sum_a.circ2_phase_b_additional_strokes, 5066)
        self.assertEqual(
            sum_a.circ2_phase_a_surface_to_bit_strokes + sum_a.circ2_phase_b_additional_strokes,
            6937,
        )
        self.assertAlmostEqual(sum_a.circ2_phase_a_active_time_min, 1871.0 / 30.0, places=5)
        self.assertAlmostEqual(sum_a.circ2_phase_b_active_time_min, 5066.0 / 30.0, places=5)
        self.assertAlmostEqual(sum_a.circ2_total_active_time_min, 6937.0 / 30.0, places=5)

        # Combined Circulation 1 (6937) + Circulation 2 (6937) = 13874 strokes (462.4667 min)
        self.assertEqual(sum_a.combined_total_strokes, 6937 + 6937)
        self.assertEqual(sum_a.combined_total_strokes, 13874)
        self.assertAlmostEqual(sum_a.combined_total_active_time_min, 13874.0 / 30.0, places=5)
        self.assertAlmostEqual(sum_a.combined_total_active_time_min, 462.4667, places=4)
        self.assertEqual(sched_a[-1].cumulative_method_stroke, 13874)

    def test_second_circulation_pressure_profile_phase_a_and_phase_b(self):
        """
        Verify Second Circulation Phase A decreases linearly from ICP to FCP (0 to 1871 strokes)
        and Phase B remains constant at FCP (1871 to 6937 strokes) for both Scenarios A and B.
        """
        sum_a, _ = simulate_drillers_method(self.scen_a_data, self.geom_rows)
        sum_b, _ = simulate_drillers_method(self.scen_b_data, self.geom_rows)

        # Scenario A: ICP = 750.0 psi, FCP = 475.961538 psi
        self.assertAlmostEqual(
            calculate_circ2_target_dpp(0, sum_a.icp_psi, sum_a.fcp_psi, 1871, 6937),
            750.0,
            places=4,
        )
        self.assertAlmostEqual(
            calculate_circ2_target_dpp(935.5, sum_a.icp_psi, sum_a.fcp_psi, 1871, 6937),
            0.5 * (750.0 + sum_a.fcp_psi),
            places=4,
        )
        self.assertAlmostEqual(
            calculate_circ2_target_dpp(1871, sum_a.icp_psi, sum_a.fcp_psi, 1871, 6937),
            475.961538,
            places=4,
        )
        for st_b in (1872, 3000, 5000, 6937):
            self.assertAlmostEqual(
                calculate_circ2_target_dpp(st_b, sum_a.icp_psi, sum_a.fcp_psi, 1871, 6937),
                475.961538,
                places=4,
            )

        # Scenario B: ICP = 1050.0 psi, FCP = 501.923077 psi
        self.assertAlmostEqual(
            calculate_circ2_target_dpp(0, sum_b.icp_psi, sum_b.fcp_psi, 1871, 6937),
            1050.0,
            places=4,
        )
        self.assertAlmostEqual(
            calculate_circ2_target_dpp(1871, sum_b.icp_psi, sum_b.fcp_psi, 1871, 6937),
            501.923077,
            places=4,
        )
        self.assertAlmostEqual(
            calculate_circ2_target_dpp(6937, sum_b.icp_psi, sum_b.fcp_psi, 1871, 6937),
            501.923077,
            places=4,
        )

    def test_invalid_inputs_and_unstabilised_rejection(self):
        """Verify rejection of invalid strokes, unstabilised shut-in pressures, and excessive pit gain."""
        with self.assertRaises(ValueError):
            calculate_circ2_target_dpp(-1, 750.0, 475.96, 1871, 6937)
        with self.assertRaises(ValueError):
            calculate_circ2_target_dpp(6938, 750.0, 475.96, 1871, 6937)
        with self.assertRaises(ValueError):
            calculate_circ2_target_dpp(math.nan, 750.0, 475.96, 1871, 6937)
        with self.assertRaises(ValueError):
            calculate_circ2_target_dpp(True, 750.0, 475.96, 1871, 6937)
        # Reject NaN, +inf, -inf, Booleans, non-positive, and non-numeric values for ICP and FCP
        for bad_press in (math.nan, math.inf, -math.inf, True, False, 0.0, -100.0, "750", None):
            with self.assertRaises(ValueError):
                calculate_circ2_target_dpp(500, bad_press, 475.96, 1871, 6937)
            with self.assertRaises(ValueError):
                calculate_circ2_target_dpp(500, 750.0, bad_press, 1871, 6937)

        unstab = copy.deepcopy(self.scen_a_data)
        unstab["shut_in_pressures"]["pressure_stabilised"] = False
        with self.assertRaises(ValueError):
            simulate_drillers_method(unstab, self.geom_rows)

        huge_kick = copy.deepcopy(self.scen_a_data)
        huge_kick["kick_data"]["pit_gain_bbl"] = 600.0
        with self.assertRaises(ValueError):
            simulate_drillers_method(huge_kick, self.geom_rows)

    def test_outputs_tables_and_graph_generated(self):
        """Verify CSV tables and pressure schedule graph are generated with corrected Circulation 1 & 2 values."""
        run_phase5_pipeline()
        sched_csv = os.path.join(self.base_dir, "outputs", "tables", "drillers_method_schedule.csv")
        sum_csv = os.path.join(self.base_dir, "outputs", "tables", "drillers_method_summary.csv")
        graph_png = os.path.join(self.base_dir, "outputs", "graphs", "drillers_method_pressure_schedule.png")

        self.assertTrue(os.path.isfile(sched_csv))
        self.assertTrue(os.path.isfile(sum_csv))
        self.assertTrue(os.path.isfile(graph_png))
        self.assertGreater(os.path.getsize(graph_png), 1000)

        with open(sum_csv, "r", encoding="utf-8") as f:
            rows = {r["scenario_id"]: r for r in csv.DictReader(f)}
        self.assertEqual(int(rows["A"]["circ1_influx_top_to_surface_strokes"]), 6817)
        self.assertEqual(int(rows["B"]["circ1_influx_top_to_surface_strokes"]), 6737)
        self.assertEqual(int(rows["A"]["circ1_total_strokes"]), 6937)
        self.assertEqual(int(rows["A"]["circ2_phase_b_additional_strokes"]), 5066)
        self.assertEqual(int(rows["A"]["circ2_total_continuous_strokes"]), 6937)
        self.assertEqual(int(rows["A"]["combined_total_strokes"]), 13874)


if __name__ == "__main__":
    unittest.main(verbosity=2)
