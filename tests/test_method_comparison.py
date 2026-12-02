"""
Automated Unit & Integration Tests for Phase 7 Method Comparison and Sensitivity Analysis
"""

import csv
import json
import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.method_comparison import (
    compare_kill_methods_for_scenario,
    run_parametric_sensitivity_analysis,
    run_phase7_pipeline,
)
from src.drillers_method import calculate_circ2_target_dpp
from src.wait_and_weight import calculate_ww_target_dpp


class TestPhase7MethodComparisonAndSensitivity(unittest.TestCase):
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

    def test_every_integer_stroke_schedule_identity_both_scenarios(self):
        """
        Verify that the Wait and Weight schedule matches Circulation 2 of the Driller's Method
        at EVERY integer pump stroke (all 6,938 integer strokes from 0 to 6,937) for both scenarios.
        """
        for well_data in (self.scen_a_data, self.scen_b_data):
            rec = compare_kill_methods_for_scenario(well_data, self.geom_rows)
            self.assertEqual(rec.integer_stroke_count_verified, 6938)
            self.assertEqual(rec.max_abs_dpp_diff_ww_vs_dm_circ2_psi, 0.0)
            self.assertTrue(rec.exact_integer_stroke_schedule_match)

            for st in range(0, 6938):
                p_dm2 = calculate_circ2_target_dpp(st, rec.icp_psi, rec.fcp_psi, 1871, 6937)
                p_ww = calculate_ww_target_dpp(st, rec.icp_psi, rec.fcp_psi, 1871, 6937)
                self.assertEqual(p_dm2, p_ww)

    def test_circulations_strokes_time_and_milestone_comparison(self):
        """
        Verify number of circulations (2 vs 1), total strokes (13,874 vs 6,937),
        active pumping time (462.4667 vs 231.2333 min), and influx arrival milestones.
        """
        rec_a = compare_kill_methods_for_scenario(self.scen_a_data, self.geom_rows)
        rec_b = compare_kill_methods_for_scenario(self.scen_b_data, self.geom_rows)

        self.assertEqual(rec_a.drillers_num_circulations, 2)
        self.assertEqual(rec_a.wait_and_weight_num_circulations, 1)
        self.assertEqual(rec_a.drillers_total_strokes, 13874)
        self.assertEqual(rec_a.wait_and_weight_total_strokes, 6937)
        self.assertEqual(rec_a.strokes_difference_dm_minus_ww, 6937)
        self.assertAlmostEqual(rec_a.drillers_total_active_time_min, 462.4667, places=4)
        self.assertAlmostEqual(rec_a.wait_and_weight_total_active_time_min, 231.2333, places=4)
        self.assertAlmostEqual(rec_a.active_time_difference_min, 231.2333, places=4)
        self.assertEqual(rec_a.drillers_influx_top_surface_stroke_circ1, 6817)
        self.assertEqual(rec_a.ww_influx_top_surface_stroke, 6817)
        self.assertEqual(rec_a.drillers_influx_removed_stroke_circ1, 6937)
        self.assertEqual(rec_a.ww_influx_removed_stroke, 6937)

        self.assertEqual(rec_b.drillers_influx_top_surface_stroke_circ1, 6737)
        self.assertEqual(rec_b.ww_influx_top_surface_stroke, 6737)
        self.assertIn("KMW", rec_a.mud_preparation_comparison)
        self.assertIn("1871", rec_a.pressure_schedule_comparison)

    def test_sensitivity_analysis_trends_all_six_parameters(self):
        """
        Verify monotonic physical trends for all 6 sensitivity parameters:
        SIDPP, OMW, TVD, KRP, Pump Output, and Pit Gain.
        """
        records = run_parametric_sensitivity_analysis(self.scen_a_data, self.geom_rows)
        self.assertEqual(len(records), 42)

        def _by_study(name):
            return [r for r in records if r.study_name == name]

        # 1. SIDPP -> Pf, KMW, ICP, FCP strictly increase
        s1 = _by_study("STUDY_1_SIDPP")
        self.assertTrue(all(s1[i].formation_pressure_psi < s1[i + 1].formation_pressure_psi for i in range(len(s1) - 1)))
        self.assertTrue(all(s1[i].kill_mud_weight_ppg < s1[i + 1].kill_mud_weight_ppg for i in range(len(s1) - 1)))
        self.assertTrue(all(s1[i].icp_psi < s1[i + 1].icp_psi for i in range(len(s1) - 1)))
        self.assertTrue(all(s1[i].fcp_psi < s1[i + 1].fcp_psi for i in range(len(s1) - 1)))

        # 2. OMW -> KMW increases, FCP decreases (since KMW/OMW = 1 + SIDPP/(0.052*TVD*OMW) decreases)
        s2 = _by_study("STUDY_2_OMW")
        self.assertTrue(all(s2[i].kill_mud_weight_ppg < s2[i + 1].kill_mud_weight_ppg for i in range(len(s2) - 1)))
        self.assertTrue(all(s2[i].fcp_psi > s2[i + 1].fcp_psi for i in range(len(s2) - 1)))

        # 3. TVD -> Hydrostatic pressure increases, KMW decreases for fixed SIDPP
        s3 = _by_study("STUDY_3_TVD")
        self.assertTrue(all(s3[i].hydrostatic_pressure_psi < s3[i + 1].hydrostatic_pressure_psi for i in range(len(s3) - 1)))
        self.assertTrue(all(s3[i].kill_mud_weight_ppg > s3[i + 1].kill_mud_weight_ppg for i in range(len(s3) - 1)))

        # 4. KRP -> ICP and FCP strictly increase, KMW constant
        s4 = _by_study("STUDY_4_KRP")
        self.assertTrue(all(s4[i].icp_psi < s4[i + 1].icp_psi for i in range(len(s4) - 1)))
        self.assertTrue(all(s4[i].fcp_psi < s4[i + 1].fcp_psi for i in range(len(s4) - 1)))
        self.assertTrue(all(abs(s4[i].kill_mud_weight_ppg - s4[0].kill_mud_weight_ppg) < 1e-12 for i in range(len(s4))))

        # 5. Pump output -> Total strokes and active time strictly decrease
        s5 = _by_study("STUDY_5_PUMP_OUTPUT")
        self.assertTrue(all(s5[i].total_circulation_strokes > s5[i + 1].total_circulation_strokes for i in range(len(s5) - 1)))
        self.assertTrue(all(s5[i].total_active_time_min > s5[i + 1].total_active_time_min for i in range(len(s5) - 1)))

        # 6. Pit gain -> Influx top arrival stroke strictly decreases
        s6 = _by_study("STUDY_6_PIT_GAIN")
        self.assertTrue(all(s6[i].influx_top_to_surface_strokes > s6[i + 1].influx_top_to_surface_strokes for i in range(len(s6) - 1)))

    def test_phase7_outputs_exported(self):
        """Verify Phase 7 CSV tables and consolidated graphs are generated and non-empty."""
        run_phase7_pipeline()
        for tname in ("method_comparison_summary.csv", "sensitivity_analysis_results.csv"):
            tpath = os.path.join(self.base_dir, "outputs", "tables", tname)
            self.assertTrue(os.path.isfile(tpath), f"Missing table {tpath}")
            self.assertGreater(os.path.getsize(tpath), 200)

        for gname in ("method_comparison_overlay.png", "sensitivity_analysis_6panel.png"):
            gpath = os.path.join(self.base_dir, "outputs", "graphs", gname)
            self.assertTrue(os.path.isfile(gpath), f"Missing graph {gpath}")
            self.assertGreater(os.path.getsize(gpath), 1000)


if __name__ == "__main__":
    unittest.main(verbosity=2)
