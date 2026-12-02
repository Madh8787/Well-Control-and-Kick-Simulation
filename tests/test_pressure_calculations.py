"""
Automated Unit & Integration Tests for Phase 2 Pressure Calculations
"""

import copy
import json
import math
import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.pressure_calculations import (
    calculate_hydrostatic_pressure,
    calculate_formation_pressure,
    calculate_kill_mud_weight,
    calculate_icp,
    calculate_fcp,
    validate_well_input_dict,
    evaluate_scenario,
    evaluate_scenario_from_json,
)


class TestPhase2PressureCalculations(unittest.TestCase):
    def setUp(self):
        base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        self.scenario_a_path = os.path.join(base_dir, "data", "base_well_data.json")
        self.scenario_b_path = os.path.join(base_dir, "data", "scenario_B_high_underbalance.json")
        with open(self.scenario_a_path, "r", encoding="utf-8") as f:
            self.scenario_a_data = json.load(f)
        with open(self.scenario_b_path, "r", encoding="utf-8") as f:
            self.scenario_b_data = json.load(f)

    def test_scenario_a_benchmarks(self):
        """Verify Scenario A exact benchmark outputs loaded from data/."""
        res = evaluate_scenario_from_json(self.scenario_a_path, require_stabilised=True)
        self.assertAlmostEqual(res.original_hydrostatic_pressure_psi, 5200.0, places=2)
        self.assertAlmostEqual(res.formation_pressure_psi, 5500.0, places=2)
        self.assertAlmostEqual(res.kill_mud_weight_ppg, 10.5769, places=4)
        self.assertAlmostEqual(res.initial_circulating_pressure_psi, 750.0, places=2)
        self.assertAlmostEqual(res.final_circulating_pressure_psi, 475.96, places=2)
        self.assertTrue(res.pressure_stabilised)
        self.assertEqual(res.status_flag, "VERIFIED_STABILISED")

    def test_scenario_b_benchmarks(self):
        """Verify Scenario B exact benchmark outputs loaded from data/."""
        res = evaluate_scenario_from_json(self.scenario_b_path, require_stabilised=True)
        self.assertAlmostEqual(res.original_hydrostatic_pressure_psi, 5200.0, places=2)
        self.assertAlmostEqual(res.formation_pressure_psi, 5800.0, places=2)
        self.assertAlmostEqual(res.kill_mud_weight_ppg, 11.1538, places=4)
        self.assertAlmostEqual(res.initial_circulating_pressure_psi, 1050.0, places=2)
        self.assertAlmostEqual(res.final_circulating_pressure_psi, 501.92, places=2)
        self.assertTrue(res.pressure_stabilised)
        self.assertEqual(res.status_flag, "VERIFIED_STABILISED")

    def test_metadata_corrections_and_spm_sync(self):
        """Verify metadata updates in Scenario A and B (_scenario and _note_scenario_B) and SPM synchronisation."""
        self.assertIn("Deviated well", self.scenario_a_data["_scenario"])
        self.assertIn("SICP", self.scenario_b_data["_scenario"])
        self.assertIn("pit gain", self.scenario_b_data["_scenario"])
        note_b = self.scenario_b_data["shut_in_pressures"]["_note_scenario_B"]
        self.assertIn("SICP", note_b)
        self.assertIn("pit gain", note_b)
        self.assertIn("independently specified hypothetical inputs", note_b)
        self.assertEqual(
            self.scenario_a_data["kill_parameters"]["kill_rate_spm"],
            self.scenario_a_data["circulation"]["pump_speed_spm"],
        )
        self.assertEqual(
            self.scenario_b_data["kill_parameters"]["kill_rate_spm"],
            self.scenario_b_data["circulation"]["pump_speed_spm"],
        )

    def test_sicp_less_than_sidpp_allowed(self):
        """Verify that SICP < SIDPP is not universally rejected, as it depends on annular fluid density/hydrostatics."""
        heavy_annulus = copy.deepcopy(self.scenario_a_data)
        heavy_annulus["shut_in_pressures"]["sidpp_psi"] = 300
        heavy_annulus["shut_in_pressures"]["sicp_psi"] = 200
        res = evaluate_scenario(heavy_annulus)
        self.assertAlmostEqual(res.formation_pressure_psi, 5500.0, places=2)

    def test_pressure_stabilisation_checks(self):
        """Verify PROVISIONAL flagging, strict mode rejection, and strict Boolean validation for pressure_stabilised."""
        unstabilised = copy.deepcopy(self.scenario_a_data)
        unstabilised["shut_in_pressures"]["pressure_stabilised"] = False

        res = evaluate_scenario(unstabilised, require_stabilised=False)
        self.assertFalse(res.pressure_stabilised)
        self.assertEqual(res.status_flag, "PROVISIONAL")

        with self.assertRaises(ValueError):
            evaluate_scenario(unstabilised, require_stabilised=True)

        # Reject non-Boolean values (strings, numbers, None) for pressure_stabilised
        for invalid_bool in ["true", "false", 1, 0, None, 1.0]:
            bad_bool_data = copy.deepcopy(self.scenario_a_data)
            bad_bool_data["shut_in_pressures"]["pressure_stabilised"] = invalid_bool
            with self.assertRaises(ValueError):
                evaluate_scenario(bad_bool_data)

    def test_finite_and_non_boolean_numeric_validation(self):
        """Verify rejection of NaN, +/-inf, and Booleans across direct functions and input dicts."""
        non_finite_and_bools = [math.nan, math.inf, -math.inf, True, False, "10.0", None]
        for bad_val in non_finite_and_bools:
            with self.assertRaises(ValueError):
                calculate_hydrostatic_pressure(bad_val, 10000.0)
            with self.assertRaises(ValueError):
                calculate_hydrostatic_pressure(10.0, bad_val)
            with self.assertRaises(ValueError):
                calculate_formation_pressure(bad_val, 300.0)
            with self.assertRaises(ValueError):
                calculate_formation_pressure(5200.0, bad_val)
            with self.assertRaises(ValueError):
                calculate_kill_mud_weight(bad_val, 300.0, 10000.0)
            with self.assertRaises(ValueError):
                calculate_kill_mud_weight(10.0, bad_val, 10000.0)
            with self.assertRaises(ValueError):
                calculate_kill_mud_weight(10.0, 300.0, bad_val)
            with self.assertRaises(ValueError):
                calculate_icp(bad_val, 450.0)
            with self.assertRaises(ValueError):
                calculate_icp(300.0, bad_val)
            with self.assertRaises(ValueError):
                calculate_fcp(bad_val, 10.5, 10.0)
            with self.assertRaises(ValueError):
                calculate_fcp(450.0, bad_val, 10.0)
            with self.assertRaises(ValueError):
                calculate_fcp(450.0, 10.5, bad_val)

            # Dictionary-level numeric fields check
            bad_dict = copy.deepcopy(self.scenario_a_data)
            bad_dict["shut_in_pressures"]["sidpp_psi"] = bad_val
            with self.assertRaises(ValueError):
                validate_well_input_dict(bad_dict)

            bad_dict_2 = copy.deepcopy(self.scenario_a_data)
            bad_dict_2["kick_data"]["pit_gain_bbl"] = bad_val
            with self.assertRaises(ValueError):
                validate_well_input_dict(bad_dict_2)

    def test_invalid_inputs_direct_functions(self):
        """Verify ValueError on non-physical parameters across all 5 calculation functions."""
        with self.assertRaises(ValueError):
            calculate_hydrostatic_pressure(0.0, 10000.0)
        with self.assertRaises(ValueError):
            calculate_hydrostatic_pressure(10.0, -500.0)
        with self.assertRaises(ValueError):
            calculate_formation_pressure(5200.0, -10.0)
        with self.assertRaises(ValueError):
            calculate_kill_mud_weight(10.0, -50.0, 10000.0)
        with self.assertRaises(ValueError):
            calculate_icp(-5.0, 450.0)
        with self.assertRaises(ValueError):
            calculate_icp(300.0, 0.0)
        with self.assertRaises(ValueError):
            calculate_fcp(450.0, 9.5, 10.0)  # KMW < OMW

    def test_invalid_dictionary_constraints(self):
        """Verify structural and physical constraint checks on input dictionaries."""
        # 1. TVD > MD
        bad_depth = copy.deepcopy(self.scenario_a_data)
        bad_depth["well_depths"]["true_vertical_depth_ft"] = 12000
        with self.assertRaises(ValueError):
            validate_well_input_dict(bad_depth)

        # 2. Negative SICP
        bad_sicp = copy.deepcopy(self.scenario_a_data)
        bad_sicp["shut_in_pressures"]["sicp_psi"] = -50
        with self.assertRaises(ValueError):
            validate_well_input_dict(bad_sicp)

        # 3. SPM mismatch between kill_parameters and circulation
        bad_spm = copy.deepcopy(self.scenario_a_data)
        bad_spm["circulation"]["pump_speed_spm"] = 40
        with self.assertRaises(ValueError):
            validate_well_input_dict(bad_spm)

        # 4. Non-effective pump output type
        bad_pump = copy.deepcopy(self.scenario_a_data)
        bad_pump["pump"]["pump_output_type"] = "theoretical"
        with self.assertRaises(ValueError):
            validate_well_input_dict(bad_pump)



    def test_documentation_and_csv_schema_refinements(self):
        """Verify KRP standpipe friction definition, separated kick/shut-in CSVs, and unambiguous geometry columns."""
        import csv
        base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        self.assertIn("surface standpipe pressure", self.scenario_a_data["kill_parameters"]["_note_krp"])
        self.assertIn("frictional losses through the circulating system", self.scenario_a_data["kill_parameters"]["_note_krp"])

        # Check geometry CSV columns
        geom_path = os.path.join(base_dir, "data", "well_geometry.csv")
        with open(geom_path, "r", encoding="utf-8") as f:
            geom_header = next(csv.reader(f))
        self.assertIn("bore_diameter_in", geom_header)
        self.assertIn("tubular_od_in", geom_header)
        self.assertIn("tubular_id_in", geom_header)

        # Check separated pressure_readings.csv (no pit_gain_bbl column during shut-in) and kick_detection_readings.csv
        press_path = os.path.join(base_dir, "data", "pressure_readings.csv")
        with open(press_path, "r", encoding="utf-8") as f:
            press_header = next(csv.reader(f))
        self.assertNotIn("pit_gain_bbl", press_header)

        kick_path = os.path.join(base_dir, "data", "kick_detection_readings.csv")
        with open(kick_path, "r", encoding="utf-8") as f:
            reader = list(csv.DictReader(f))
            kick_header = list(reader[0].keys())
        for req_col in [
            "flow_in_rate_gpm",
            "flow_out_rate_gpm",
            "pump_status",
            "standpipe_pressure_psi",
            "pit_gain_bbl",
            "bop_status",
        ]:
            self.assertIn(req_col, kick_header)
        self.assertNotIn("flow_out_anomaly", kick_header)
        for row in reader:
            self.assertIn(row["pump_status"], ("ON", "OFF"))
            self.assertIn(row["bop_status"], ("OPEN", "CLOSED"))
            if row["bop_status"] == "CLOSED":
                self.assertEqual(row["pump_status"], "OFF")
                self.assertEqual(float(row["flow_in_rate_gpm"]), 0.0)
                self.assertEqual(float(row["flow_out_rate_gpm"]), 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
