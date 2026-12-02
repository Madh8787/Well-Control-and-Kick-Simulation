"""
Automated Unit & Integration Tests for Phase 3 Kick Detection and Diagnosis
"""

import csv
import math
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.kick_detection import (
    KickDetectionThresholds,
    validate_thresholds,
    evaluate_single_reading,
    analyze_kick_detection_dataset,
    run_phase3_pipeline,
)


class TestPhase3KickDetection(unittest.TestCase):
    def setUp(self):
        self.base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        self.input_csv = os.path.join(self.base_dir, "data", "kick_detection_readings.csv")
        self.output_csv = os.path.join(self.base_dir, "outputs", "tables", "kick_detection_results.csv")
        self.graphs_dir = os.path.join(self.base_dir, "outputs", "graphs")
        self.thresholds = KickDetectionThresholds()

    def test_scenario_grouping_and_sequence(self):
        """Verify data are grouped separately by Scenario A and B and ordered chronologically."""
        results = analyze_kick_detection_dataset(self.input_csv, self.thresholds)
        self.assertEqual(set(results.keys()), {"A", "B"})
        self.assertEqual(len(results["A"]), 5)
        self.assertEqual(len(results["B"]), 5)

        classes_a = [r.diagnosis_classification for r in results["A"]]
        self.assertEqual(
            classes_a,
            [
                "NORMAL_DRILLING",
                "WARNING_INDICATORS",
                "SUSPECTED_INFLUX",
                "FLOW_CHECK_FLOW_OBSERVED",
                "SHUT_IN_BOP_CLOSED",
            ],
        )

        classes_b = [r.diagnosis_classification for r in results["B"]]
        self.assertEqual(
            classes_b,
            [
                "NORMAL_DRILLING",
                "SUSPECTED_INFLUX",
                "SUSPECTED_INFLUX",
                "FLOW_CHECK_FLOW_OBSERVED",
                "SHUT_IN_BOP_CLOSED",
            ],
        )

    def test_normal_baseline_conditions(self):
        """Verify normal drilling baseline has zero flow imbalance and no warning flags."""
        row = {
            "scenario_id": "A",
            "time_min_before_shut_in": -6,
            "pump_status": "ON",
            "bop_status": "OPEN",
            "flow_in_rate_gpm": 400.0,
            "flow_out_rate_gpm": 400.0,
            "standpipe_pressure_psi": 2200.0,
            "pit_gain_bbl": 0.0,
        }
        rec = evaluate_single_reading(row, self.thresholds, baseline_spp_psi=2200.0)
        self.assertEqual(rec.flow_imbalance_gpm, 0.0)
        self.assertFalse(rec.pit_gain_indicator)
        self.assertFalse(rec.flow_imbalance_indicator)
        self.assertFalse(rec.flow_deficit_indicator)
        self.assertFalse(rec.pump_off_flow_indicator)
        self.assertFalse(rec.spp_supporting_indicator)
        self.assertEqual(rec.diagnosis_classification, "NORMAL_DRILLING")

    def test_return_flow_deficit_classification(self):
        """Verify substantial under-return (flow_out < flow_in) is RETURN_FLOW_DEFICIT, not NORMAL_DRILLING or a kick."""
        row_deficit = {
            "scenario_id": "A",
            "time_min_before_shut_in": -5,
            "pump_status": "ON",
            "bop_status": "OPEN",
            "flow_in_rate_gpm": 400.0,
            "flow_out_rate_gpm": 360.0,
            "standpipe_pressure_psi": 2180.0,
            "pit_gain_bbl": 0.0,
        }
        rec = evaluate_single_reading(row_deficit, self.thresholds, baseline_spp_psi=2200.0)
        self.assertAlmostEqual(rec.flow_imbalance_gpm, -40.0)
        self.assertTrue(rec.flow_deficit_indicator)
        self.assertFalse(rec.flow_imbalance_indicator)
        self.assertEqual(rec.diagnosis_classification, "RETURN_FLOW_DEFICIT")
        self.assertIn("possible lost circulation", rec.engineering_interpretation)
        self.assertIn("does not independently confirm or exclude a simultaneous influx", rec.engineering_interpretation)
        self.assertNotIn("not a kick", rec.engineering_interpretation.lower())

    def test_positive_flow_imbalance_and_pit_gain_warning_vs_suspected(self):
        """Verify flow imbalance calculation, individual warning indicators, and suspected influx."""
        row_warn = {
            "scenario_id": "A",
            "time_min_before_shut_in": -4,
            "pump_status": "ON",
            "bop_status": "OPEN",
            "flow_in_rate_gpm": 400.0,
            "flow_out_rate_gpm": 435.0,
            "standpipe_pressure_psi": 2160.0,
            "pit_gain_bbl": 3.5,
        }
        rec_warn = evaluate_single_reading(row_warn, self.thresholds, baseline_spp_psi=2200.0, previous_pit_gain_bbl=0.0)
        self.assertAlmostEqual(rec_warn.flow_imbalance_gpm, 35.0)
        self.assertAlmostEqual(rec_warn.pit_gain_delta_bbl, 3.5)
        self.assertAlmostEqual(rec_warn.spp_change_from_baseline_psi, -40.0)
        self.assertTrue(rec_warn.flow_imbalance_indicator)
        self.assertTrue(rec_warn.pit_gain_indicator)
        self.assertTrue(rec_warn.spp_supporting_indicator)
        self.assertEqual(rec_warn.diagnosis_classification, "WARNING_INDICATORS")
        self.assertIn("do not independently confirm a kick", rec_warn.engineering_interpretation)

        row_susp = {
            "scenario_id": "A",
            "time_min_before_shut_in": -2,
            "pump_status": "ON",
            "bop_status": "OPEN",
            "flow_in_rate_gpm": 400.0,
            "flow_out_rate_gpm": 465.0,
            "standpipe_pressure_psi": 2110.0,
            "pit_gain_bbl": 8.0,
        }
        rec_susp = evaluate_single_reading(row_susp, self.thresholds, baseline_spp_psi=2200.0, previous_pit_gain_bbl=3.5)
        self.assertAlmostEqual(rec_susp.flow_imbalance_gpm, 65.0)
        self.assertAlmostEqual(rec_susp.pit_gain_delta_bbl, 4.5)
        self.assertEqual(rec_susp.diagnosis_classification, "SUSPECTED_INFLUX")

    def test_pump_off_single_flow_check_observation(self):
        """Verify a single pump-off flow reading is classified as FLOW_CHECK_FLOW_OBSERVED without claiming persistent flow."""
        row_fc = {
            "scenario_id": "A",
            "time_min_before_shut_in": -1,
            "pump_status": "OFF",
            "bop_status": "OPEN",
            "flow_in_rate_gpm": 0.0,
            "flow_out_rate_gpm": 45.0,
            "standpipe_pressure_psi": 0.0,
            "pit_gain_bbl": 10.5,
        }
        rec_fc = evaluate_single_reading(row_fc, self.thresholds, baseline_spp_psi=2200.0, previous_pit_gain_bbl=8.0)
        self.assertTrue(rec_fc.pump_off_flow_indicator)
        self.assertEqual(rec_fc.diagnosis_classification, "FLOW_CHECK_FLOW_OBSERVED")
        self.assertIn("Single pump-off flow-check observation", rec_fc.engineering_interpretation)
        self.assertNotIn("continued return flow", rec_fc.engineering_interpretation.lower())
        self.assertIn("warrants evaluation under approved well-control procedures", rec_fc.engineering_interpretation)
        self.assertNotIn("proceed with well shut-in", rec_fc.engineering_interpretation.lower())

    def test_bop_closed_surface_pit_gain_and_well_containment_interpretation(self):
        """Verify BOP closed interpretation defines pit gain as surface volume change and shut-in as containing the influx."""
        row_shutin = {
            "scenario_id": "A",
            "time_min_before_shut_in": 0,
            "pump_status": "OFF",
            "bop_status": "CLOSED",
            "flow_in_rate_gpm": 0.0,
            "flow_out_rate_gpm": 0.0,
            "standpipe_pressure_psi": 0.0,
            "pit_gain_bbl": 12.0,
        }
        rec_shutin = evaluate_single_reading(row_shutin, self.thresholds, baseline_spp_psi=2200.0, previous_pit_gain_bbl=10.5)
        self.assertEqual(rec_shutin.flow_imbalance_gpm, 0.0)
        self.assertEqual(rec_shutin.diagnosis_classification, "SHUT_IN_BOP_CLOSED")
        self.assertIn("containing the influx within the well", rec_shutin.engineering_interpretation)
        self.assertIn("cumulative surface pit volume increase", rec_shutin.engineering_interpretation)
        self.assertNotIn("trapped in the annulus", rec_shutin.engineering_interpretation)

    def test_custom_threshold_validation_rejects_invalid_types_with_value_error(self):
        """Verify custom threshold validation rejects non-numeric, Booleans, and non-finite numbers with ValueError."""
        invalid_threshold_values = ["2.0", None, True, False, math.nan, math.inf, -math.inf, 0.0, -5.0]
        for bad_val in invalid_threshold_values:
            bad_thresh = KickDetectionThresholds(pit_gain_warning_bbl=bad_val)
            with self.assertRaises(ValueError):
                validate_thresholds(bad_thresh)
            with self.assertRaises(ValueError):
                evaluate_single_reading({
                    "scenario_id": "A",
                    "time_min_before_shut_in": -6,
                    "pump_status": "ON",
                    "bop_status": "OPEN",
                    "flow_in_rate_gpm": 400.0,
                    "flow_out_rate_gpm": 400.0,
                    "standpipe_pressure_psi": 2200.0,
                    "pit_gain_bbl": 0.0,
                }, thresholds=bad_thresh)

        # Also check inverted warning/suspected ordering raises ValueError
        with self.assertRaises(ValueError):
            validate_thresholds(KickDetectionThresholds(pit_gain_warning_bbl=6.0, pit_gain_suspected_bbl=4.0))

    def test_outputs_tables_and_graphs_generated(self):
        """Verify CSV table and three separate graphs (flow rates, pit gain, standpipe pressure) are created."""
        run_phase3_pipeline(self.input_csv, self.output_csv, self.graphs_dir, self.thresholds)
        self.assertTrue(os.path.isfile(self.output_csv))
        with open(self.output_csv, "r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 10)

        for fname in (
            "kick_detection_flow_rates.png",
            "kick_detection_pit_gain.png",
            "kick_detection_standpipe_pressure.png",
        ):
            fpath = os.path.join(self.graphs_dir, fname)
            self.assertTrue(os.path.isfile(fpath), f"Missing graph {fpath}")
            self.assertGreater(os.path.getsize(fpath), 1000)

    def test_invalid_inputs_and_precalculated_flag_rejection(self):
        """Verify rejection of invalid operational states, non-finite numbers, and pre-calculated anomaly columns."""
        with self.assertRaises(ValueError):
            evaluate_single_reading({
                "scenario_id": "A",
                "time_min_before_shut_in": -1,
                "pump_status": "OFF",
                "bop_status": "OPEN",
                "flow_in_rate_gpm": 100.0,
                "flow_out_rate_gpm": 120.0,
                "standpipe_pressure_psi": 0.0,
                "pit_gain_bbl": 5.0,
            })

        with self.assertRaises(ValueError):
            evaluate_single_reading({
                "scenario_id": "A",
                "time_min_before_shut_in": -2,
                "pump_status": "ON",
                "bop_status": "OPEN",
                "flow_in_rate_gpm": math.nan,
                "flow_out_rate_gpm": 400.0,
                "standpipe_pressure_psi": 2200.0,
                "pit_gain_bbl": 1.0,
            })

        with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False, encoding="utf-8") as tmp:
            tmp.write("scenario_id,time_min_before_shut_in,pump_status,bop_status,flow_in_rate_gpm,flow_out_rate_gpm,standpipe_pressure_psi,pit_gain_bbl,flow_out_anomaly\n")
            tmp.write("A,-6,ON,OPEN,400,400,2200,0,False\n")
            tmp_path = tmp.name
        try:
            with self.assertRaises(ValueError):
                analyze_kick_detection_dataset(tmp_path)
        finally:
            os.remove(tmp_path)


if __name__ == "__main__":
    unittest.main(verbosity=2)
