"""
Automated Unit & Integration Tests for Phase 4 Well Geometry, Capacity and Pump-Stroke Calculations
"""

import copy
import csv
import json
import math
import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.well_geometry import (
    calculate_internal_capacity_bbl_per_ft,
    calculate_annular_capacity_bbl_per_ft,
    calculate_section_volume_bbl,
    calculate_pump_strokes_from_volume,
    calculate_active_pumping_time_min,
    parse_and_validate_geometry,
    evaluate_well_geometry_and_strokes,
    run_phase4_pipeline,
)


class TestPhase4WellGeometryAndStrokes(unittest.TestCase):
    def setUp(self):
        self.base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        self.geom_csv_path = os.path.join(self.base_dir, "data", "well_geometry.csv")
        self.well_json_path = os.path.join(self.base_dir, "data", "base_well_data.json")
        with open(self.geom_csv_path, "r", encoding="utf-8") as f:
            self.geom_rows = list(csv.DictReader(f))
        with open(self.well_json_path, "r", encoding="utf-8") as f:
            self.well_data = json.load(f)

    def test_manual_drillstring_section_and_total_benchmarks(self):
        """Verify independent manual benchmarks for Drillpipe, Drill Collars, and Total Drillstring Volume."""
        ds_res, _, summary = evaluate_well_geometry_and_strokes(self.geom_rows, self.well_data)
        self.assertEqual(len(ds_res), 2)

        # Section 1: Drillpipe (length 10,200 ft, ID 4.276 in) -> 4.276^2 / 1029.4 = 0.017761973965 bbl/ft
        dp = ds_res[0]
        self.assertEqual(dp.component_type, "drill_pipe")
        self.assertAlmostEqual(dp.length_md_ft, 10200.0, places=4)
        self.assertAlmostEqual(dp.capacity_bbl_per_ft, (4.276 ** 2) / 1029.4, places=8)
        self.assertAlmostEqual(dp.volume_bbl, 181.172134, places=5)

        # Section 2: Drill Collars (length 800 ft, ID 2.75 in) -> 2.75^2 / 1029.4 = 0.007346512532 bbl/ft
        dc = ds_res[1]
        self.assertEqual(dc.component_type, "drill_collars")
        self.assertAlmostEqual(dc.length_md_ft, 800.0, places=4)
        self.assertAlmostEqual(dc.capacity_bbl_per_ft, (2.75 ** 2) / 1029.4, places=8)
        self.assertAlmostEqual(dc.volume_bbl, 5.877210, places=5)

        # Total Drillstring Internal Volume = 187.049344 bbl
        self.assertAlmostEqual(summary.total_drillstring_volume_bbl, 187.049344, places=5)

    def test_manual_annular_interval_and_total_benchmarks(self):
        """Verify independent manual benchmarks for all 3 overlapping annular intervals and Total Annular Volume."""
        _, ann_res, summary = evaluate_well_geometry_and_strokes(self.geom_rows, self.well_data)
        self.assertEqual(len(ann_res), 3)

        # Interval 1: 0 - 5,000 ft (5,000 ft): Casing ID 8.681 in around DP OD 5.0 in
        ann1 = ann_res[0]
        self.assertAlmostEqual(ann1.top_md_ft, 0.0, places=4)
        self.assertAlmostEqual(ann1.bottom_md_ft, 5000.0, places=4)
        self.assertAlmostEqual(ann1.length_md_ft, 5000.0, places=4)
        self.assertAlmostEqual(ann1.capacity_bbl_per_ft, (8.681**2 - 5.0**2) / 1029.4, places=8)
        self.assertAlmostEqual(ann1.volume_bbl, 244.607349, places=5)

        # Interval 2: 5,000 - 10,200 ft (5,200 ft): Open-hole 8.5 in around DP OD 5.0 in
        ann2 = ann_res[1]
        self.assertAlmostEqual(ann2.top_md_ft, 5000.0, places=4)
        self.assertAlmostEqual(ann2.bottom_md_ft, 10200.0, places=4)
        self.assertAlmostEqual(ann2.length_md_ft, 5200.0, places=4)
        self.assertAlmostEqual(ann2.capacity_bbl_per_ft, (8.5**2 - 5.0**2) / 1029.4, places=8)
        self.assertAlmostEqual(ann2.volume_bbl, 238.682728, places=5)

        # Interval 3: 10,200 - 11,000 ft (800 ft): Open-hole 8.5 in around DC OD 6.5 in
        ann3 = ann_res[2]
        self.assertAlmostEqual(ann3.top_md_ft, 10200.0, places=4)
        self.assertAlmostEqual(ann3.bottom_md_ft, 11000.0, places=4)
        self.assertAlmostEqual(ann3.length_md_ft, 800.0, places=4)
        self.assertAlmostEqual(ann3.capacity_bbl_per_ft, (8.5**2 - 6.5**2) / 1029.4, places=8)
        self.assertAlmostEqual(ann3.volume_bbl, 23.314552, places=5)

        # Total Annular Volume = 506.604629 bbl
        self.assertAlmostEqual(summary.total_annular_volume_bbl, 506.604629, places=5)

    def test_pump_stroke_and_active_time_benchmarks_and_rounding_rule(self):
        """
        Verify surface-to-bit strokes, bit-to-surface strokes, active pumping time,
        and confirm total volume is rounded upward once rather than summing rounded section strokes.
        """
        ds_res, ann_res, summary = evaluate_well_geometry_and_strokes(self.geom_rows, self.well_data)

        # Surface-to-bit: 187.049344 bbl / 0.10 bbl/stk = 1870.493445 -> ceil = 1871 strokes
        # Note: If section strokes were rounded individually: ceil(1811.721) + ceil(58.772) = 1812 + 59 = 1871
        # Bit-to-surface: 506.604629 bbl / 0.10 bbl/stk = 5066.046289 -> ceil = 5067 strokes
        # Note: If annular intervals were rounded individually: ceil(2446.073) + ceil(2386.827) + ceil(233.146) = 2447 + 2387 + 234 = 5068 != 5067!
        sum_individually_rounded_ann_strokes = sum(
            math.ceil(a.volume_bbl / 0.10) for a in ann_res
        )
        self.assertEqual(sum_individually_rounded_ann_strokes, 5068)
        self.assertEqual(summary.bit_to_surface_strokes, 5067)

        self.assertAlmostEqual(summary.surface_to_bit_exact_strokes, 1870.493445, places=4)
        self.assertEqual(summary.surface_to_bit_strokes, 1871)
        self.assertAlmostEqual(summary.surface_to_bit_active_time_min, 1871 / 30.0, places=5)

        self.assertAlmostEqual(summary.bit_to_surface_exact_strokes, 5066.046289, places=4)
        self.assertEqual(summary.bit_to_surface_strokes, 5067)
        self.assertAlmostEqual(summary.bit_to_surface_active_time_min, 5067 / 30.0, places=5)

    def test_md_used_exclusively_never_tvd(self):
        """Verify changing TVD in geometry rows (while keeping valid <= bottom_md) does not alter volumes."""
        modified_rows = copy.deepcopy(self.geom_rows)
        modified_rows[0]["tvd_bottom_ft"] = "4500"
        modified_rows[1]["tvd_bottom_ft"] = "9500"
        _, _, summary_1 = evaluate_well_geometry_and_strokes(self.geom_rows, self.well_data)
        _, _, summary_2 = evaluate_well_geometry_and_strokes(modified_rows, self.well_data)
        self.assertEqual(summary_1.total_drillstring_volume_bbl, summary_2.total_drillstring_volume_bbl)
        self.assertEqual(summary_1.total_annular_volume_bbl, summary_2.total_annular_volume_bbl)

    def test_geometry_validation_overlaps_gaps_coverage_and_diameters(self):
        """Verify rejection of gaps, overlaps, incomplete MD coverage, and Tubular OD >= Bore ID."""
        # 1. Tubular OD >= Bore ID
        with self.assertRaises(ValueError):
            calculate_annular_capacity_bbl_per_ft(8.5, 8.5)
        with self.assertRaises(ValueError):
            calculate_annular_capacity_bbl_per_ft(8.5, 9.0)

        # 2. Gap in drillstring sections (e.g., DP ends at 10000 ft, DC starts at 10200 ft)
        gap_rows = copy.deepcopy(self.geom_rows)
        gap_rows[2]["bottom_md_ft"] = "10000"
        gap_rows[2]["length_md_ft"] = "10000"
        with self.assertRaises(ValueError):
            parse_and_validate_geometry(gap_rows, 11000.0)

        # 3. Overlap / double-counting in bore sections (casing ends at 5500 ft, open hole starts at 5000 ft)
        overlap_rows = copy.deepcopy(self.geom_rows)
        overlap_rows[0]["bottom_md_ft"] = "5500"
        overlap_rows[0]["length_md_ft"] = "5500"
        with self.assertRaises(ValueError):
            parse_and_validate_geometry(overlap_rows, 11000.0)

        # 4. Incomplete total MD coverage (geometry only reaches 10500 ft instead of 11000 ft)
        short_rows = copy.deepcopy(self.geom_rows)
        with self.assertRaises(ValueError):
            parse_and_validate_geometry(short_rows, 11500.0)

        # 5. Inconsistent section length (bottom - top != length_md_ft)
        bad_len_rows = copy.deepcopy(self.geom_rows)
        bad_len_rows[3]["length_md_ft"] = "750"
        with self.assertRaises(ValueError):
            parse_and_validate_geometry(bad_len_rows, 11000.0)

    def test_pump_displacement_type_and_nan_inf_bool_negative_rejection(self):
        """Verify rejection of non-effective pump type, NaN, infinity, Booleans, and negative values."""
        with self.assertRaises(ValueError):
            calculate_pump_strokes_from_volume(187.0, 0.10, pump_output_type="theoretical")

        for bad_val in [math.nan, math.inf, -math.inf, True, False, -5.0, 0.0, "invalid", None]:
            with self.assertRaises(ValueError):
                calculate_internal_capacity_bbl_per_ft(bad_val)
            with self.assertRaises(ValueError):
                calculate_annular_capacity_bbl_per_ft(bad_val, 5.0)
            with self.assertRaises(ValueError):
                calculate_annular_capacity_bbl_per_ft(8.5, bad_val)
            with self.assertRaises(ValueError):
                calculate_section_volume_bbl(bad_val, 1000.0)
            with self.assertRaises(ValueError):
                calculate_pump_strokes_from_volume(bad_val, 0.10)
            with self.assertRaises(ValueError):
                calculate_active_pumping_time_min(bad_val, 30.0)

    def test_csv_outputs_exported(self):
        """Verify drillstring_capacity.csv, annular_capacity.csv, and pump_stroke_summary.csv are generated."""
        run_phase4_pipeline()
        for fname in ("drillstring_capacity.csv", "annular_capacity.csv", "pump_stroke_summary.csv"):
            fpath = os.path.join(self.base_dir, "outputs", "tables", fname)
            self.assertTrue(os.path.isfile(fpath), f"Missing {fpath}")
            with open(fpath, "r", encoding="utf-8") as f:
                rows = list(csv.reader(f))
            self.assertGreaterEqual(len(rows), 4)


    def test_total_circulation_strokes_and_time_from_total_system_volume(self):
        """
        Verify total circulation strokes = 6937 (rounded once from total system volume 693.653973 bbl,
        not 1871 + 5067 = 6938) and total active time = 6937 / 30 = 231.2333 minutes.
        """
        _, _, summary = evaluate_well_geometry_and_strokes(self.geom_rows, self.well_data)
        self.assertAlmostEqual(summary.total_well_system_volume_bbl, 693.653973, places=5)
        self.assertAlmostEqual(summary.total_circulation_exact_strokes, 6936.539734, places=4)
        self.assertEqual(summary.surface_to_bit_strokes, 1871)
        self.assertEqual(summary.bit_to_surface_strokes, 5067)
        self.assertEqual(summary.total_circulation_strokes, 6937)
        self.assertNotEqual(
            summary.total_circulation_strokes,
            summary.surface_to_bit_strokes + summary.bit_to_surface_strokes,
        )
        self.assertAlmostEqual(summary.total_active_circulation_time_min, 6937.0 / 30.0, places=5)
        self.assertAlmostEqual(summary.total_active_circulation_time_min, 231.2333, places=4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
