"""
Phase 5: Driller's Method Simulation Module
Educational Well Control Simulator (Field Units)

Implements the two-circulation Driller's Method using existing Phase 2 pressure
benchmarks and Phase 4 wellbore geometry and pump-stroke calculations:

1. First Circulation (Influx Removal with Original Mud):
   - Pumps original mud (OMW = 10.0 ppg) from surface down the drillstring to the bit,
     and then upward through the annulus to displace the influx out of the well.
   - Total first-circulation displacement volume includes BOTH drillstring internal
     volume (187.049344 bbl) and annular volume (506.604629 bbl):
     V_total = 187.049344 + 506.604629 = 693.653973 bbl -> ceil(693.653973 / 0.10) = 6937 strokes
     (231.2333 min active pumping time at 30 SPM).
   - Maintains constant drillpipe pressure equal to ICP (SIDPP + KRP) after reaching
     kill speed throughout the 6937-stroke first circulation.
   - Simplified Influx Displacement Accounting: Under an incompressible, no-slip,
     no-migration plug-displacement assumption where the influx is initially at the
     bottom of the annulus with volume equal to the recorded pit gain (12.0 bbl in
     Scenario A, 20.0 bbl in Scenario B):
     * At 1871 strokes, surface-pumped mud reaches the bit.
     * The leading edge (top) of the influx reaches the surface choke after displacing
       (V_drillstring + V_annulus - V_pit_gain):
       - Scenario A: 693.653973 - 12.0 = 681.653973 bbl -> ceil(6816.53973) = 6817 strokes.
       - Scenario B: 693.653973 - 20.0 = 673.653973 bbl -> ceil(6736.53973) = 6737 strokes.
     * The trailing edge (bottom) of the influx is completely circulated out at the full
       well-system displacement (V_drillstring + V_annulus = 693.653973 bbl -> 6937 strokes).
   - At the end of Circulation 1 (well shut in with original mud throughout both
     drillstring and annulus), theoretical stabilised shut-in pressures satisfy
     SIDPP = SICP = original SIDPP (300 psi in Scenario A, 600 psi in Scenario B).

2. Second Circulation (Well Kill with Kill Mud Weight using ONE Continuous Stroke Counter):
   - Phase A (Surface to Bit, 0 to 1871 strokes): Kill mud (KMW) displaces original mud
     down the drillstring. Target drillpipe circulating pressure decreases linearly with
     strokes from ICP at stroke 0 to FCP at stroke 1871 (standalone surface-to-bit strokes).
   - Phase B (Bit to Surface, 1871 to 6937 cumulative strokes): Kill mud displaces
     original mud up the annulus. Target drillpipe circulating pressure remains constant
     at FCP from stroke 1871 to total circulation stroke 6937.
   - Continuous Stroke Counter Rule: Total second-circulation strokes equal the
     continuously accumulated total well-system strokes (6937), so Phase B additional
     strokes are calculated as (6937 - 1871 = 5066 strokes), never by adding separately
     rounded standalone stage estimates (1871 + 5067 = 6938).
   - Combined Two-Circulation Total: 6937 (Circulation 1) + 6937 (Circulation 2) = 13874 strokes
     (462.4667 min total active pumping time).

Simplified Educational Model Assumptions:
- No gas migration, gas-law expansion (Z-factor/compressibility), or multiphase slip.
- No transient hydraulic wave propagation or choke-valve dynamic response modelling.
- Constant effective pump displacement (0.10 bbl/stroke) and kill rate (30 SPM).
"""

from dataclasses import dataclass
from typing import Dict, List, Any, Tuple
import csv
import json
import math
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.pressure_calculations import (
    PressureCalculationResult,
    evaluate_scenario,
)
from src.well_geometry import (
    evaluate_well_geometry_and_strokes,
    calculate_pump_strokes_from_volume,
    calculate_active_pumping_time_min,
)


@dataclass(frozen=True)
class DrillersMethodSummary:
    scenario_id: str
    well_name: str
    original_mud_weight_ppg: float
    kill_mud_weight_ppg: float
    sidpp_psi: float
    sicp_initial_psi: float
    krp_psi: float
    icp_psi: float
    fcp_psi: float
    pit_gain_bbl: float
    pump_output_bbl_per_stroke: float
    pump_speed_spm: float
    # First Circulation (Influx Removal with OMW: Drillstring + Annulus)
    circ1_drillstring_volume_bbl: float
    circ1_annular_volume_bbl: float
    circ1_influx_top_to_surface_volume_bbl: float
    circ1_influx_top_to_surface_strokes: int
    circ1_total_displacement_volume_bbl: float
    circ1_total_strokes: int
    circ1_active_time_min: float
    circ1_target_dpp_psi: float
    post_circ1_shut_in_sidpp_psi: float
    post_circ1_shut_in_sicp_psi: float
    # Second Circulation (Kill Mud Circulation with Continuous Stroke Counter)
    circ2_phase_a_surface_to_bit_strokes: int
    circ2_phase_a_active_time_min: float
    circ2_phase_b_additional_strokes: int
    circ2_phase_b_active_time_min: float
    circ2_total_continuous_strokes: int
    circ2_total_active_time_min: float
    circ2_pressure_drop_per_stroke_psi: float
    circ2_pressure_drop_per_100_strokes_psi: float
    # Combined Driller's Method Totals (Circulation 1 + Circulation 2)
    combined_total_strokes: int
    combined_total_active_time_min: float
    model_assumptions_note: str


@dataclass(frozen=True)
class DrillersMethodSchedulePoint:
    scenario_id: str
    circulation_number: int
    phase_label: str
    stage_stroke: int
    cumulative_method_stroke: int
    active_time_min: float
    cumulative_active_time_min: float
    target_drillpipe_pressure_psi: float
    fluid_in_drillstring: str
    fluid_in_annulus: str
    operational_note: str


def _validate_positive_int(val: Any, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
        raise ValueError(f"{name} must be a strictly positive integer, got {val!r}.")
    return val


def _validate_finite_positive_pressure(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be a finite numeric value (int or float), got {val!r}.")
    f_val = float(val)
    if not math.isfinite(f_val) or f_val <= 0.0:
        raise ValueError(f"{name} must be a finite positive number, got {val!r}.")
    return f_val


def calculate_circ2_target_dpp(
    stroke: float,
    icp_psi: float,
    fcp_psi: float,
    surface_to_bit_strokes: int,
    total_circulation_strokes: int,
) -> float:
    """
    Calculate target drillpipe circulating pressure (psi) during the Second Circulation
    of the Driller's Method on a single continuous cumulative stroke counter [0, total_circulation_strokes].
    - Phase A (0 <= stroke <= surface_to_bit_strokes): linear decrease from ICP to FCP.
    - Phase B (surface_to_bit_strokes < stroke <= total_circulation_strokes): constant at FCP.
    """
    if isinstance(stroke, bool) or not isinstance(stroke, (int, float)) or not math.isfinite(stroke):
        raise ValueError(f"stroke must be a finite number, got {stroke!r}.")
    if stroke < 0.0:
        raise ValueError("stroke cannot be negative.")
    icp = _validate_finite_positive_pressure(icp_psi, "icp_psi")
    fcp = _validate_finite_positive_pressure(fcp_psi, "fcp_psi")
    if icp < fcp:
        raise ValueError("Invalid ICP/FCP values: require ICP >= FCP > 0.")

    stb = _validate_positive_int(surface_to_bit_strokes, "surface_to_bit_strokes")
    tot = _validate_positive_int(total_circulation_strokes, "total_circulation_strokes")
    if tot <= stb:
        raise ValueError("total_circulation_strokes must exceed surface_to_bit_strokes.")
    if stroke > tot:
        raise ValueError(f"stroke ({stroke}) cannot exceed total_circulation_strokes ({tot}).")

    if stroke <= stb:
        fraction = float(stroke) / float(stb)
        return icp - fraction * (icp - fcp)
    return fcp


def simulate_drillers_method(
    well_data: Dict[str, Any],
    geometry_rows: List[Dict[str, Any]],
    stroke_step: int = 200,
) -> Tuple[DrillersMethodSummary, List[DrillersMethodSchedulePoint]]:
    """
    Run the complete Phase 5 Driller's Method simulation for a validated scenario
    and wellbore geometry dataset.
    """
    _validate_positive_int(stroke_step, "stroke_step")

    # 1. Evaluate Phase 2 pressures (requires stabilised shut-in readings)
    press_res: PressureCalculationResult = evaluate_scenario(well_data, require_stabilised=True)

    # 2. Evaluate Phase 4 geometry and stroke summary
    _, _, stroke_sum = evaluate_well_geometry_and_strokes(geometry_rows, well_data)

    scen_id = press_res.scenario_id
    well_name = press_res.well_name
    omw = float(well_data["mud_properties"]["original_mud_weight_ppg"])
    kmw = press_res.kill_mud_weight_ppg
    sidpp = float(well_data["shut_in_pressures"]["sidpp_psi"])
    sicp = float(well_data["shut_in_pressures"]["sicp_psi"])
    krp = float(well_data["kill_parameters"]["kill_rate_pressure_psi"])
    icp = press_res.initial_circulating_pressure_psi
    fcp = press_res.final_circulating_pressure_psi
    pit_gain = float(well_data["kick_data"]["pit_gain_bbl"])
    pump_out = stroke_sum.pump_output_bbl_per_stroke
    pump_type = stroke_sum.pump_output_type
    spm = stroke_sum.pump_speed_spm

    ds_vol = stroke_sum.total_drillstring_volume_bbl
    ann_vol = stroke_sum.total_annular_volume_bbl
    total_sys_vol = stroke_sum.total_well_system_volume_bbl

    if pit_gain >= ann_vol:
        raise ValueError(
            f"Pit gain ({pit_gain} bbl) cannot equal or exceed total annular volume ({ann_vol:.2f} bbl)."
        )

    # Circulation 1 calculations (pumping OMW from surface down drillstring and up annulus)
    # Total Circulation 1 volume = V_drillstring + V_annulus = 693.653973 bbl -> 6937 strokes
    influx_top_vol = total_sys_vol - pit_gain
    _, influx_top_strokes = calculate_pump_strokes_from_volume(influx_top_vol, pump_out, pump_type)
    circ1_strokes = stroke_sum.total_circulation_strokes  # 6937 strokes
    circ1_time = stroke_sum.total_active_circulation_time_min  # 231.2333 min

    # Circulation 2 calculations (one continuous stroke counter from 0 to 6937)
    stb_strokes = stroke_sum.surface_to_bit_strokes  # 1871 strokes
    stb_time = stroke_sum.surface_to_bit_active_time_min  # 62.3667 min
    circ2_total_strokes = stroke_sum.total_circulation_strokes  # 6937 strokes
    circ2_total_time = stroke_sum.total_active_circulation_time_min  # 231.2333 min

    # Phase B additional strokes = 6937 - 1871 = 5066
    phase_b_additional_strokes = circ2_total_strokes - stb_strokes
    phase_b_time = calculate_active_pumping_time_min(phase_b_additional_strokes, spm)

    drop_per_stroke = (icp - fcp) / float(stb_strokes)
    drop_per_100_strokes = drop_per_stroke * 100.0

    # Combined two-circulation total: 6937 + 6937 = 13874 strokes
    combined_strokes = circ1_strokes + circ2_total_strokes
    combined_time = circ1_time + circ2_total_time

    assumptions_note = (
        "SIMPLIFIED EDUCATIONAL MODEL: Assumes piston-like displacement without gas migration, "
        "gas expansion, fluid compressibility, multiphase slip, transient pressure waves, or choke dynamics. "
        "Circulation 1 displaces the full well system (drillstring + annulus = 693.653973 bbl -> 6937 strokes), "
        "with influx leading edge reaching surface at V_drillstring + V_annulus - V_pit_gain."
    )

    summary = DrillersMethodSummary(
        scenario_id=scen_id,
        well_name=well_name,
        original_mud_weight_ppg=omw,
        kill_mud_weight_ppg=kmw,
        sidpp_psi=sidpp,
        sicp_initial_psi=sicp,
        krp_psi=krp,
        icp_psi=icp,
        fcp_psi=fcp,
        pit_gain_bbl=pit_gain,
        pump_output_bbl_per_stroke=pump_out,
        pump_speed_spm=spm,
        circ1_drillstring_volume_bbl=ds_vol,
        circ1_annular_volume_bbl=ann_vol,
        circ1_influx_top_to_surface_volume_bbl=influx_top_vol,
        circ1_influx_top_to_surface_strokes=influx_top_strokes,
        circ1_total_displacement_volume_bbl=total_sys_vol,
        circ1_total_strokes=circ1_strokes,
        circ1_active_time_min=circ1_time,
        circ1_target_dpp_psi=icp,
        post_circ1_shut_in_sidpp_psi=sidpp,
        post_circ1_shut_in_sicp_psi=sidpp,
        circ2_phase_a_surface_to_bit_strokes=stb_strokes,
        circ2_phase_a_active_time_min=stb_time,
        circ2_phase_b_additional_strokes=phase_b_additional_strokes,
        circ2_phase_b_active_time_min=phase_b_time,
        circ2_total_continuous_strokes=circ2_total_strokes,
        circ2_total_active_time_min=circ2_total_time,
        circ2_pressure_drop_per_stroke_psi=drop_per_stroke,
        circ2_pressure_drop_per_100_strokes_psi=drop_per_100_strokes,
        combined_total_strokes=combined_strokes,
        combined_total_active_time_min=combined_time,
        model_assumptions_note=assumptions_note,
    )

    # Build detailed stroke-by-stroke schedule points
    schedule: List[DrillersMethodSchedulePoint] = []

    # --- Circulation 1 Schedule Points (0 to 6937 strokes) ---
    c1_strokes_set = set(range(0, circ1_strokes + 1, stroke_step))
    c1_strokes_set.add(0)
    c1_strokes_set.add(stb_strokes)
    c1_strokes_set.add(influx_top_strokes)
    c1_strokes_set.add(circ1_strokes)
    for st in sorted(c1_strokes_set):
        t_min = float(st) / spm
        if st == 0:
            note = "Start Circulation 1 at kill rate; pump original mud down drillstring at constant ICP."
            ann_state = f"Original mud + {pit_gain:.1f} bbl influx at bottomhole"
        elif st < stb_strokes:
            note = "Pumping original mud down drillstring while displacing influx upward in annulus at constant ICP."
            ann_state = f"Original mud + {pit_gain:.1f} bbl influx ascending annulus"
        elif st == stb_strokes:
            note = f"Surface-pumped original mud reaches bit ({stb_strokes} strokes); continuing annular displacement at ICP."
            ann_state = f"Original mud + {pit_gain:.1f} bbl influx ascending annulus"
        elif st < influx_top_strokes:
            note = "Circulating original mud through drillstring and annulus at constant ICP."
            ann_state = f"Original mud + {pit_gain:.1f} bbl influx ascending annulus"
        elif st == influx_top_strokes:
            note = (
                f"Simplified plug-flow milestone: leading edge of {pit_gain:.1f} bbl influx reaches surface choke "
                f"(V_ds + V_ann - V_pit_gain = {influx_top_vol:.2f} bbl -> {influx_top_strokes} strokes)."
            )
            ann_state = "Influx leading edge at surface choke; evacuating influx"
        elif st < circ1_strokes:
            note = "Evacuating influx across surface choke while maintaining constant ICP."
            ann_state = "Influx partially evacuated; original mud behind influx"
        else:
            note = (
                f"End Circulation 1 at {circ1_strokes} strokes: full well system (drillstring + annulus = "
                f"{total_sys_vol:.2f} bbl) displaced; influx completely removed. "
                f"Shut-in check gives SIDPP = SICP = {sidpp:.1f} psi."
            )
            ann_state = "100% Original Mud (influx completely removed)"

        schedule.append(
            DrillersMethodSchedulePoint(
                scenario_id=scen_id,
                circulation_number=1,
                phase_label="CIRC_1_INFLUX_DISPLACEMENT",
                stage_stroke=st,
                cumulative_method_stroke=st,
                active_time_min=t_min,
                cumulative_active_time_min=t_min,
                target_drillpipe_pressure_psi=icp,
                fluid_in_drillstring=f"Original Mud ({omw:.2f} ppg)",
                fluid_in_annulus=ann_state,
                operational_note=note,
            )
        )

    # --- Circulation 2 Schedule Points (Continuous stroke counter 0 to 6937) ---
    c2_strokes_set = set(range(0, circ2_total_strokes + 1, stroke_step))
    c2_strokes_set.add(0)
    c2_strokes_set.add(stb_strokes)
    c2_strokes_set.add(circ2_total_strokes)
    for st in sorted(c2_strokes_set):
        t_min = float(st) / spm
        cum_stroke = circ1_strokes + st
        cum_time = circ1_time + t_min
        target_dpp = calculate_circ2_target_dpp(st, icp, fcp, stb_strokes, circ2_total_strokes)

        if st == 0:
            phase_lbl = "CIRC_2_PHASE_A_SURFACE_TO_BIT"
            ds_fluid = f"Entering Kill Mud ({kmw:.4f} ppg) displacing Original Mud"
            ann_fluid = f"Original Mud ({omw:.2f} ppg)"
            note = "Start Circulation 2 (continuous stroke counter = 0) with Kill Mud at ICP."
        elif st < stb_strokes:
            phase_lbl = "CIRC_2_PHASE_A_SURFACE_TO_BIT"
            pct = (float(st) / float(stb_strokes)) * 100.0
            ds_fluid = f"Kill Mud ({pct:.1f}% of drillstring) / Original Mud"
            ann_fluid = f"Original Mud ({omw:.2f} ppg)"
            note = "Phase A: Kill mud descending drillstring; DPP steps down linearly from ICP to FCP."
        elif st == stb_strokes:
            phase_lbl = "CIRC_2_PHASE_A_TO_B_BIT_TRANSITION"
            ds_fluid = f"100% Kill Mud ({kmw:.4f} ppg)"
            ann_fluid = f"Original Mud ({omw:.2f} ppg)"
            note = (
                f"Kill mud reaches bit at stroke {stb_strokes}; DPP reaches FCP ({fcp:.2f} psi). "
                f"Transition to Phase B ({phase_b_additional_strokes} additional strokes to stroke {circ2_total_strokes})."
            )
        elif st < circ2_total_strokes:
            phase_lbl = "CIRC_2_PHASE_B_BIT_TO_SURFACE"
            ann_st = st - stb_strokes
            pct_ann = (float(ann_st) / float(phase_b_additional_strokes)) * 100.0
            ds_fluid = f"100% Kill Mud ({kmw:.4f} ppg)"
            ann_fluid = f"Kill Mud ({pct_ann:.1f}% of annulus) displacing Original Mud"
            note = "Phase B: Kill mud ascending annulus; maintain constant target DPP = FCP."
        else:
            phase_lbl = "CIRC_2_PHASE_B_COMPLETE"
            ds_fluid = f"100% Kill Mud ({kmw:.4f} ppg)"
            ann_fluid = f"100% Kill Mud ({kmw:.4f} ppg)"
            note = (
                f"End Circulation 2 at continuous stroke {circ2_total_strokes} "
                f"({stb_strokes} Phase A + {phase_b_additional_strokes} Phase B; "
                f"combined method stroke {cum_stroke}). "
                "Kill mud at surface; theoretical shut-in SIDPP = SICP = 0 psi."
            )

        schedule.append(
            DrillersMethodSchedulePoint(
                scenario_id=scen_id,
                circulation_number=2,
                phase_label=phase_lbl,
                stage_stroke=st,
                cumulative_method_stroke=cum_stroke,
                active_time_min=t_min,
                cumulative_active_time_min=cum_time,
                target_drillpipe_pressure_psi=target_dpp,
                fluid_in_drillstring=ds_fluid,
                fluid_in_annulus=ann_fluid,
                operational_note=note,
            )
        )

    return summary, schedule


def export_drillers_method_tables(
    summaries: Dict[str, DrillersMethodSummary],
    schedules: Dict[str, List[DrillersMethodSchedulePoint]],
    schedule_csv_path: str = "outputs/tables/drillers_method_schedule.csv",
    summary_csv_path: str = "outputs/tables/drillers_method_summary.csv",
) -> None:
    """Export Driller's Method stroke-by-stroke schedule and scenario summary CSV tables."""
    for path in (schedule_csv_path, summary_csv_path):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)

    schedule_fields = [
        "scenario_id",
        "circulation_number",
        "phase_label",
        "stage_stroke",
        "cumulative_method_stroke",
        "active_time_min",
        "cumulative_active_time_min",
        "target_drillpipe_pressure_psi",
        "fluid_in_drillstring",
        "fluid_in_annulus",
        "operational_note",
    ]
    with open(schedule_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=schedule_fields)
        writer.writeheader()
        for scen_id in sorted(schedules.keys()):
            for pt in schedules[scen_id]:
                writer.writerow({
                    "scenario_id": pt.scenario_id,
                    "circulation_number": pt.circulation_number,
                    "phase_label": pt.phase_label,
                    "stage_stroke": pt.stage_stroke,
                    "cumulative_method_stroke": pt.cumulative_method_stroke,
                    "active_time_min": f"{pt.active_time_min:.4f}",
                    "cumulative_active_time_min": f"{pt.cumulative_active_time_min:.4f}",
                    "target_drillpipe_pressure_psi": f"{pt.target_drillpipe_pressure_psi:.2f}",
                    "fluid_in_drillstring": pt.fluid_in_drillstring,
                    "fluid_in_annulus": pt.fluid_in_annulus,
                    "operational_note": pt.operational_note,
                })

    summary_fields = [
        "scenario_id",
        "well_name",
        "original_mud_weight_ppg",
        "kill_mud_weight_ppg",
        "sidpp_psi",
        "sicp_initial_psi",
        "krp_psi",
        "icp_psi",
        "fcp_psi",
        "pit_gain_bbl",
        "circ1_drillstring_volume_bbl",
        "circ1_annular_volume_bbl",
        "circ1_influx_top_to_surface_volume_bbl",
        "circ1_influx_top_to_surface_strokes",
        "circ1_total_displacement_volume_bbl",
        "circ1_total_strokes",
        "circ1_active_time_min",
        "circ1_target_dpp_psi",
        "post_circ1_shut_in_sidpp_psi",
        "post_circ1_shut_in_sicp_psi",
        "circ2_phase_a_surface_to_bit_strokes",
        "circ2_phase_a_active_time_min",
        "circ2_phase_b_additional_strokes",
        "circ2_phase_b_active_time_min",
        "circ2_total_continuous_strokes",
        "circ2_total_active_time_min",
        "circ2_pressure_drop_per_stroke_psi",
        "circ2_pressure_drop_per_100_strokes_psi",
        "combined_total_strokes",
        "combined_total_active_time_min",
        "model_assumptions_note",
    ]
    with open(summary_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=summary_fields)
        writer.writeheader()
        for scen_id in sorted(summaries.keys()):
            s = summaries[scen_id]
            writer.writerow({
                "scenario_id": s.scenario_id,
                "well_name": s.well_name,
                "original_mud_weight_ppg": f"{s.original_mud_weight_ppg:.2f}",
                "kill_mud_weight_ppg": f"{s.kill_mud_weight_ppg:.4f}",
                "sidpp_psi": f"{s.sidpp_psi:.2f}",
                "sicp_initial_psi": f"{s.sicp_initial_psi:.2f}",
                "krp_psi": f"{s.krp_psi:.2f}",
                "icp_psi": f"{s.icp_psi:.2f}",
                "fcp_psi": f"{s.fcp_psi:.2f}",
                "pit_gain_bbl": f"{s.pit_gain_bbl:.2f}",
                "circ1_drillstring_volume_bbl": f"{s.circ1_drillstring_volume_bbl:.6f}",
                "circ1_annular_volume_bbl": f"{s.circ1_annular_volume_bbl:.6f}",
                "circ1_influx_top_to_surface_volume_bbl": f"{s.circ1_influx_top_to_surface_volume_bbl:.6f}",
                "circ1_influx_top_to_surface_strokes": s.circ1_influx_top_to_surface_strokes,
                "circ1_total_displacement_volume_bbl": f"{s.circ1_total_displacement_volume_bbl:.6f}",
                "circ1_total_strokes": s.circ1_total_strokes,
                "circ1_active_time_min": f"{s.circ1_active_time_min:.4f}",
                "circ1_target_dpp_psi": f"{s.circ1_target_dpp_psi:.2f}",
                "post_circ1_shut_in_sidpp_psi": f"{s.post_circ1_shut_in_sidpp_psi:.2f}",
                "post_circ1_shut_in_sicp_psi": f"{s.post_circ1_shut_in_sicp_psi:.2f}",
                "circ2_phase_a_surface_to_bit_strokes": s.circ2_phase_a_surface_to_bit_strokes,
                "circ2_phase_a_active_time_min": f"{s.circ2_phase_a_active_time_min:.4f}",
                "circ2_phase_b_additional_strokes": s.circ2_phase_b_additional_strokes,
                "circ2_phase_b_active_time_min": f"{s.circ2_phase_b_active_time_min:.4f}",
                "circ2_total_continuous_strokes": s.circ2_total_continuous_strokes,
                "circ2_total_active_time_min": f"{s.circ2_total_active_time_min:.4f}",
                "circ2_pressure_drop_per_stroke_psi": f"{s.circ2_pressure_drop_per_stroke_psi:.6f}",
                "circ2_pressure_drop_per_100_strokes_psi": f"{s.circ2_pressure_drop_per_100_strokes_psi:.4f}",
                "combined_total_strokes": s.combined_total_strokes,
                "combined_total_active_time_min": f"{s.combined_total_active_time_min:.4f}",
                "model_assumptions_note": s.model_assumptions_note,
            })


def generate_drillers_method_graphs(
    summaries: Dict[str, DrillersMethodSummary],
    schedules: Dict[str, List[DrillersMethodSchedulePoint]],
    output_dir: str = "outputs/graphs",
) -> List[str]:
    """
    Generate Driller's Method target drillpipe pressure vs. strokes plots for Scenarios A & B:
    1. First Circulation (0 to 6937 strokes, constant ICP, with bit arrival at 1871 and influx top arrival at 6817 / 6737)
    2. Second Circulation (0 to 6937 continuous strokes: Phase A 0->1871 ICP->FCP, Phase B 1871->6937 constant FCP)
    """
    os.makedirs(output_dir, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.5), sharey=True)
    colors = {"A": "#1f77b4", "B": "#d62728"}
    scenarios = sorted(summaries.keys())

    # Panel 1: First Circulation (0 to 6937 strokes)
    ax1 = axes[0]
    stb = summaries[scenarios[0]].circ2_phase_a_surface_to_bit_strokes
    c1_end = summaries[scenarios[0]].circ1_total_strokes
    ax1.axvline(stb, color="darkorange", linestyle="--", alpha=0.8, label=f"Pumped Mud @ Bit ({stb} stk)")

    for scen_id in scenarios:
        s = summaries[scen_id]
        pts = [p for p in schedules[scen_id] if p.circulation_number == 1]
        x = [p.stage_stroke for p in pts]
        y = [p.target_drillpipe_pressure_psi for p in pts]
        ax1.plot(
            x,
            y,
            color=colors.get(scen_id, None),
            linewidth=2.5,
            label=f"Scenario {scen_id} Target DPP = ICP ({s.icp_psi:.0f} psi)",
        )
        ax1.axvline(
            s.circ1_influx_top_to_surface_strokes,
            color=colors.get(scen_id, "gray"),
            linestyle=":",
            alpha=0.85,
            label=f"Scen {scen_id} Influx Top @ Surface ({s.circ1_influx_top_to_surface_strokes} stk)",
        )

    ax1.axvline(c1_end, color="black", linestyle="-.", label=f"Influx Out / Circ 1 Complete ({c1_end} stk)")
    ax1.set_title("1st Circulation: Displace Influx with Original Mud (DS + Annulus)")
    ax1.set_xlabel("Circulation 1 Pump Strokes (0 to 6937)")
    ax1.set_ylabel("Target Drillpipe Pressure (psi)")
    ax1.set_ylim(400, 1150)
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend(loc="center left", fontsize=8)

    # Panel 2: Second Circulation (Continuous Stroke Counter 0 to 6937)
    ax2 = axes[1]
    for scen_id in scenarios:
        s = summaries[scen_id]
        pts = [p for p in schedules[scen_id] if p.circulation_number == 2]
        x = [p.stage_stroke for p in pts]
        y = [p.target_drillpipe_pressure_psi for p in pts]
        ax2.plot(
            x,
            y,
            color=colors.get(scen_id, None),
            linewidth=2.5,
            label=(
                f"Scenario {scen_id}: ICP {s.icp_psi:.0f} -> FCP {s.fcp_psi:.2f} psi "
                f"(KMW={s.kill_mud_weight_ppg:.4f} ppg)"
            ),
        )

    tot = summaries[scenarios[0]].circ2_total_continuous_strokes
    add_b = summaries[scenarios[0]].circ2_phase_b_additional_strokes
    ax2.axvline(stb, color="darkorange", linestyle="--", label=f"Kill Mud @ Bit ({stb} stk)")
    ax2.axvline(
        tot,
        color="black",
        linestyle="-.",
        label=f"Kill Mud @ Surface ({tot} total stk; +{add_b} Phase B)",
    )
    ax2.set_title("2nd Circulation: Kill Mud Schedule (Continuous Counter)")
    ax2.set_xlabel("Circulation 2 Continuous Pump Strokes (0 to 6937)")
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend(loc="upper right", fontsize=8)

    fig.suptitle(
        "Phase 5: Driller's Method Target Drillpipe Pressure vs. Pump Strokes (Simplified Model)",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    graph_path = os.path.join(output_dir, "drillers_method_pressure_schedule.png")
    fig.savefig(graph_path, dpi=150)
    plt.close(fig)
    return [graph_path]


def run_phase5_pipeline(
    scenario_a_json: str = "data/base_well_data.json",
    scenario_b_json: str = "data/scenario_B_high_underbalance.json",
    geometry_csv: str = "data/well_geometry.csv",
    schedule_csv: str = "outputs/tables/drillers_method_schedule.csv",
    summary_csv: str = "outputs/tables/drillers_method_summary.csv",
    graphs_dir: str = "outputs/graphs",
) -> Tuple[Dict[str, DrillersMethodSummary], Dict[str, List[DrillersMethodSchedulePoint]]]:
    """Execute Phase 5 Driller's Method simulation for Scenarios A and B and export tables/graphs."""
    with open(geometry_csv, "r", encoding="utf-8") as f:
        geometry_rows = list(csv.DictReader(f))

    summaries: Dict[str, DrillersMethodSummary] = {}
    schedules: Dict[str, List[DrillersMethodSchedulePoint]] = {}

    for json_path in (scenario_a_json, scenario_b_json):
        with open(json_path, "r", encoding="utf-8") as f:
            well_data = json.load(f)
        summary, schedule = simulate_drillers_method(well_data, geometry_rows)
        summaries[summary.scenario_id] = summary
        schedules[summary.scenario_id] = schedule

    export_drillers_method_tables(summaries, schedules, schedule_csv, summary_csv)
    generate_drillers_method_graphs(summaries, schedules, graphs_dir)
    return summaries, schedules


if __name__ == "__main__":
    run_phase5_pipeline()
