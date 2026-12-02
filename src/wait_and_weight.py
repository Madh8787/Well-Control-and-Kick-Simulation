"""
Phase 6: Wait and Weight (Engineer's) Method Simulation Module
Educational Well Control Simulator (Field Units)

Implements the one-circulation Wait and Weight (Engineer's) Method using existing
Phase 2 pressure benchmarks and Phase 4 wellbore geometry and pump-stroke calculations:

1. Pre-Circulation Preparation:
   - Kill Mud Weight (KMW) is calculated using the Phase 2 pressure module.
   - Surface mud pits are weighted up to KMW before circulation begins (during the
     waiting/mixing period, which is excluded from active pumping time).
   - Once the selected kill rate (30 SPM) is established with KMW entering the
     drillstring, initial target drillpipe circulating pressure is ICP = SIDPP + KRP.

2. Single Circulation on ONE Continuous Cumulative Stroke Counter (0 to 6937 strokes):
   - Phase A (Surface to Bit, 0 to 1871 strokes, 62.3667 min):
     * Kill mud (KMW) displaces original mud down the drillstring while the influx
       is simultaneously displaced upward in the lower annulus.
     * Target drillpipe circulating pressure decreases linearly from ICP at stroke 0
       to FCP at stroke 1871 (standalone surface-to-bit strokes).
   - Phase B (Bit to Surface, 1871 to 6937 cumulative strokes, 5066 additional strokes, 168.8667 min):
     * Kill mud rounds the bit and ascends the annulus, displacing the remaining
       original mud and the influx out of the well.
     * Target drillpipe circulating pressure remains constant at FCP from stroke 1871
       to total circulation stroke 6937.
     * Under the simplified incompressible plug-flow assumption (influx initially at
       bottomhole with volume equal to pit_gain_bbl), the leading edge (top) of the
       influx reaches the surface choke at (V_drillstring + V_annulus - V_pit_gain):
       - Scenario A (12.0 bbl): 681.653973 bbl -> 6817 cumulative strokes.
       - Scenario B (20.0 bbl): 673.653973 bbl -> 6737 cumulative strokes.
       - Trailing edge of influx exits and KMW reaches surface simultaneously at
         stroke 6937 (full system volume 693.653973 bbl displaced).
   - Continuous Stroke Counter Rule: Total circulation strokes equal 6937
     (ceil(693.653973 / 0.10)), so Phase B additional strokes equal 6937 - 1871 = 5066
     (never adding separately rounded standalone stage estimates 1871 + 5067 = 6938).

3. Agreement with Driller's Method Second Circulation:
   - The idealised drillpipe pressure vs. stroke schedule (0 to 6937 strokes) and
     fluid displacement requirements of the single Wait and Weight circulation are
     mathematically identical to the Second Circulation of the Driller's Method,
     saving one full circulation (6937 strokes / 231.2333 min active pumping time).

Simplified Educational Model Assumptions & Limitations:
- Assumes kill mud is prepared prior to circulation with no gas migration during waiting.
- Assumes incompressible piston/plug displacement without gas expansion (Z-factor),
  multiphase slip, transient acoustic pressure waves, or dynamic choke modelling.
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
from src.drillers_method import (
    DrillersMethodSummary,
    DrillersMethodSchedulePoint,
    simulate_drillers_method,
)


@dataclass(frozen=True)
class WaitAndWeightSummary:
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
    # Volumes
    drillstring_volume_bbl: float
    annular_volume_bbl: float
    total_well_system_volume_bbl: float
    # Phase A: Surface to Bit (0 to 1871 strokes)
    phase_a_surface_to_bit_strokes: int
    phase_a_active_time_min: float
    pressure_drop_per_stroke_psi: float
    pressure_drop_per_100_strokes_psi: float
    # Phase B: Bit to Surface (1871 to 6937 cumulative strokes; +5066 additional strokes)
    phase_b_additional_strokes: int
    phase_b_active_time_min: float
    influx_top_to_surface_volume_bbl: float
    influx_top_to_surface_strokes: int
    # Total Single Circulation (0 to 6937 strokes)
    total_continuous_strokes: int
    total_active_time_min: float
    post_kill_shut_in_sidpp_psi: float
    post_kill_shut_in_sicp_psi: float
    # Comparison with Driller's Method
    agrees_with_drillers_circ2_schedule: bool
    strokes_saved_vs_drillers_method: int
    active_time_saved_vs_drillers_min: float
    model_assumptions_note: str


@dataclass(frozen=True)
class WaitAndWeightSchedulePoint:
    scenario_id: str
    phase_label: str
    cumulative_stroke: int
    active_time_min: float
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


def calculate_ww_target_dpp(
    stroke: float,
    icp_psi: float,
    fcp_psi: float,
    surface_to_bit_strokes: int,
    total_circulation_strokes: int,
) -> float:
    """
    Calculate target drillpipe circulating pressure (psi) during the Wait and Weight
    Method on a single continuous cumulative stroke counter [0, total_circulation_strokes].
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


def simulate_wait_and_weight(
    well_data: Dict[str, Any],
    geometry_rows: List[Dict[str, Any]],
    stroke_step: int = 200,
) -> Tuple[WaitAndWeightSummary, List[WaitAndWeightSchedulePoint]]:
    """
    Run the complete Phase 6 Wait and Weight Method simulation for a validated scenario
    and wellbore geometry dataset, and verify agreement with Driller's Method Circulation 2.
    """
    _validate_positive_int(stroke_step, "stroke_step")

    # 1. Evaluate Phase 2 pressures (requires stabilised shut-in readings)
    press_res: PressureCalculationResult = evaluate_scenario(well_data, require_stabilised=True)

    # 2. Evaluate Phase 4 geometry and stroke summary
    _, _, stroke_sum = evaluate_well_geometry_and_strokes(geometry_rows, well_data)

    # 3. Evaluate Phase 5 Driller's Method for direct comparison against Circulation 2
    dm_summary, dm_schedule = simulate_drillers_method(well_data, geometry_rows, stroke_step=stroke_step)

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

    # Continuous stroke accounting (0 to 6937 strokes)
    stb_strokes = stroke_sum.surface_to_bit_strokes  # 1871 strokes
    stb_time = stroke_sum.surface_to_bit_active_time_min  # 62.3667 min
    total_strokes = stroke_sum.total_circulation_strokes  # 6937 strokes
    total_time = stroke_sum.total_active_circulation_time_min  # 231.2333 min

    # Phase B additional strokes = 6937 - 1871 = 5066
    phase_b_additional_strokes = total_strokes - stb_strokes
    phase_b_time = calculate_active_pumping_time_min(phase_b_additional_strokes, spm)

    # Influx leading edge arrival at surface choke during Phase B (V_ds + V_ann - V_pit_gain)
    influx_top_vol = total_sys_vol - pit_gain
    _, influx_top_strokes = calculate_pump_strokes_from_volume(influx_top_vol, pump_out, pump_type)

    drop_per_stroke = (icp - fcp) / float(stb_strokes)
    drop_per_100_strokes = drop_per_stroke * 100.0

    # Build schedule on continuous stroke counter [0, 6937]
    strokes_set = set(range(0, total_strokes + 1, stroke_step))
    strokes_set.add(0)
    strokes_set.add(stb_strokes)
    strokes_set.add(influx_top_strokes)
    strokes_set.add(total_strokes)

    schedule: List[WaitAndWeightSchedulePoint] = []
    for st in sorted(strokes_set):
        t_min = float(st) / spm
        target_dpp = calculate_ww_target_dpp(st, icp, fcp, stb_strokes, total_strokes)

        if st == 0:
            phase_lbl = "WW_PHASE_A_SURFACE_TO_BIT"
            ds_fluid = f"Entering Kill Mud ({kmw:.4f} ppg) displacing Original Mud"
            ann_fluid = f"Original Mud ({omw:.2f} ppg) + {pit_gain:.1f} bbl influx at bottomhole"
            note = "Start Wait and Weight circulation (stroke 0) with pre-mixed Kill Mud at ICP."
        elif st < stb_strokes:
            phase_lbl = "WW_PHASE_A_SURFACE_TO_BIT"
            pct_ds = (float(st) / float(stb_strokes)) * 100.0
            ds_fluid = f"Kill Mud ({pct_ds:.1f}% of drillstring) / Original Mud"
            ann_fluid = f"Original Mud + {pit_gain:.1f} bbl influx ascending annulus"
            note = "Phase A: Kill mud descending drillstring; DPP decreases linearly from ICP to FCP."
        elif st == stb_strokes:
            phase_lbl = "WW_PHASE_A_TO_B_BIT_TRANSITION"
            ds_fluid = f"100% Kill Mud ({kmw:.4f} ppg)"
            ann_fluid = f"Original Mud + {pit_gain:.1f} bbl influx in annulus (Kill Mud entering annulus)"
            note = (
                f"Kill mud reaches bit at stroke {stb_strokes}; DPP reaches FCP ({fcp:.2f} psi). "
                f"Transition to Phase B ({phase_b_additional_strokes} additional strokes to stroke {total_strokes})."
            )
        elif st < influx_top_strokes:
            phase_lbl = "WW_PHASE_B_BIT_TO_SURFACE"
            ann_st = st - stb_strokes
            pct_ann = (float(ann_st) / float(phase_b_additional_strokes)) * 100.0
            ds_fluid = f"100% Kill Mud ({kmw:.4f} ppg)"
            ann_fluid = f"Kill Mud ({pct_ann:.1f}% of annulus) displacing Original Mud & {pit_gain:.1f} bbl influx"
            note = "Phase B: Kill mud ascending annulus behind original mud and influx; hold constant FCP."
        elif st == influx_top_strokes:
            phase_lbl = "WW_PHASE_B_INFLUX_AT_SURFACE"
            ann_st = st - stb_strokes
            pct_ann = (float(ann_st) / float(phase_b_additional_strokes)) * 100.0
            ds_fluid = f"100% Kill Mud ({kmw:.4f} ppg)"
            ann_fluid = f"Influx leading edge at surface choke; Kill Mud ({pct_ann:.1f}% of annulus) behind influx"
            note = (
                f"Simplified plug-flow milestone: leading edge of {pit_gain:.1f} bbl influx reaches surface choke "
                f"at stroke {influx_top_strokes} (V_ds + V_ann - V_pit_gain = {influx_top_vol:.2f} bbl); hold constant FCP."
            )
        elif st < total_strokes:
            phase_lbl = "WW_PHASE_B_EVACUATING_INFLUX"
            ann_st = st - stb_strokes
            pct_ann = (float(ann_st) / float(phase_b_additional_strokes)) * 100.0
            ds_fluid = f"100% Kill Mud ({kmw:.4f} ppg)"
            ann_fluid = f"Evacuating influx at choke; Kill Mud ({pct_ann:.1f}% of annulus)"
            note = "Phase B: Evacuating influx across surface choke while maintaining constant FCP."
        else:
            phase_lbl = "WW_PHASE_B_COMPLETE"
            ds_fluid = f"100% Kill Mud ({kmw:.4f} ppg)"
            ann_fluid = f"100% Kill Mud ({kmw:.4f} ppg)"
            note = (
                f"End Wait and Weight circulation at continuous stroke {total_strokes} "
                f"({stb_strokes} Phase A + {phase_b_additional_strokes} Phase B). "
                "Influx removed and Kill Mud at surface; theoretical shut-in SIDPP = SICP = 0 psi."
            )

        schedule.append(
            WaitAndWeightSchedulePoint(
                scenario_id=scen_id,
                phase_label=phase_lbl,
                cumulative_stroke=st,
                active_time_min=t_min,
                target_drillpipe_pressure_psi=target_dpp,
                fluid_in_drillstring=ds_fluid,
                fluid_in_annulus=ann_fluid,
                operational_note=note,
            )
        )

    # Verify exact agreement with Driller's Method Circulation 2 pressure schedule and stroke requirements
    dm_c2_map = {p.stage_stroke: p.target_drillpipe_pressure_psi for p in dm_schedule if p.circulation_number == 2}
    ww_map = {p.cumulative_stroke: p.target_drillpipe_pressure_psi for p in schedule}
    shared_strokes = set(dm_c2_map.keys()).intersection(set(ww_map.keys()))
    agrees_with_dm_c2 = (
        stb_strokes == dm_summary.circ2_phase_a_surface_to_bit_strokes
        and phase_b_additional_strokes == dm_summary.circ2_phase_b_additional_strokes
        and total_strokes == dm_summary.circ2_total_continuous_strokes
        and abs(icp - dm_summary.icp_psi) < 1e-9
        and abs(fcp - dm_summary.fcp_psi) < 1e-9
        and all(abs(dm_c2_map[s] - ww_map[s]) < 1e-9 for s in shared_strokes)
    )

    strokes_saved = dm_summary.combined_total_strokes - total_strokes  # 13874 - 6937 = 6937
    time_saved = dm_summary.combined_total_active_time_min - total_time  # 231.2333 min

    assumptions_note = (
        "SIMPLIFIED EDUCATIONAL MODEL: Assumes kill mud is prepared prior to circulation with no gas "
        "migration during waiting, and piston-like displacement without gas expansion, fluid compressibility, "
        "multiphase slip, transient pressure waves, or dynamic choke modelling. Active pumping time excludes "
        "surface mud-mixing/weighting wait time."
    )

    summary = WaitAndWeightSummary(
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
        drillstring_volume_bbl=ds_vol,
        annular_volume_bbl=ann_vol,
        total_well_system_volume_bbl=total_sys_vol,
        phase_a_surface_to_bit_strokes=stb_strokes,
        phase_a_active_time_min=stb_time,
        pressure_drop_per_stroke_psi=drop_per_stroke,
        pressure_drop_per_100_strokes_psi=drop_per_100_strokes,
        phase_b_additional_strokes=phase_b_additional_strokes,
        phase_b_active_time_min=phase_b_time,
        influx_top_to_surface_volume_bbl=influx_top_vol,
        influx_top_to_surface_strokes=influx_top_strokes,
        total_continuous_strokes=total_strokes,
        total_active_time_min=total_time,
        post_kill_shut_in_sidpp_psi=0.0,
        post_kill_shut_in_sicp_psi=0.0,
        agrees_with_drillers_circ2_schedule=agrees_with_dm_c2,
        strokes_saved_vs_drillers_method=strokes_saved,
        active_time_saved_vs_drillers_min=time_saved,
        model_assumptions_note=assumptions_note,
    )

    return summary, schedule


def export_wait_and_weight_tables(
    summaries: Dict[str, WaitAndWeightSummary],
    schedules: Dict[str, List[WaitAndWeightSchedulePoint]],
    schedule_csv_path: str = "outputs/tables/wait_and_weight_schedule.csv",
    summary_csv_path: str = "outputs/tables/wait_and_weight_summary.csv",
) -> None:
    """Export Wait and Weight stroke-by-stroke schedule and scenario summary CSV tables."""
    for path in (schedule_csv_path, summary_csv_path):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)

    schedule_fields = [
        "scenario_id",
        "phase_label",
        "cumulative_stroke",
        "active_time_min",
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
                    "phase_label": pt.phase_label,
                    "cumulative_stroke": pt.cumulative_stroke,
                    "active_time_min": f"{pt.active_time_min:.4f}",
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
        "drillstring_volume_bbl",
        "annular_volume_bbl",
        "total_well_system_volume_bbl",
        "phase_a_surface_to_bit_strokes",
        "phase_a_active_time_min",
        "pressure_drop_per_stroke_psi",
        "pressure_drop_per_100_strokes_psi",
        "phase_b_additional_strokes",
        "phase_b_active_time_min",
        "influx_top_to_surface_volume_bbl",
        "influx_top_to_surface_strokes",
        "total_continuous_strokes",
        "total_active_time_min",
        "post_kill_shut_in_sidpp_psi",
        "post_kill_shut_in_sicp_psi",
        "agrees_with_drillers_circ2_schedule",
        "strokes_saved_vs_drillers_method",
        "active_time_saved_vs_drillers_min",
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
                "drillstring_volume_bbl": f"{s.drillstring_volume_bbl:.6f}",
                "annular_volume_bbl": f"{s.annular_volume_bbl:.6f}",
                "total_well_system_volume_bbl": f"{s.total_well_system_volume_bbl:.6f}",
                "phase_a_surface_to_bit_strokes": s.phase_a_surface_to_bit_strokes,
                "phase_a_active_time_min": f"{s.phase_a_active_time_min:.4f}",
                "pressure_drop_per_stroke_psi": f"{s.pressure_drop_per_stroke_psi:.6f}",
                "pressure_drop_per_100_strokes_psi": f"{s.pressure_drop_per_100_strokes_psi:.4f}",
                "phase_b_additional_strokes": s.phase_b_additional_strokes,
                "phase_b_active_time_min": f"{s.phase_b_active_time_min:.4f}",
                "influx_top_to_surface_volume_bbl": f"{s.influx_top_to_surface_volume_bbl:.6f}",
                "influx_top_to_surface_strokes": s.influx_top_to_surface_strokes,
                "total_continuous_strokes": s.total_continuous_strokes,
                "total_active_time_min": f"{s.total_active_time_min:.4f}",
                "post_kill_shut_in_sidpp_psi": f"{s.post_kill_shut_in_sidpp_psi:.2f}",
                "post_kill_shut_in_sicp_psi": f"{s.post_kill_shut_in_sicp_psi:.2f}",
                "agrees_with_drillers_circ2_schedule": s.agrees_with_drillers_circ2_schedule,
                "strokes_saved_vs_drillers_method": s.strokes_saved_vs_drillers_method,
                "active_time_saved_vs_drillers_min": f"{s.active_time_saved_vs_drillers_min:.4f}",
                "model_assumptions_note": s.model_assumptions_note,
            })


def generate_wait_and_weight_graphs(
    summaries: Dict[str, WaitAndWeightSummary],
    schedules: Dict[str, List[WaitAndWeightSchedulePoint]],
    output_dir: str = "outputs/graphs",
) -> List[str]:
    """
    Generate Wait and Weight target drillpipe pressure vs. continuous strokes plot
    for Scenarios A and B, including comparison markers showing agreement with
    Driller's Method Circulation 2.
    """
    os.makedirs(output_dir, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    colors = {"A": "#1f77b4", "B": "#d62728"}
    scenarios = sorted(summaries.keys())

    for scen_id in scenarios:
        s = summaries[scen_id]
        pts = schedules[scen_id]
        x = [p.cumulative_stroke for p in pts]
        y = [p.target_drillpipe_pressure_psi for p in pts]
        ax.plot(
            x,
            y,
            color=colors.get(scen_id, None),
            linewidth=2.6,
            label=(
                f"Scenario {scen_id} W&W (== Driller's Circ 2): "
                f"ICP {s.icp_psi:.0f} -> FCP {s.fcp_psi:.2f} psi (KMW={s.kill_mud_weight_ppg:.4f} ppg)"
            ),
        )
        ax.axvline(
            s.influx_top_to_surface_strokes,
            color=colors.get(scen_id, "gray"),
            linestyle=":",
            alpha=0.85,
            label=f"Scen {scen_id} Influx Top @ Surface ({s.influx_top_to_surface_strokes} stk)",
        )

    stb = summaries[scenarios[0]].phase_a_surface_to_bit_strokes
    tot = summaries[scenarios[0]].total_continuous_strokes
    add_b = summaries[scenarios[0]].phase_b_additional_strokes

    ax.axvline(stb, color="darkorange", linestyle="--", linewidth=1.8, label=f"Phase A->B: Kill Mud @ Bit ({stb} stk)")
    ax.axvline(
        tot,
        color="black",
        linestyle="-.",
        linewidth=1.8,
        label=f"Kill Complete: KMW @ Surface ({tot} total stk; +{add_b} Phase B)",
    )

    ax.set_title(
        "Phase 6: Wait and Weight Method Target Drillpipe Pressure vs. Pump Strokes (Single Circulation)",
        fontsize=12,
        fontweight="bold",
    )
    ax.set_xlabel("Continuous Cumulative Pump Strokes (0 to 6937)")
    ax.set_ylabel("Target Drillpipe Circulating Pressure (psi)")
    ax.set_ylim(400, 1150)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="upper right", fontsize=8.5)
    fig.tight_layout()

    graph_path = os.path.join(output_dir, "wait_and_weight_pressure_schedule.png")
    fig.savefig(graph_path, dpi=150)
    plt.close(fig)
    return [graph_path]


def run_phase6_pipeline(
    scenario_a_json: str = "data/base_well_data.json",
    scenario_b_json: str = "data/scenario_B_high_underbalance.json",
    geometry_csv: str = "data/well_geometry.csv",
    schedule_csv: str = "outputs/tables/wait_and_weight_schedule.csv",
    summary_csv: str = "outputs/tables/wait_and_weight_summary.csv",
    graphs_dir: str = "outputs/graphs",
) -> Tuple[Dict[str, WaitAndWeightSummary], Dict[str, List[WaitAndWeightSchedulePoint]]]:
    """Execute Phase 6 Wait and Weight simulation for Scenarios A and B and export tables/graphs."""
    with open(geometry_csv, "r", encoding="utf-8") as f:
        geometry_rows = list(csv.DictReader(f))

    summaries: Dict[str, WaitAndWeightSummary] = {}
    schedules: Dict[str, List[WaitAndWeightSchedulePoint]] = {}

    for json_path in (scenario_a_json, scenario_b_json):
        with open(json_path, "r", encoding="utf-8") as f:
            well_data = json.load(f)
        summary, schedule = simulate_wait_and_weight(well_data, geometry_rows)
        summaries[summary.scenario_id] = summary
        schedules[summary.scenario_id] = schedule

    export_wait_and_weight_tables(summaries, schedules, schedule_csv, summary_csv)
    generate_wait_and_weight_graphs(summaries, schedules, graphs_dir)
    return summaries, schedules


if __name__ == "__main__":
    run_phase6_pipeline()
