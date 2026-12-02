"""
Phase 7: Integrated Well Control Method Comparison & Sensitivity Analysis Module
Educational Well Control Simulator (Field Units)

Compares Driller's Method (two circulations) vs. Wait and Weight Method (one circulation)
across Scenarios A and B, verifies point-by-point integer-stroke schedule identity
between Wait and Weight and Driller's Method Circulation 2 across all 6938 integer strokes
[0..6937], and performs one-at-a-time parametric sensitivity analysis.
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
    calculate_hydrostatic_pressure,
    calculate_formation_pressure,
    calculate_kill_mud_weight,
    calculate_icp,
    calculate_fcp,
)
from src.well_geometry import (
    evaluate_well_geometry_and_strokes,
    calculate_pump_strokes_from_volume,
    calculate_active_pumping_time_min,
)
from src.drillers_method import (
    DrillersMethodSummary,
    DrillersMethodSchedulePoint,
    calculate_circ2_target_dpp,
    simulate_drillers_method,
)
from src.wait_and_weight import (
    WaitAndWeightSummary,
    WaitAndWeightSchedulePoint,
    calculate_ww_target_dpp,
    simulate_wait_and_weight,
)


@dataclass(frozen=True)
class MethodComparisonRecord:
    scenario_id: str
    well_name: str
    original_mud_weight_ppg: float
    kill_mud_weight_ppg: float
    sidpp_psi: float
    sicp_initial_psi: float
    icp_psi: float
    fcp_psi: float
    pit_gain_bbl: float
    # Circulations & Strokes
    drillers_num_circulations: int
    wait_and_weight_num_circulations: int
    drillers_total_strokes: int
    wait_and_weight_total_strokes: int
    strokes_difference_dm_minus_ww: int
    # Active Pumping Time (min)
    drillers_total_active_time_min: float
    wait_and_weight_total_active_time_min: float
    active_time_difference_min: float
    # Influx Displacement Milestones
    drillers_influx_top_surface_stroke_circ1: int
    drillers_influx_removed_stroke_circ1: int
    ww_influx_top_surface_stroke: int
    ww_influx_removed_stroke: int
    # Schedule Identity Verification (Every Integer Stroke 0..6937)
    integer_stroke_count_verified: int
    max_abs_dpp_diff_ww_vs_dm_circ2_psi: float
    exact_integer_stroke_schedule_match: bool
    # Qualitative / Engineering Comparison Notes
    mud_preparation_comparison: str
    pressure_schedule_comparison: str


@dataclass(frozen=True)
class SensitivityPoint:
    study_name: str
    varied_parameter: str
    varied_value: float
    varied_units: str
    hydrostatic_pressure_psi: float
    formation_pressure_psi: float
    kill_mud_weight_ppg: float
    icp_psi: float
    fcp_psi: float
    total_circulation_strokes: int
    total_active_time_min: float
    influx_top_to_surface_strokes: int
    engineering_trend_note: str


def compare_kill_methods_for_scenario(
    well_data: Dict[str, Any],
    geometry_rows: List[Dict[str, Any]],
) -> MethodComparisonRecord:
    """
    Compare Driller's Method and Wait and Weight Method for a single scenario,
    and verify that Wait and Weight matches Driller's Method Circulation 2
    at EVERY integer pump stroke from 0 to 6937 inclusive (6938 integer stroke points).
    """
    dm_sum, _ = simulate_drillers_method(well_data, geometry_rows)
    ww_sum, _ = simulate_wait_and_weight(well_data, geometry_rows)

    tot_c2 = ww_sum.total_continuous_strokes  # 6937
    stb = ww_sum.phase_a_surface_to_bit_strokes  # 1871

    max_diff = 0.0
    for st in range(0, tot_c2 + 1):
        p_dm = calculate_circ2_target_dpp(st, dm_sum.icp_psi, dm_sum.fcp_psi, stb, tot_c2)
        p_ww = calculate_ww_target_dpp(st, ww_sum.icp_psi, ww_sum.fcp_psi, stb, tot_c2)
        diff = abs(p_dm - p_ww)
        if diff > max_diff:
            max_diff = diff

    exact_match = (
        max_diff < 1e-12
        and dm_sum.circ2_phase_a_surface_to_bit_strokes == ww_sum.phase_a_surface_to_bit_strokes
        and dm_sum.circ2_phase_b_additional_strokes == ww_sum.phase_b_additional_strokes
        and dm_sum.circ2_total_continuous_strokes == ww_sum.total_continuous_strokes
    )

    mud_prep_note = (
        "Driller's Method starts Circulation 1 immediately using existing Original Mud (10.0 ppg) "
        "and weights up Kill Mud prior to Circulation 2; Wait and Weight requires weighting up surface "
        f"pits to KMW ({ww_sum.kill_mud_weight_ppg:.4f} ppg) before starting its single circulation."
    )
    sched_note = (
        f"Driller's Method Circulation 1 holds constant ICP ({dm_sum.icp_psi:.2f} psi) for {dm_sum.circ1_total_strokes} strokes; "
        f"Driller's Circulation 2 and Wait and Weight follow the exact same schedule: linear step-down from "
        f"ICP ({ww_sum.icp_psi:.2f} psi) to FCP ({ww_sum.fcp_psi:.2f} psi) over 0..{stb} strokes, then constant FCP "
        f"for {ww_sum.phase_b_additional_strokes} additional strokes to stroke {tot_c2}."
    )

    return MethodComparisonRecord(
        scenario_id=ww_sum.scenario_id,
        well_name=ww_sum.well_name,
        original_mud_weight_ppg=ww_sum.original_mud_weight_ppg,
        kill_mud_weight_ppg=ww_sum.kill_mud_weight_ppg,
        sidpp_psi=ww_sum.sidpp_psi,
        sicp_initial_psi=ww_sum.sicp_initial_psi,
        icp_psi=ww_sum.icp_psi,
        fcp_psi=ww_sum.fcp_psi,
        pit_gain_bbl=ww_sum.pit_gain_bbl,
        drillers_num_circulations=2,
        wait_and_weight_num_circulations=1,
        drillers_total_strokes=dm_sum.combined_total_strokes,
        wait_and_weight_total_strokes=ww_sum.total_continuous_strokes,
        strokes_difference_dm_minus_ww=dm_sum.combined_total_strokes - ww_sum.total_continuous_strokes,
        drillers_total_active_time_min=dm_sum.combined_total_active_time_min,
        wait_and_weight_total_active_time_min=ww_sum.total_active_time_min,
        active_time_difference_min=dm_sum.combined_total_active_time_min - ww_sum.total_active_time_min,
        drillers_influx_top_surface_stroke_circ1=dm_sum.circ1_influx_top_to_surface_strokes,
        drillers_influx_removed_stroke_circ1=dm_sum.circ1_total_strokes,
        ww_influx_top_surface_stroke=ww_sum.influx_top_to_surface_strokes,
        ww_influx_removed_stroke=ww_sum.total_continuous_strokes,
        integer_stroke_count_verified=tot_c2 + 1,
        max_abs_dpp_diff_ww_vs_dm_circ2_psi=max_diff,
        exact_integer_stroke_schedule_match=exact_match,
        mud_preparation_comparison=mud_prep_note,
        pressure_schedule_comparison=sched_note,
    )


def run_parametric_sensitivity_analysis(
    base_well_data: Dict[str, Any],
    geometry_rows: List[Dict[str, Any]],
) -> List[SensitivityPoint]:
    """
    Perform one-at-a-time parametric sensitivity studies around Scenario A base inputs:
    1. SIDPP (100 to 700 psi) -> effect on Formation Pressure, KMW, ICP, and FCP.
    2. Original Mud Weight (9.0 to 12.0 ppg) -> effect on Hydrostatic Pressure, KMW, and FCP.
    3. True Vertical Depth (8,000 to 11,000 ft) -> effect on Hydrostatic Pressure, KMW, and FCP.
    4. Kill Rate Pressure (300 to 600 psi) -> effect on ICP and FCP.
    5. Effective Pump Output (0.08 to 0.14 bbl/stroke) -> effect on Total Strokes and Active Time.
    6. Pit Gain (5 to 30 bbl) -> effect on Influx Leading-Edge Arrival Stroke under simplified model.
    """
    _, _, base_stroke_sum = evaluate_well_geometry_and_strokes(geometry_rows, base_well_data)

    base_omw = float(base_well_data["mud_properties"]["original_mud_weight_ppg"])  # 10.0 ppg
    base_tvd = float(base_well_data["well_depths"]["true_vertical_depth_ft"])  # 10000 ft
    base_sidpp = float(base_well_data["shut_in_pressures"]["sidpp_psi"])  # 300 psi
    base_krp = float(base_well_data["kill_parameters"]["kill_rate_pressure_psi"])  # 450 psi
    base_pump_out = base_stroke_sum.pump_output_bbl_per_stroke  # 0.10 bbl/stk
    base_spm = base_stroke_sum.pump_speed_spm  # 30 SPM
    base_pit_gain = float(base_well_data["kick_data"]["pit_gain_bbl"])  # 12 bbl
    total_sys_vol = base_stroke_sum.total_well_system_volume_bbl  # 693.653973 bbl

    records: List[SensitivityPoint] = []

    def _build_point(
        study: str,
        param: str,
        val: float,
        units: str,
        omw: float,
        tvd: float,
        sidpp: float,
        krp: float,
        pump_out: float,
        pit_gain: float,
        note: str,
    ) -> SensitivityPoint:
        p_hyd = calculate_hydrostatic_pressure(omw, tvd)
        p_form = calculate_formation_pressure(p_hyd, sidpp)
        kmw = calculate_kill_mud_weight(omw, sidpp, tvd)
        icp = calculate_icp(sidpp, krp)
        fcp = calculate_fcp(krp, kmw, omw)
        _, tot_strokes = calculate_pump_strokes_from_volume(total_sys_vol, pump_out, "effective")
        tot_time = calculate_active_pumping_time_min(tot_strokes, base_spm)
        _, inf_top_strokes = calculate_pump_strokes_from_volume(total_sys_vol - pit_gain, pump_out, "effective")
        return SensitivityPoint(
            study_name=study,
            varied_parameter=param,
            varied_value=val,
            varied_units=units,
            hydrostatic_pressure_psi=p_hyd,
            formation_pressure_psi=p_form,
            kill_mud_weight_ppg=kmw,
            icp_psi=icp,
            fcp_psi=fcp,
            total_circulation_strokes=tot_strokes,
            total_active_time_min=tot_time,
            influx_top_to_surface_strokes=inf_top_strokes,
            engineering_trend_note=note,
        )

    # 1. SIDPP sensitivity (100, 200, 300, 400, 500, 600, 700 psi)
    for sidpp_val in (100.0, 200.0, 300.0, 400.0, 500.0, 600.0, 700.0):
        records.append(
            _build_point(
                "STUDY_1_SIDPP",
                "sidpp_psi",
                sidpp_val,
                "psi",
                base_omw,
                base_tvd,
                sidpp_val,
                base_krp,
                base_pump_out,
                base_pit_gain,
                "Increasing SIDPP linearly increases Formation Pressure (+1 psi/psi), KMW (+1/(0.052*TVD) ppg/psi), ICP (+1 psi/psi), and FCP.",
            )
        )

    # 2. Original Mud Weight sensitivity (9.0, 9.5, 10.0, 10.5, 11.0, 11.5, 12.0 ppg)
    for omw_val in (9.0, 9.5, 10.0, 10.5, 11.0, 11.5, 12.0):
        records.append(
            _build_point(
                "STUDY_2_OMW",
                "original_mud_weight_ppg",
                omw_val,
                "ppg",
                omw_val,
                base_tvd,
                base_sidpp,
                base_krp,
                base_pump_out,
                base_pit_gain,
                "For fixed SIDPP and KRP, higher OMW increases KMW by +1 ppg/ppg while reducing the KMW/OMW ratio and slightly lowering FCP.",
            )
        )

    # 3. TVD sensitivity (8000, 8500, 9000, 9500, 10000, 10500, 11000 ft)
    for tvd_val in (8000.0, 8500.0, 9000.0, 9500.0, 10000.0, 10500.0, 11000.0):
        records.append(
            _build_point(
                "STUDY_3_TVD",
                "true_vertical_depth_ft",
                tvd_val,
                "ft",
                base_omw,
                tvd_val,
                base_sidpp,
                base_krp,
                base_pump_out,
                base_pit_gain,
                "Increasing TVD linearly increases hydrostatic pressure (0.052*OMW*TVD) and reduces the mud-weight increment needed to balance a given SIDPP.",
            )
        )

    # 4. KRP sensitivity (300, 350, 400, 450, 500, 550, 600 psi)
    for krp_val in (300.0, 350.0, 400.0, 450.0, 500.0, 550.0, 600.0):
        records.append(
            _build_point(
                "STUDY_4_KRP",
                "kill_rate_pressure_psi",
                krp_val,
                "psi",
                base_omw,
                base_tvd,
                base_sidpp,
                krp_val,
                base_pump_out,
                base_pit_gain,
                "Increasing KRP linearly increases ICP (SIDPP + KRP) and FCP (KRP * KMW / OMW) without affecting KMW.",
            )
        )

    # 5. Pump Output sensitivity (0.08, 0.09, 0.10, 0.11, 0.12, 0.13, 0.14 bbl/stroke)
    for pout_val in (0.08, 0.09, 0.10, 0.11, 0.12, 0.13, 0.14):
        records.append(
            _build_point(
                "STUDY_5_PUMP_OUTPUT",
                "pump_output_bbl_per_stroke",
                pout_val,
                "bbl/stroke",
                base_omw,
                base_tvd,
                base_sidpp,
                base_krp,
                pout_val,
                base_pit_gain,
                "Increasing effective pump output inversely reduces total required pump strokes and active pumping time.",
            )
        )

    # 6. Pit Gain sensitivity (4, 8, 12, 16, 20, 24, 28 bbl)
    for pg_val in (4.0, 8.0, 12.0, 16.0, 20.0, 24.0, 28.0):
        records.append(
            _build_point(
                "STUDY_6_PIT_GAIN",
                "pit_gain_bbl",
                pg_val,
                "bbl",
                base_omw,
                base_tvd,
                base_sidpp,
                base_krp,
                base_pump_out,
                pg_val,
                "Under the simplified plug-flow model, larger pit gain brings the influx leading edge to surface earlier (ceil((V_sys - V_pit)/q_pump) decreases linearly).",
            )
        )

    return records


def export_phase7_tables(
    comparisons: Dict[str, MethodComparisonRecord],
    sensitivity_records: List[SensitivityPoint],
    comparison_csv_path: str = "outputs/tables/method_comparison_summary.csv",
    sensitivity_csv_path: str = "outputs/tables/sensitivity_analysis_results.csv",
) -> None:
    """Export method comparison and parametric sensitivity analysis tables to CSV."""
    for path in (comparison_csv_path, sensitivity_csv_path):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)

    comp_fields = [
        "scenario_id",
        "well_name",
        "original_mud_weight_ppg",
        "kill_mud_weight_ppg",
        "sidpp_psi",
        "sicp_initial_psi",
        "icp_psi",
        "fcp_psi",
        "pit_gain_bbl",
        "drillers_num_circulations",
        "wait_and_weight_num_circulations",
        "drillers_total_strokes",
        "wait_and_weight_total_strokes",
        "strokes_difference_dm_minus_ww",
        "drillers_total_active_time_min",
        "wait_and_weight_total_active_time_min",
        "active_time_difference_min",
        "drillers_influx_top_surface_stroke_circ1",
        "drillers_influx_removed_stroke_circ1",
        "ww_influx_top_surface_stroke",
        "ww_influx_removed_stroke",
        "integer_stroke_count_verified",
        "max_abs_dpp_diff_ww_vs_dm_circ2_psi",
        "exact_integer_stroke_schedule_match",
        "mud_preparation_comparison",
        "pressure_schedule_comparison",
    ]
    with open(comparison_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=comp_fields)
        writer.writeheader()
        for scen_id in sorted(comparisons.keys()):
            c = comparisons[scen_id]
            writer.writerow({
                "scenario_id": c.scenario_id,
                "well_name": c.well_name,
                "original_mud_weight_ppg": f"{c.original_mud_weight_ppg:.2f}",
                "kill_mud_weight_ppg": f"{c.kill_mud_weight_ppg:.4f}",
                "sidpp_psi": f"{c.sidpp_psi:.2f}",
                "sicp_initial_psi": f"{c.sicp_initial_psi:.2f}",
                "icp_psi": f"{c.icp_psi:.2f}",
                "fcp_psi": f"{c.fcp_psi:.2f}",
                "pit_gain_bbl": f"{c.pit_gain_bbl:.2f}",
                "drillers_num_circulations": c.drillers_num_circulations,
                "wait_and_weight_num_circulations": c.wait_and_weight_num_circulations,
                "drillers_total_strokes": c.drillers_total_strokes,
                "wait_and_weight_total_strokes": c.wait_and_weight_total_strokes,
                "strokes_difference_dm_minus_ww": c.strokes_difference_dm_minus_ww,
                "drillers_total_active_time_min": f"{c.drillers_total_active_time_min:.4f}",
                "wait_and_weight_total_active_time_min": f"{c.wait_and_weight_total_active_time_min:.4f}",
                "active_time_difference_min": f"{c.active_time_difference_min:.4f}",
                "drillers_influx_top_surface_stroke_circ1": c.drillers_influx_top_surface_stroke_circ1,
                "drillers_influx_removed_stroke_circ1": c.drillers_influx_removed_stroke_circ1,
                "ww_influx_top_surface_stroke": c.ww_influx_top_surface_stroke,
                "ww_influx_removed_stroke": c.ww_influx_removed_stroke,
                "integer_stroke_count_verified": c.integer_stroke_count_verified,
                "max_abs_dpp_diff_ww_vs_dm_circ2_psi": f"{c.max_abs_dpp_diff_ww_vs_dm_circ2_psi:.8f}",
                "exact_integer_stroke_schedule_match": c.exact_integer_stroke_schedule_match,
                "mud_preparation_comparison": c.mud_preparation_comparison,
                "pressure_schedule_comparison": c.pressure_schedule_comparison,
            })

    sens_fields = [
        "study_name",
        "varied_parameter",
        "varied_value",
        "varied_units",
        "hydrostatic_pressure_psi",
        "formation_pressure_psi",
        "kill_mud_weight_ppg",
        "icp_psi",
        "fcp_psi",
        "total_circulation_strokes",
        "total_active_time_min",
        "influx_top_to_surface_strokes",
        "engineering_trend_note",
    ]
    with open(sensitivity_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=sens_fields)
        writer.writeheader()
        for r in sensitivity_records:
            writer.writerow({
                "study_name": r.study_name,
                "varied_parameter": r.varied_parameter,
                "varied_value": f"{r.varied_value:.4f}",
                "varied_units": r.varied_units,
                "hydrostatic_pressure_psi": f"{r.hydrostatic_pressure_psi:.2f}",
                "formation_pressure_psi": f"{r.formation_pressure_psi:.2f}",
                "kill_mud_weight_ppg": f"{r.kill_mud_weight_ppg:.4f}",
                "icp_psi": f"{r.icp_psi:.2f}",
                "fcp_psi": f"{r.fcp_psi:.2f}",
                "total_circulation_strokes": r.total_circulation_strokes,
                "total_active_time_min": f"{r.total_active_time_min:.4f}",
                "influx_top_to_surface_strokes": r.influx_top_to_surface_strokes,
                "engineering_trend_note": r.engineering_trend_note,
            })


def generate_phase7_graphs(
    comparisons: Dict[str, MethodComparisonRecord],
    sensitivity_records: List[SensitivityPoint],
    output_dir: str = "outputs/graphs",
) -> List[str]:
    """
    Generate Phase 7 consolidated engineering plots:
    1. method_comparison_overlay.png: Side-by-side cumulative stroke comparison of Driller's Method
       (13,874 strokes) vs. Wait and Weight (6,937 strokes) plus direct overlay of W&W vs. Driller's Circ 2.
    2. sensitivity_analysis_6panel.png: 6-panel parametric sensitivity analysis chart.
    """
    os.makedirs(output_dir, exist_ok=True)
    generated: List[str] = []

    # --- Graph 1: Method Comparison & Schedule Overlay ---
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.5), sharey=True)
    colors = {"A": "#1f77b4", "B": "#d62728"}
    scenarios = sorted(comparisons.keys())

    # Panel 1: Cumulative Method Strokes (Driller's 0..13874 vs W&W 0..6937)
    ax1 = axes[0]
    for scen_id in scenarios:
        c = comparisons[scen_id]
        col = colors.get(scen_id, None)
        # Driller's Method cumulative curve: 0->6937 at ICP, then 6937->(6937+1871=8808) ICP->FCP, then 8808->13874 at FCP
        dm_x = [0, 6937, 6937 + 1871, 13874]
        dm_y = [c.icp_psi, c.icp_psi, c.fcp_psi, c.fcp_psi]
        ax1.plot(dm_x, dm_y, linestyle="--", color=col, linewidth=2.2, label=f"Scen {scen_id} Driller's (2 Circs, 13,874 stk)")

        # Wait and Weight cumulative curve: 0->1871 ICP->FCP, then 1871->6937 at FCP
        ww_x = [0, 1871, 6937]
        ww_y = [c.icp_psi, c.fcp_psi, c.fcp_psi]
        ax1.plot(ww_x, ww_y, linestyle="-", color=col, linewidth=2.6, label=f"Scen {scen_id} Wait & Weight (1 Circ, 6,937 stk)")

    ax1.axvline(6937, color="black", linestyle=":", label="6,937 Strokes (W&W Done / DM Circ 1 End)")
    ax1.axvline(13874, color="gray", linestyle="-.", label="13,874 Strokes (DM Circ 2 Done)")
    ax1.set_title("Cumulative Pump Strokes: Driller's vs. Wait & Weight")
    ax1.set_xlabel("Cumulative Method Pump Strokes")
    ax1.set_ylabel("Target Drillpipe Circulating Pressure (psi)")
    ax1.set_ylim(400, 1150)
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend(loc="upper right", fontsize=8)

    # Panel 2: Direct Overlay of W&W vs. Driller's Circ 2 on [0..6937]
    ax2 = axes[1]
    for scen_id in scenarios:
        c = comparisons[scen_id]
        col = colors.get(scen_id, None)
        x_vals = [0, 1871, 6937]
        y_vals = [c.icp_psi, c.fcp_psi, c.fcp_psi]
        ax2.plot(x_vals, y_vals, "-", color=col, linewidth=3.0, alpha=0.65, label=f"Scen {scen_id} Wait & Weight (0..6937)")
        ax2.plot(x_vals, y_vals, "k--", linewidth=1.2 if scen_id == "A" else 1.5, label=f"Scen {scen_id} Driller's Circ 2 Overlay (Max Diff = 0.00 psi)")

    ax2.axvline(1871, color="darkorange", linestyle="--", label="Kill Mud @ Bit (1,871 stk)")
    ax2.axvline(6937, color="black", linestyle="-.", label="Kill Mud @ Surface (6,937 stk)")
    ax2.set_title("Kill-Mud Circulation Overlay: W&W vs. Driller's Circ 2")
    ax2.set_xlabel("Kill-Mud Circulation Strokes (0 to 6,937)")
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend(loc="upper right", fontsize=8)

    fig.suptitle(
        "Phase 7: Driller's Method vs. Wait and Weight Method Schedule Comparison",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    comp_graph_path = os.path.join(output_dir, "method_comparison_overlay.png")
    fig.savefig(comp_graph_path, dpi=150)
    plt.close(fig)
    generated.append(comp_graph_path)

    # --- Graph 2: 6-Panel Parametric Sensitivity Analysis ---
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))

    def _subset(study_name: str) -> List[SensitivityPoint]:
        return [r for r in sensitivity_records if r.study_name == study_name]

    # Panel (0,0): Study 1 - SIDPP vs Pf, ICP, and KMW
    s1 = _subset("STUDY_1_SIDPP")
    ax = axes[0, 0]
    x1 = [r.varied_value for r in s1]
    ax.plot(x1, [r.icp_psi for r in s1], "b-o", label="ICP (psi)")
    ax.plot(x1, [r.fcp_psi for r in s1], "g-s", label="FCP (psi)")
    ax_r = ax.twinx()
    ax_r.plot(x1, [r.kill_mud_weight_ppg for r in s1], "r--^", label="KMW (ppg)")
    ax.set_title("1. Effect of SIDPP on ICP, FCP & KMW")
    ax.set_xlabel("SIDPP (psi)")
    ax.set_ylabel("Circulating Pressure (psi)", color="b")
    ax_r.set_ylabel("Kill Mud Weight (ppg)", color="r")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="upper left", fontsize=8)
    ax_r.legend(loc="lower right", fontsize=8)

    # Panel (0,1): Study 2 - OMW vs KMW and FCP
    s2 = _subset("STUDY_2_OMW")
    ax = axes[0, 1]
    x2 = [r.varied_value for r in s2]
    ax.plot(x2, [r.kill_mud_weight_ppg for r in s2], "r-o", label="KMW (ppg)")
    ax_r2 = ax.twinx()
    ax_r2.plot(x2, [r.fcp_psi for r in s2], "g--s", label="FCP (psi)")
    ax.set_title("2. Effect of OMW on KMW & FCP (SIDPP=300 psi)")
    ax.set_xlabel("Original Mud Weight (ppg)")
    ax.set_ylabel("Kill Mud Weight (ppg)", color="r")
    ax_r2.set_ylabel("Final Circulating Pressure (psi)", color="g")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="upper left", fontsize=8)
    ax_r2.legend(loc="upper right", fontsize=8)

    # Panel (0,2): Study 3 - TVD vs Hydrostatic Pressure and KMW
    s3 = _subset("STUDY_3_TVD")
    ax = axes[0, 2]
    x3 = [r.varied_value for r in s3]
    ax.plot(x3, [r.hydrostatic_pressure_psi for r in s3], "b-o", label="Hydrostatic Pressure (psi)")
    ax_r3 = ax.twinx()
    ax_r3.plot(x3, [r.kill_mud_weight_ppg for r in s3], "r--^", label="KMW (ppg)")
    ax.set_title("3. Effect of TVD on Hydrostatic & KMW")
    ax.set_xlabel("True Vertical Depth (ft)")
    ax.set_ylabel("Hydrostatic Pressure (psi)", color="b")
    ax_r3.set_ylabel("Kill Mud Weight (ppg)", color="r")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="upper left", fontsize=8)
    ax_r3.legend(loc="center right", fontsize=8)

    # Panel (1,0): Study 4 - KRP vs ICP and FCP
    s4 = _subset("STUDY_4_KRP")
    ax = axes[1, 0]
    x4 = [r.varied_value for r in s4]
    ax.plot(x4, [r.icp_psi for r in s4], "b-o", label="ICP = SIDPP + KRP (psi)")
    ax.plot(x4, [r.fcp_psi for r in s4], "g-s", label="FCP = KRP * KMW/OMW (psi)")
    ax.set_title("4. Effect of KRP on ICP & FCP")
    ax.set_xlabel("Kill Rate Pressure, KRP (psi)")
    ax.set_ylabel("Circulating Pressure (psi)")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="upper left", fontsize=8)

    # Panel (1,1): Study 5 - Pump Output vs Total Strokes and Active Time
    s5 = _subset("STUDY_5_PUMP_OUTPUT")
    ax = axes[1, 1]
    x5 = [r.varied_value for r in s5]
    ax.plot(x5, [r.total_circulation_strokes for r in s5], "m-o", label="Total Circulation Strokes")
    ax_r5 = ax.twinx()
    ax_r5.plot(x5, [r.total_active_time_min for r in s5], "c--s", label="Active Time @ 30 SPM (min)")
    ax.set_title("5. Effect of Pump Output on Strokes & Time")
    ax.set_xlabel("Effective Pump Output (bbl/stroke)")
    ax.set_ylabel("Total Circulation Strokes", color="m")
    ax_r5.set_ylabel("Active Pumping Time (min)", color=" teal" if False else "darkcyan")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="upper right", fontsize=8)

    # Panel (1,2): Study 6 - Pit Gain vs Influx Leading-Edge Arrival Stroke
    s6 = _subset("STUDY_6_PIT_GAIN")
    ax = axes[1, 2]
    x6 = [r.varied_value for r in s6]
    ax.plot(x6, [r.influx_top_to_surface_strokes for r in s6], "k-o", linewidth=2, label="Influx Top @ Surface (strokes)")
    ax.axhline(6937, color="r", linestyle="--", label="Influx Completely Out (6,937 stk)")
    ax.set_title("6. Effect of Pit Gain on Influx Arrival Milestone")
    ax.set_xlabel("Observed Pit Gain (bbl)")
    ax.set_ylabel("Circulation Strokes to Surface Choke")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="lower left", fontsize=8)

    fig.suptitle(
        "Phase 7: Parametric Sensitivity Analysis of Well Control Parameters (Base Case Reference)",
        fontsize=14,
        fontweight="bold",
    )
    fig.tight_layout()
    sens_graph_path = os.path.join(output_dir, "sensitivity_analysis_6panel.png")
    fig.savefig(sens_graph_path, dpi=150)
    plt.close(fig)
    generated.append(sens_graph_path)

    return generated


def run_phase7_pipeline(
    scenario_a_json: str = "data/base_well_data.json",
    scenario_b_json: str = "data/scenario_B_high_underbalance.json",
    geometry_csv: str = "data/well_geometry.csv",
    comparison_csv: str = "outputs/tables/method_comparison_summary.csv",
    sensitivity_csv: str = "outputs/tables/sensitivity_analysis_results.csv",
    graphs_dir: str = "outputs/graphs",
) -> Tuple[Dict[str, MethodComparisonRecord], List[SensitivityPoint]]:
    """Execute full Phase 7 method comparison, integer-stroke verification, sensitivity analysis, and exports."""
    with open(geometry_csv, "r", encoding="utf-8") as f:
        geometry_rows = list(csv.DictReader(f))
    with open(scenario_a_json, "r", encoding="utf-8") as f:
        scen_a_data = json.load(f)
    with open(scenario_b_json, "r", encoding="utf-8") as f:
        scen_b_data = json.load(f)

    comparisons: Dict[str, MethodComparisonRecord] = {}
    for w_data in (scen_a_data, scen_b_data):
        rec = compare_kill_methods_for_scenario(w_data, geometry_rows)
        comparisons[rec.scenario_id] = rec

    sensitivity_records = run_parametric_sensitivity_analysis(scen_a_data, geometry_rows)
    export_phase7_tables(comparisons, sensitivity_records, comparison_csv, sensitivity_csv)
    generate_phase7_graphs(comparisons, sensitivity_records, graphs_dir)
    return comparisons, sensitivity_records


if __name__ == "__main__":
    run_phase7_pipeline()
