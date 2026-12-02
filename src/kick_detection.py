"""
Phase 3: Kick Detection and Diagnosis Module
Educational Well Control Simulator (Field Units)

Evaluates raw pre-shut-in time-series sensor measurements to identify warning
indicators, return-flow deficits, suspected influx conditions, single-point
flow-check observations, and shut-in containment states without relying on
pre-calculated anomaly flags.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional
import csv
import math
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


@dataclass(frozen=True)
class KickDetectionThresholds:
    """
    Configurable, explicitly documented hypothetical thresholds for educational
    kick-detection analysis.
    """
    pit_gain_warning_bbl: float = 2.0
    pit_gain_suspected_bbl: float = 5.0
    flow_imbalance_warning_gpm: float = 15.0
    flow_imbalance_suspected_gpm: float = 40.0
    flow_deficit_warning_gpm: float = 15.0
    pump_off_flow_tolerance_gpm: float = 5.0
    spp_drop_supporting_psi: float = 25.0


@dataclass(frozen=True)
class KickDetectionRecord:
    scenario_id: str
    time_min_before_shut_in: float
    pump_status: str
    bop_status: str
    flow_in_rate_gpm: float
    flow_out_rate_gpm: float
    flow_imbalance_gpm: float
    standpipe_pressure_psi: float
    spp_change_from_baseline_psi: float
    pit_gain_bbl: float
    pit_gain_delta_bbl: float
    pit_gain_indicator: bool
    flow_imbalance_indicator: bool
    flow_deficit_indicator: bool
    pump_off_flow_indicator: bool
    spp_supporting_indicator: bool
    diagnosis_classification: str
    engineering_interpretation: str


def _validate_finite_float(val: object, name: str) -> float:
    """Validate that val is a finite int or float (rejecting booleans, strings, None, NaN, inf) with ValueError."""
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be a finite int or float, got {val!r} ({type(val).__name__}).")
    f_val = float(val)
    if not math.isfinite(f_val):
        raise ValueError(f"{name} must be finite, got {f_val}.")
    return f_val


def _validate_csv_or_dict_number(val: object, name: str) -> float:
    """Parse a numeric value from a dict or CSV row, rejecting booleans and non-finite values with ValueError."""
    if isinstance(val, bool) or val is None:
        raise ValueError(f"{name} must be a finite number, got {val!r}.")
    try:
        f_val = float(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a number, got {val!r}.") from exc
    if not math.isfinite(f_val):
        raise ValueError(f"{name} must be finite, got {f_val}.")
    return f_val


def _validate_finite_number_non_negative(val: object, name: str) -> float:
    f_val = _validate_csv_or_dict_number(val, name)
    if f_val < 0.0:
        raise ValueError(f"{name} cannot be negative, got {f_val}.")
    return f_val


def validate_thresholds(thresholds: KickDetectionThresholds) -> None:
    """
    Validate that all configured detection thresholds are strict numeric (int/float),
    finite, and strictly positive, raising ValueError for any invalid input.
    """
    if not isinstance(thresholds, KickDetectionThresholds):
        raise ValueError("thresholds must be an instance of KickDetectionThresholds.")

    validated: Dict[str, float] = {}
    for field_name in (
        "pit_gain_warning_bbl",
        "pit_gain_suspected_bbl",
        "flow_imbalance_warning_gpm",
        "flow_imbalance_suspected_gpm",
        "flow_deficit_warning_gpm",
        "pump_off_flow_tolerance_gpm",
        "spp_drop_supporting_psi",
    ):
        val = _validate_finite_float(getattr(thresholds, field_name), field_name)
        if val <= 0.0:
            raise ValueError(f"Threshold {field_name} must be strictly positive.")
        validated[field_name] = val

    if validated["pit_gain_suspected_bbl"] < validated["pit_gain_warning_bbl"]:
        raise ValueError("pit_gain_suspected_bbl must be >= pit_gain_warning_bbl.")
    if validated["flow_imbalance_suspected_gpm"] < validated["flow_imbalance_warning_gpm"]:
        raise ValueError("flow_imbalance_suspected_gpm must be >= flow_imbalance_warning_gpm.")


def evaluate_single_reading(
    row: Dict[str, object],
    thresholds: KickDetectionThresholds = KickDetectionThresholds(),
    baseline_spp_psi: Optional[float] = None,
    previous_pit_gain_bbl: float = 0.0,
) -> KickDetectionRecord:
    """
    Evaluate a single raw sensor reading against configurable thresholds.

    Engineering notes:
    - Individual indicators do not independently confirm a kick.
    - Material under-return (flow_out << flow_in) is classified as RETURN_FLOW_DEFICIT,
      indicating possible lost circulation without independently confirming or excluding
      a simultaneous influx.
    - A single pump-off flow observation is classified as FLOW_CHECK_FLOW_OBSERVED
      without claiming persistent flow from a single point reading.
    - When BOP is CLOSED, pit_gain_bbl is the recorded surface active-pit volume
      increase (mud displaced prior to shut-in), while BOP closure contains the
      influx within the wellbore.
    """
    validate_thresholds(thresholds)

    scenario_id = str(row.get("scenario_id", "")).strip()
    if not scenario_id:
        raise ValueError("scenario_id must be a non-empty string.")

    time_min = _validate_csv_or_dict_number(row.get("time_min_before_shut_in"), "time_min_before_shut_in")

    pump_status = str(row.get("pump_status", "")).strip().upper()
    if pump_status not in ("ON", "OFF"):
        raise ValueError(f"pump_status must be 'ON' or 'OFF', got {pump_status!r}.")

    bop_status = str(row.get("bop_status", "")).strip().upper()
    if bop_status not in ("OPEN", "CLOSED"):
        raise ValueError(f"bop_status must be 'OPEN' or 'CLOSED', got {bop_status!r}.")

    flow_in = _validate_finite_number_non_negative(row.get("flow_in_rate_gpm"), "flow_in_rate_gpm")
    flow_out = _validate_finite_number_non_negative(row.get("flow_out_rate_gpm"), "flow_out_rate_gpm")
    spp = _validate_finite_number_non_negative(row.get("standpipe_pressure_psi"), "standpipe_pressure_psi")
    pit_gain = _validate_finite_number_non_negative(row.get("pit_gain_bbl"), "pit_gain_bbl")
    prev_pit = _validate_finite_number_non_negative(previous_pit_gain_bbl, "previous_pit_gain_bbl")

    if pump_status == "OFF" and flow_in > 0.0:
        raise ValueError("Physical inconsistency: flow_in_rate_gpm > 0 while pump_status is OFF.")
    if bop_status == "CLOSED" and pump_status == "ON":
        raise ValueError("Operational error: pump_status cannot be ON while bop_status is CLOSED during shut-in.")

    # Calculate flow imbalance = flow-out minus flow-in
    flow_imbalance = flow_out - flow_in
    pit_gain_delta = pit_gain - prev_pit

    if baseline_spp_psi is not None and pump_status == "ON":
        base_spp = _validate_finite_number_non_negative(baseline_spp_psi, "baseline_spp_psi")
        spp_change = spp - base_spp
    else:
        spp_change = 0.0

    # Evaluate individual indicators
    pit_gain_ind = pit_gain >= thresholds.pit_gain_warning_bbl
    flow_imb_ind = (
        pump_status == "ON"
        and bop_status == "OPEN"
        and flow_imbalance >= thresholds.flow_imbalance_warning_gpm
    )
    flow_def_ind = (
        pump_status == "ON"
        and bop_status == "OPEN"
        and (-flow_imbalance) >= thresholds.flow_deficit_warning_gpm
    )
    pump_off_flow_ind = (
        pump_status == "OFF"
        and bop_status == "OPEN"
        and flow_out >= thresholds.pump_off_flow_tolerance_gpm
    )
    spp_supp_ind = (
        pump_status == "ON"
        and baseline_spp_psi is not None
        and (-spp_change) >= thresholds.spp_drop_supporting_psi
    )

    # Classification logic
    if bop_status == "CLOSED":
        classification = "SHUT_IN_BOP_CLOSED"
        interpretation = (
            "BOP is CLOSED and pumps are OFF. Zero surface flow-out reflects mechanical shut-in "
            "containing the influx within the well, NOT disappearance of the kick; the recorded "
            f"pit gain ({pit_gain:.1f} bbl) is the cumulative surface pit volume increase measured "
            "prior to BOP closure."
        )
    elif pump_status == "OFF" and bop_status == "OPEN":
        if pump_off_flow_ind:
            classification = "FLOW_CHECK_FLOW_OBSERVED"
            interpretation = (
                f"Single pump-off flow-check observation with BOP OPEN: return flow ({flow_out:.1f} GPM) "
                f"observed at surface with recorded pit gain of {pit_gain:.1f} bbl. Indicates well is "
                "flowing with pumps off at this reading; this observation warrants evaluation under "
                "approved well-control procedures."
            )
        else:
            classification = "FLOW_CHECK_STATIC"
            interpretation = (
                "Pump-off flow-check observation with BOP OPEN: return flow is within static tolerance."
            )
    elif flow_def_ind:
        classification = "RETURN_FLOW_DEFICIT"
        interpretation = (
            f"Return flow is materially below flow-in (flow imbalance = {flow_imbalance:.1f} GPM). "
            "Indicates possible lost circulation (not normal drilling) and does not independently "
            "confirm or exclude a simultaneous influx; warrants evaluation under approved "
            "well-control procedures."
        )
    else:
        # Pumps ON, BOP OPEN, no material return-flow deficit
        high_pit = pit_gain >= thresholds.pit_gain_suspected_bbl
        high_flow = flow_imbalance >= thresholds.flow_imbalance_suspected_gpm

        if (high_pit and flow_imb_ind) or (high_flow and pit_gain_ind):
            classification = "SUSPECTED_INFLUX"
            supp_text = (
                f" accompanied by supporting SPP decrease ({spp_change:.1f} psi)"
                if spp_supp_ind else ""
            )
            interpretation = (
                f"Multiple primary indicators elevated simultaneously (flow imbalance = +{flow_imbalance:.1f} GPM, "
                f"pit gain = {pit_gain:.1f} bbl){supp_text}. Suspected wellbore influx; observation "
                "warrants evaluation under approved well-control procedures."
            )
        elif pit_gain_ind or flow_imb_ind or spp_supp_ind:
            classification = "WARNING_INDICATORS"
            active_list = []
            if flow_imb_ind:
                active_list.append(f"positive flow imbalance (+{flow_imbalance:.1f} GPM)")
            if pit_gain_ind:
                active_list.append(f"pit volume increase ({pit_gain:.1f} bbl)")
            if spp_supp_ind:
                active_list.append(f"supporting SPP drop ({spp_change:.1f} psi)")
            joined = ", ".join(active_list)
            interpretation = (
                f"Early warning indicators detected ({joined}). Individual indicators do not independently "
                "confirm a kick; observation warrants evaluation under approved well-control procedures."
            )
        else:
            classification = "NORMAL_DRILLING"
            interpretation = (
                "Normal drilling baseline: flow-out matches flow-in within tolerance, no anomalous pit gain, "
                "and stable standpipe pressure."
            )

    return KickDetectionRecord(
        scenario_id=scenario_id,
        time_min_before_shut_in=time_min,
        pump_status=pump_status,
        bop_status=bop_status,
        flow_in_rate_gpm=flow_in,
        flow_out_rate_gpm=flow_out,
        flow_imbalance_gpm=flow_imbalance,
        standpipe_pressure_psi=spp,
        spp_change_from_baseline_psi=spp_change,
        pit_gain_bbl=pit_gain,
        pit_gain_delta_bbl=pit_gain_delta,
        pit_gain_indicator=pit_gain_ind,
        flow_imbalance_indicator=flow_imb_ind,
        flow_deficit_indicator=flow_def_ind,
        pump_off_flow_indicator=pump_off_flow_ind,
        spp_supporting_indicator=spp_supp_ind,
        diagnosis_classification=classification,
        engineering_interpretation=interpretation,
    )


def analyze_kick_detection_dataset(
    csv_path: str,
    thresholds: KickDetectionThresholds = KickDetectionThresholds(),
) -> Dict[str, List[KickDetectionRecord]]:
    """
    Load raw kick detection readings from CSV, group separately by scenario_id
    (e.g., Scenario A and Scenario B), and evaluate each sequence chronologically.
    """
    validate_thresholds(thresholds)
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError("CSV file is empty or missing header.")
        if "flow_out_anomaly" in reader.fieldnames:
            raise ValueError("Dataset must not contain pre-calculated 'flow_out_anomaly' column.")
        rows = list(reader)

    if not rows:
        raise ValueError("No data rows found in kick detection CSV.")

    grouped_raw: Dict[str, List[Dict[str, object]]] = {}
    for row in rows:
        scen = str(row.get("scenario_id", "")).strip()
        if not scen:
            raise ValueError("Row missing scenario_id.")
        grouped_raw.setdefault(scen, []).append(row)

    results_by_scenario: Dict[str, List[KickDetectionRecord]] = {}
    for scen_id, scen_rows in grouped_raw.items():
        sorted_rows = sorted(
            scen_rows,
            key=lambda r: _validate_csv_or_dict_number(r.get("time_min_before_shut_in"), "time_min_before_shut_in")
        )
        baseline_spp: Optional[float] = None
        prev_pit = 0.0
        scen_records: List[KickDetectionRecord] = []

        for idx, r in enumerate(sorted_rows):
            if idx == 0 and str(r.get("pump_status", "")).strip().upper() == "ON":
                baseline_spp = _validate_finite_number_non_negative(
                    r.get("standpipe_pressure_psi"), "standpipe_pressure_psi"
                )
            rec = evaluate_single_reading(
                row=r,
                thresholds=thresholds,
                baseline_spp_psi=baseline_spp,
                previous_pit_gain_bbl=prev_pit,
            )
            prev_pit = rec.pit_gain_bbl
            scen_records.append(rec)

        results_by_scenario[scen_id] = scen_records

    return results_by_scenario


def export_kick_detection_results_csv(
    results_by_scenario: Dict[str, List[KickDetectionRecord]],
    output_csv_path: str,
) -> None:
    """Export evaluated kick-detection records for all scenarios to CSV."""
    os.makedirs(os.path.dirname(os.path.abspath(output_csv_path)), exist_ok=True)
    fieldnames = [
        "scenario_id",
        "time_min_before_shut_in",
        "pump_status",
        "bop_status",
        "flow_in_rate_gpm",
        "flow_out_rate_gpm",
        "flow_imbalance_gpm",
        "standpipe_pressure_psi",
        "spp_change_from_baseline_psi",
        "pit_gain_bbl",
        "pit_gain_delta_bbl",
        "pit_gain_indicator",
        "flow_imbalance_indicator",
        "flow_deficit_indicator",
        "pump_off_flow_indicator",
        "spp_supporting_indicator",
        "diagnosis_classification",
        "engineering_interpretation",
    ]
    with open(output_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for scen_id in sorted(results_by_scenario.keys()):
            for rec in results_by_scenario[scen_id]:
                writer.writerow({k: getattr(rec, k) for k in fieldnames})


def generate_kick_detection_graphs(
    results_by_scenario: Dict[str, List[KickDetectionRecord]],
    output_dir: str,
    thresholds: KickDetectionThresholds = KickDetectionThresholds(),
) -> List[str]:
    """
    Generate separate engineering plots for:
    1. Flow rates (Flow-In, Flow-Out, and Flow Imbalance for Scenarios A & B)
    2. Pit gain (Cumulative Pit Gain vs. Time for Scenarios A & B)
    3. Standpipe pressure (SPP vs. Time as supporting indicator for Scenarios A & B)
    """
    validate_thresholds(thresholds)
    os.makedirs(output_dir, exist_ok=True)
    generated_files: List[str] = []

    scenarios = sorted(results_by_scenario.keys())

    # 1. Flow Rates Graph
    fig, axes = plt.subplots(1, len(scenarios), figsize=(12, 5), sharey=True)
    if len(scenarios) == 1:
        axes = [axes]
    for ax, scen_id in zip(axes, scenarios):
        recs = results_by_scenario[scen_id]
        times = [r.time_min_before_shut_in for r in recs]
        f_in = [r.flow_in_rate_gpm for r in recs]
        f_out = [r.flow_out_rate_gpm for r in recs]
        f_imb = [r.flow_imbalance_gpm for r in recs]

        ax.plot(times, f_in, "b--o", label="Flow-In Rate (GPM)", linewidth=2)
        ax.plot(times, f_out, "r-s", label="Flow-Out Rate (GPM)", linewidth=2)
        ax.plot(times, f_imb, "g-.^", label="Flow Imbalance (Out - In, GPM)", linewidth=2)
        ax.axvline(-1.0, color="orange", linestyle=":", label="Pumps OFF (Flow Check)")
        ax.axvline(0.0, color="black", linestyle="--", label="BOP CLOSED (Shut-In)")
        ax.set_title(f"Scenario {scen_id}: Pre-Shut-In Flow Rates")
        ax.set_xlabel("Time Before Shut-In (min)")
        ax.set_ylabel("Flow Rate (GPM)")
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend(loc="upper left", fontsize=8)

    fig.suptitle("Phase 3 Kick Detection: Flow-In, Flow-Out & Flow Imbalance", fontsize=13, fontweight="bold")
    fig.tight_layout()
    flow_graph_path = os.path.join(output_dir, "kick_detection_flow_rates.png")
    fig.savefig(flow_graph_path, dpi=150)
    plt.close(fig)
    generated_files.append(flow_graph_path)

    # 2. Pit Gain Graph
    fig, ax = plt.subplots(figsize=(8, 5))
    markers = {"A": "o", "B": "s"}
    colors = {"A": "#1f77b4", "B": "#d62728"}
    for scen_id in scenarios:
        recs = results_by_scenario[scen_id]
        times = [r.time_min_before_shut_in for r in recs]
        pits = [r.pit_gain_bbl for r in recs]
        ax.plot(
            times,
            pits,
            marker=markers.get(scen_id, "o"),
            color=colors.get(scen_id, None),
            linewidth=2.2,
            label=f"Scenario {scen_id} Pit Gain (bbl)",
        )

    ax.axhline(
        thresholds.pit_gain_warning_bbl,
        color="goldenrod",
        linestyle="--",
        label=f"Warning Threshold ({thresholds.pit_gain_warning_bbl:.1f} bbl)",
    )
    ax.axhline(
        thresholds.pit_gain_suspected_bbl,
        color="darkred",
        linestyle="-.",
        label=f"Suspected Influx Threshold ({thresholds.pit_gain_suspected_bbl:.1f} bbl)",
    )
    ax.axvline(0.0, color="black", linestyle=":", label="BOP CLOSED (Shut-In)")
    ax.set_title("Phase 3 Kick Detection: Cumulative Pit Volume Gain Before Shut-In", fontweight="bold")
    ax.set_xlabel("Time Before Shut-In (min)")
    ax.set_ylabel("Cumulative Pit Gain (bbl)")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="upper left")
    fig.tight_layout()
    pit_graph_path = os.path.join(output_dir, "kick_detection_pit_gain.png")
    fig.savefig(pit_graph_path, dpi=150)
    plt.close(fig)
    generated_files.append(pit_graph_path)

    # 3. Standpipe Pressure (SPP) Graph
    fig, ax = plt.subplots(figsize=(8, 5))
    for scen_id in scenarios:
        recs = results_by_scenario[scen_id]
        times = [r.time_min_before_shut_in for r in recs]
        spps = [r.standpipe_pressure_psi for r in recs]
        ax.plot(
            times,
            spps,
            marker=markers.get(scen_id, "o"),
            color=colors.get(scen_id, None),
            linewidth=2.2,
            label=f"Scenario {scen_id} Standpipe Pressure (psi)",
        )

    ax.axvline(-1.0, color="orange", linestyle="--", label="Pumps OFF for Flow Check (SPP -> 0 psi)")
    ax.axvline(0.0, color="black", linestyle=":", label="BOP CLOSED (Shut-In)")
    ax.set_title("Phase 3 Kick Detection: Standpipe Pressure (Supporting Indicator)", fontweight="bold")
    ax.set_xlabel("Time Before Shut-In (min)")
    ax.set_ylabel("Standpipe Pressure (psi)")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="lower left")
    fig.tight_layout()
    spp_graph_path = os.path.join(output_dir, "kick_detection_standpipe_pressure.png")
    fig.savefig(spp_graph_path, dpi=150)
    plt.close(fig)
    generated_files.append(spp_graph_path)

    return generated_files


def run_phase3_pipeline(
    input_csv_path: str = "data/kick_detection_readings.csv",
    output_csv_path: str = "outputs/tables/kick_detection_results.csv",
    output_graphs_dir: str = "outputs/graphs",
    thresholds: KickDetectionThresholds = KickDetectionThresholds(),
) -> Dict[str, List[KickDetectionRecord]]:
    """Execute full Phase 3 analysis, CSV export, and graph generation."""
    results = analyze_kick_detection_dataset(input_csv_path, thresholds=thresholds)
    export_kick_detection_results_csv(results, output_csv_path)
    generate_kick_detection_graphs(results, output_graphs_dir, thresholds=thresholds)
    return results


if __name__ == "__main__":
    run_phase3_pipeline()
