"""
Phase 4: Well Geometry, Capacity and Pump-Stroke Calculations Module
Educational Well Control Simulator (Field Units)

Calculates drillstring internal capacities/volumes, overlapping annular interval
capacities/volumes using Measured Depth (MD) intervals (never TVD), and pump-stroke
schedules with ceiling rounding applied to total volumes.
"""

from dataclasses import dataclass
from typing import Dict, List, Any, Tuple
import csv
import json
import math
import os

CAPACITY_CONSTANT = 1029.4  # in^2 / (bbl / ft)
well_bore_types = ("casing", "open_hole")
tubular_types = ("drill_pipe", "drill_collars")


@dataclass(frozen=True)
class DrillstringSectionResult:
    section_id: str
    component_type: str
    description: str
    top_md_ft: float
    bottom_md_ft: float
    length_md_ft: float
    tubular_od_in: float
    tubular_id_in: float
    capacity_bbl_per_ft: float
    volume_bbl: float


@dataclass(frozen=True)
class AnnularIntervalResult:
    interval_id: str
    bore_section_id: str
    bore_type: str
    tubular_section_id: str
    tubular_type: str
    description: str
    top_md_ft: float
    bottom_md_ft: float
    length_md_ft: float
    bore_diameter_in: float
    tubular_od_in: float
    capacity_bbl_per_ft: float
    volume_bbl: float


@dataclass(frozen=True)
class PumpStrokeSummary:
    well_name: str
    total_md_ft: float
    pump_output_bbl_per_stroke: float
    pump_output_type: str
    pump_speed_spm: float
    total_drillstring_volume_bbl: float
    surface_to_bit_exact_strokes: float
    surface_to_bit_strokes: int
    surface_to_bit_active_time_min: float
    total_annular_volume_bbl: float
    bit_to_surface_exact_strokes: float
    bit_to_surface_strokes: int
    bit_to_surface_active_time_min: float
    total_well_system_volume_bbl: float
    total_circulation_exact_strokes: float
    total_circulation_strokes: int
    total_active_circulation_time_min: float


def _validate_finite_number(val: Any, name: str) -> float:
    """Reject Booleans, non-numeric types/strings, NaN, and +/-infinity with ValueError."""
    if isinstance(val, bool) or val is None:
        raise ValueError(f"{name} must be a finite number, not {type(val).__name__}.")
    if isinstance(val, (int, float)):
        f_val = float(val)
    elif isinstance(val, str):
        s_val = val.strip()
        if not s_val:
            raise ValueError(f"{name} cannot be an empty string.")
        try:
            f_val = float(s_val)
        except ValueError as exc:
            raise ValueError(f"{name} must be a valid number, got {val!r}.") from exc
    else:
        raise ValueError(f"{name} must be a finite number, got {type(val).__name__}.")

    if not math.isfinite(f_val):
        raise ValueError(f"{name} must be finite, got {f_val}.")
    return f_val


def calculate_internal_capacity_bbl_per_ft(id_in: float) -> float:
    """Capacity (bbl/ft) = ID^2 / 1029.4."""
    d_id = _validate_finite_number(id_in, "id_in")
    if d_id <= 0.0:
        raise ValueError("Tubular ID (id_in) must be strictly positive.")
    return (d_id ** 2) / CAPACITY_CONSTANT


def calculate_annular_capacity_bbl_per_ft(bore_id_in: float, tubular_od_in: float) -> float:
    """Annular capacity (bbl/ft) = (Bore ID^2 - Tubular OD^2) / 1029.4."""
    bore = _validate_finite_number(bore_id_in, "bore_id_in")
    od = _validate_finite_number(tubular_od_in, "tubular_od_in")
    if bore <= 0.0:
        raise ValueError("Bore diameter (bore_id_in) must be strictly positive.")
    if od <= 0.0:
        raise ValueError("Tubular OD (tubular_od_in) must be strictly positive.")
    if od >= bore:
        raise ValueError(
            f"Physical geometry error: Tubular OD ({od} in) must be strictly smaller than surrounding bore diameter ({bore} in)."
        )
    return ((bore ** 2) - (od ** 2)) / CAPACITY_CONSTANT


def calculate_section_volume_bbl(capacity_bbl_per_ft: float, length_md_ft: float) -> float:
    """Volume (bbl) = Capacity (bbl/ft) * Length MD (ft)."""
    cap = _validate_finite_number(capacity_bbl_per_ft, "capacity_bbl_per_ft")
    length = _validate_finite_number(length_md_ft, "length_md_ft")
    if cap <= 0.0:
        raise ValueError("Capacity (capacity_bbl_per_ft) must be strictly positive.")
    if length <= 0.0:
        raise ValueError("Section MD length (length_md_ft) must be strictly positive.")
    return cap * length


def calculate_pump_strokes_from_volume(
    total_volume_bbl: float,
    pump_output_bbl_per_stroke: float,
    pump_output_type: str = "effective",
) -> Tuple[float, int]:
    """
    Compute exact strokes and ceiling-rounded whole strokes from total volume.
    Note: Always round total volume strokes upward once; never sum rounded section strokes.
    """
    vol = _validate_finite_number(total_volume_bbl, "total_volume_bbl")
    output = _validate_finite_number(pump_output_bbl_per_stroke, "pump_output_bbl_per_stroke")
    if vol <= 0.0:
        raise ValueError("Total volume (total_volume_bbl) must be strictly positive.")
    if output <= 0.0:
        raise ValueError("Pump output (pump_output_bbl_per_stroke) must be strictly positive.")
    if not isinstance(pump_output_type, str) or pump_output_type.strip().lower() != "effective":
        raise ValueError("Pump displacement must be explicitly specified as 'effective'.")

    exact_strokes = vol / output
    whole_strokes = math.ceil(exact_strokes - 1e-12)
    return exact_strokes, int(whole_strokes)


def calculate_active_pumping_time_min(strokes: int, pump_speed_spm: float) -> float:
    """Active pumping time (min) = strokes / SPM."""
    st = _validate_finite_number(strokes, "strokes")
    spm = _validate_finite_number(pump_speed_spm, "pump_speed_spm")
    if st <= 0.0:
        raise ValueError("Stroke count must be strictly positive.")
    if spm <= 0.0:
        raise ValueError("Pump speed (pump_speed_spm) must be strictly positive.")
    return st / spm


def _validate_contiguous_intervals(sections: List[Dict[str, Any]], expected_total_md_ft: float, group_label: str) -> None:
    """
    Verify that a list of sections is contiguous from 0 to expected_total_md_ft
    with no gaps, no overlaps/double-counting, and consistent top/bottom/length values.
    """
    if not sections:
        raise ValueError(f"No {group_label} sections provided.")

    sorted_secs = sorted(sections, key=lambda s: s["top_md_ft"])
    if abs(sorted_secs[0]["top_md_ft"] - 0.0) > 1e-6:
        raise ValueError(f"{group_label} must start at 0.0 ft MD (found {sorted_secs[0]['top_md_ft']} ft).")

    current_md = 0.0
    for sec in sorted_secs:
        top = sec["top_md_ft"]
        bottom = sec["bottom_md_ft"]
        length = sec["length_md_ft"]
        if top < 0.0 or bottom <= 0.0 or length <= 0.0:
            raise ValueError(f"{group_label} depths and lengths must be positive.")
        if bottom <= top:
            raise ValueError(f"{group_label} bottom_md_ft ({bottom}) must exceed top_md_ft ({top}).")
        if abs((bottom - top) - length) > 1e-6:
            raise ValueError(
                f"{group_label} section {sec['section_id']} length_md_ft ({length}) "
                f"does not match bottom_md_ft - top_md_ft ({bottom - top})."
            )
        if abs(top - current_md) > 1e-6:
            raise ValueError(
                f"{group_label} interval gap or overlap detected at {top} ft MD (expected {current_md} ft MD)."
            )
        current_md = bottom

    if abs(current_md - expected_total_md_ft) > 1e-6:
        raise ValueError(
            f"{group_label} total MD coverage ({current_md} ft) does not match expected well MD ({expected_total_md_ft} ft)."
        )


def parse_and_validate_geometry(
    geometry_rows: List[Dict[str, Any]],
    expected_total_md_ft: float,
) -> Tuple[List[DrillstringSectionResult], List[AnnularIntervalResult]]:
    """
    Validate wellbore bore sections and drillstring tubular sections, compute
    drillstring internal capacities/volumes and overlapping annular interval capacities/volumes.
    Uses MD interval lengths exclusively (never TVD).
    """
    total_md = _validate_finite_number(expected_total_md_ft, "expected_total_md_ft")
    if total_md <= 0.0:
        raise ValueError("Expected total MD must be strictly positive.")

    bore_sections: List[Dict[str, Any]] = []
    tubular_sections: List[Dict[str, Any]] = []

    for row in geometry_rows:
        sec_id = str(row.get("section_id", "")).strip()
        comp_type = str(row.get("component_type", "")).strip().lower()
        desc = str(row.get("description", "")).strip()
        if not sec_id or not comp_type:
            raise ValueError("Every geometry row must have section_id and component_type.")

        top_md = _validate_finite_number(row.get("top_md_ft"), f"{sec_id}.top_md_ft")
        bottom_md = _validate_finite_number(row.get("bottom_md_ft"), f"{sec_id}.bottom_md_ft")
        length_md = _validate_finite_number(row.get("length_md_ft"), f"{sec_id}.length_md_ft")
        tvd_bottom = _validate_finite_number(row.get("tvd_bottom_ft"), f"{sec_id}.tvd_bottom_ft")
        if tvd_bottom <= 0.0 or tvd_bottom > bottom_md:
            raise ValueError(f"{sec_id}: invalid tvd_bottom_ft ({tvd_bottom}) relative to bottom_md_ft ({bottom_md}).")

        if comp_type in well_bore_types:
            bore_id = _validate_finite_number(row.get("bore_diameter_in"), f"{sec_id}.bore_diameter_in")
            if bore_id <= 0.0:
                raise ValueError(f"{sec_id}: bore_diameter_in must be strictly positive.")
            bore_sections.append({
                "section_id": sec_id,
                "component_type": comp_type,
                "description": desc,
                "top_md_ft": top_md,
                "bottom_md_ft": bottom_md,
                "length_md_ft": length_md,
                "bore_diameter_in": bore_id,
            })
        elif comp_type in tubular_types:
            od_in = _validate_finite_number(row.get("tubular_od_in"), f"{sec_id}.tubular_od_in")
            id_in = _validate_finite_number(row.get("tubular_id_in"), f"{sec_id}.tubular_id_in")
            if od_in <= 0.0 or id_in <= 0.0:
                raise ValueError(f"{sec_id}: tubular OD and ID must be strictly positive.")
            if id_in >= od_in:
                raise ValueError(f"{sec_id}: tubular_id_in ({id_in}) must be smaller than tubular_od_in ({od_in}).")
            tubular_sections.append({
                "section_id": sec_id,
                "component_type": comp_type,
                "description": desc,
                "top_md_ft": top_md,
                "bottom_md_ft": bottom_md,
                "length_md_ft": length_md,
                "tubular_od_in": od_in,
                "tubular_id_in": id_in,
            })
        else:
            raise ValueError(f"Unsupported component_type: {comp_type!r}.")

    _validate_contiguous_intervals(bore_sections, total_md, "Wellbore (casing/open_hole)")
    _validate_contiguous_intervals(tubular_sections, total_md, "Drillstring (drill_pipe/drill_collars)")

    bore_sections.sort(key=lambda s: s["top_md_ft"])
    tubular_sections.sort(key=lambda s: s["top_md_ft"])

    # 1. Calculate drillstring internal capacities and volumes (using MD lengths)
    drillstring_results: List[DrillstringSectionResult] = []
    for t_sec in tubular_sections:
        cap = calculate_internal_capacity_bbl_per_ft(t_sec["tubular_id_in"])
        vol = calculate_section_volume_bbl(cap, t_sec["length_md_ft"])
        drillstring_results.append(
            DrillstringSectionResult(
                section_id=t_sec["section_id"],
                component_type=t_sec["component_type"],
                description=t_sec["description"],
                top_md_ft=t_sec["top_md_ft"],
                bottom_md_ft=t_sec["bottom_md_ft"],
                length_md_ft=t_sec["length_md_ft"],
                tubular_od_in=t_sec["tubular_od_in"],
                tubular_id_in=t_sec["tubular_id_in"],
                capacity_bbl_per_ft=cap,
                volume_bbl=vol,
            )
        )

    # 2. Construct overlapping annular intervals from unique MD boundary breakpoints
    breakpoints = sorted(
        list(
            set(
                [0.0, total_md]
                + [b["top_md_ft"] for b in bore_sections]
                + [b["bottom_md_ft"] for b in bore_sections]
                + [t["top_md_ft"] for t in tubular_sections]
                + [t["bottom_md_ft"] for t in tubular_sections]
            )
        )
    )

    annular_results: List[AnnularIntervalResult] = []
    interval_idx = 1
    for i in range(len(breakpoints) - 1):
        seg_top = breakpoints[i]
        seg_bot = breakpoints[i + 1]
        seg_len = seg_bot - seg_top
        if seg_len <= 1e-9:
            continue

        # Find surrounding bore section and inner tubular section covering [seg_top, seg_bot]
        matching_bores = [
            b for b in bore_sections if b["top_md_ft"] <= seg_top + 1e-6 and b["bottom_md_ft"] >= seg_bot - 1e-6
        ]
        matching_tubulars = [
            t for t in tubular_sections if t["top_md_ft"] <= seg_top + 1e-6 and t["bottom_md_ft"] >= seg_bot - 1e-6
        ]
        if len(matching_bores) != 1 or len(matching_tubulars) != 1:
            raise ValueError(f"Ambiguous or missing overlap on MD interval [{seg_top}, {seg_bot}].")

        b_sec = matching_bores[0]
        t_sec = matching_tubulars[0]

        ann_cap = calculate_annular_capacity_bbl_per_ft(b_sec["bore_diameter_in"], t_sec["tubular_od_in"])
        ann_vol = calculate_section_volume_bbl(ann_cap, seg_len)

        annular_results.append(
            AnnularIntervalResult(
                interval_id=f"ANN_{interval_idx:02d}",
                bore_section_id=b_sec["section_id"],
                bore_type=b_sec["component_type"],
                tubular_section_id=t_sec["section_id"],
                tubular_type=t_sec["component_type"],
                description=f"{b_sec['component_type']} ({b_sec['bore_diameter_in']} in ID) around {t_sec['component_type']} ({t_sec['tubular_od_in']} in OD)",
                top_md_ft=seg_top,
                bottom_md_ft=seg_bot,
                length_md_ft=seg_len,
                bore_diameter_in=b_sec["bore_diameter_in"],
                tubular_od_in=t_sec["tubular_od_in"],
                capacity_bbl_per_ft=ann_cap,
                volume_bbl=ann_vol,
            )
        )
        interval_idx += 1

    # Verify sum of annular interval lengths equals total_md and matches drillstring total length
    sum_ds_len = sum(d.length_md_ft for d in drillstring_results)
    sum_ann_len = sum(a.length_md_ft for a in annular_results)
    if abs(sum_ds_len - total_md) > 1e-6 or abs(sum_ann_len - total_md) > 1e-6:
        raise ValueError("Drillstring and annular interval total lengths must both equal well total MD.")

    return drillstring_results, annular_results


def evaluate_well_geometry_and_strokes(
    geometry_rows: List[Dict[str, Any]],
    well_data: Dict[str, Any],
) -> Tuple[List[DrillstringSectionResult], List[AnnularIntervalResult], PumpStrokeSummary]:
    """
    Evaluate drillstring capacities/volumes, annular capacities/volumes, and
    pump-stroke schedule from geometry rows and base well JSON dictionary.
    """
    expected_md = _validate_finite_number(
        well_data["well_depths"]["measured_depth_ft"], "well_depths.measured_depth_ft"
    )
    pump_output = _validate_finite_number(
        well_data["pump"]["pump_output_bbl_per_stroke"], "pump.pump_output_bbl_per_stroke"
    )
    pump_type = well_data["pump"].get("pump_output_type", "")
    kill_spm = _validate_finite_number(
        well_data["kill_parameters"]["kill_rate_spm"], "kill_parameters.kill_rate_spm"
    )
    circ_spm = _validate_finite_number(
        well_data["circulation"]["pump_speed_spm"], "circulation.pump_speed_spm"
    )
    if kill_spm != circ_spm:
        raise ValueError(f"Pump speed mismatch: {kill_spm} vs {circ_spm} SPM.")

    ds_results, ann_results = parse_and_validate_geometry(geometry_rows, expected_md)

    total_ds_vol = sum(d.volume_bbl for d in ds_results)
    total_ann_vol = sum(a.volume_bbl for a in ann_results)

    stb_exact, stb_strokes = calculate_pump_strokes_from_volume(total_ds_vol, pump_output, pump_type)
    stb_time = calculate_active_pumping_time_min(stb_strokes, circ_spm)

    bts_exact, bts_strokes = calculate_pump_strokes_from_volume(total_ann_vol, pump_output, pump_type)
    bts_time = calculate_active_pumping_time_min(bts_strokes, circ_spm)

    total_sys_vol = total_ds_vol + total_ann_vol
    total_circ_exact, total_circ_strokes = calculate_pump_strokes_from_volume(
        total_sys_vol, pump_output, pump_type
    )
    total_circ_time = calculate_active_pumping_time_min(total_circ_strokes, circ_spm)

    summary = PumpStrokeSummary(
        well_name=str(well_data.get("well_name", "UNKNOWN")),
        total_md_ft=expected_md,
        pump_output_bbl_per_stroke=pump_output,
        pump_output_type=str(pump_type),
        pump_speed_spm=circ_spm,
        total_drillstring_volume_bbl=total_ds_vol,
        surface_to_bit_exact_strokes=stb_exact,
        surface_to_bit_strokes=stb_strokes,
        surface_to_bit_active_time_min=stb_time,
        total_annular_volume_bbl=total_ann_vol,
        bit_to_surface_exact_strokes=bts_exact,
        bit_to_surface_strokes=bts_strokes,
        bit_to_surface_active_time_min=bts_time,
        total_well_system_volume_bbl=total_sys_vol,
        total_circulation_exact_strokes=total_circ_exact,
        total_circulation_strokes=total_circ_strokes,
        total_active_circulation_time_min=total_circ_time,
    )

    return ds_results, ann_results, summary


def export_phase4_tables(
    ds_results: List[DrillstringSectionResult],
    ann_results: List[AnnularIntervalResult],
    summary: PumpStrokeSummary,
    ds_csv_path: str = "outputs/tables/drillstring_capacity.csv",
    ann_csv_path: str = "outputs/tables/annular_capacity.csv",
    stroke_csv_path: str = "outputs/tables/pump_stroke_summary.csv",
) -> None:
    """Export drillstring capacity, annular capacity, and pump stroke summary CSV tables."""
    for path in (ds_csv_path, ann_csv_path, stroke_csv_path):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)

    # 1. Drillstring capacity table
    with open(ds_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "section_id",
            "component_type",
            "description",
            "top_md_ft",
            "bottom_md_ft",
            "length_md_ft",
            "tubular_od_in",
            "tubular_id_in",
            "capacity_bbl_per_ft",
            "volume_bbl",
        ])
        for d in ds_results:
            writer.writerow([
                d.section_id,
                d.component_type,
                d.description,
                f"{d.top_md_ft:.1f}",
                f"{d.bottom_md_ft:.1f}",
                f"{d.length_md_ft:.1f}",
                f"{d.tubular_od_in:.3f}",
                f"{d.tubular_id_in:.3f}",
                f"{d.capacity_bbl_per_ft:.8f}",
                f"{d.volume_bbl:.6f}",
            ])
        writer.writerow([
            "TOTAL",
            "drillstring_total",
            "Total Drillstring Internal Volume",
            "0.0",
            f"{summary.total_md_ft:.1f}",
            f"{summary.total_md_ft:.1f}",
            "",
            "",
            "",
            f"{summary.total_drillstring_volume_bbl:.6f}",
        ])

    # 2. Annular capacity table
    with open(ann_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "interval_id",
            "bore_section_id",
            "bore_type",
            "tubular_section_id",
            "tubular_type",
            "description",
            "top_md_ft",
            "bottom_md_ft",
            "length_md_ft",
            "bore_diameter_in",
            "tubular_od_in",
            "capacity_bbl_per_ft",
            "volume_bbl",
        ])
        for a in ann_results:
            writer.writerow([
                a.interval_id,
                a.bore_section_id,
                a.bore_type,
                a.tubular_section_id,
                a.tubular_type,
                a.description,
                f"{a.top_md_ft:.1f}",
                f"{a.bottom_md_ft:.1f}",
                f"{a.length_md_ft:.1f}",
                f"{a.bore_diameter_in:.3f}",
                f"{a.tubular_od_in:.3f}",
                f"{a.capacity_bbl_per_ft:.8f}",
                f"{a.volume_bbl:.6f}",
            ])
        writer.writerow([
            "TOTAL",
            "",
            "annulus_total",
            "",
            "",
            "Total Annular Volume",
            "0.0",
            f"{summary.total_md_ft:.1f}",
            f"{summary.total_md_ft:.1f}",
            "",
            "",
            "",
            f"{summary.total_annular_volume_bbl:.6f}",
        ])

    # 3. Pump stroke summary table
    with open(stroke_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "circulation_stage",
            "volume_bbl",
            "pump_output_bbl_per_stroke",
            "pump_output_type",
            "exact_strokes",
            "rounded_whole_strokes_ceil",
            "pump_speed_spm",
            "active_pumping_time_min",
        ])
        writer.writerow([
            "surface_to_bit_drillstring",
            f"{summary.total_drillstring_volume_bbl:.6f}",
            f"{summary.pump_output_bbl_per_stroke:.4f}",
            summary.pump_output_type,
            f"{summary.surface_to_bit_exact_strokes:.4f}",
            summary.surface_to_bit_strokes,
            f"{summary.pump_speed_spm:.1f}",
            f"{summary.surface_to_bit_active_time_min:.4f}",
        ])
        writer.writerow([
            "bit_to_surface_annulus",
            f"{summary.total_annular_volume_bbl:.6f}",
            f"{summary.pump_output_bbl_per_stroke:.4f}",
            summary.pump_output_type,
            f"{summary.bit_to_surface_exact_strokes:.4f}",
            summary.bit_to_surface_strokes,
            f"{summary.pump_speed_spm:.1f}",
            f"{summary.bit_to_surface_active_time_min:.4f}",
        ])
        writer.writerow([
            "total_well_circulation",
            f"{summary.total_well_system_volume_bbl:.6f}",
            f"{summary.pump_output_bbl_per_stroke:.4f}",
            summary.pump_output_type,
            f"{summary.total_circulation_exact_strokes:.4f}",
            summary.total_circulation_strokes,
            f"{summary.pump_speed_spm:.1f}",
            f"{summary.total_active_circulation_time_min:.4f}",
        ])


def run_phase4_pipeline(
    geometry_csv_path: str = "data/well_geometry.csv",
    well_json_path: str = "data/base_well_data.json",
    ds_csv_path: str = "outputs/tables/drillstring_capacity.csv",
    ann_csv_path: str = "outputs/tables/annular_capacity.csv",
    stroke_csv_path: str = "outputs/tables/pump_stroke_summary.csv",
) -> Tuple[List[DrillstringSectionResult], List[AnnularIntervalResult], PumpStrokeSummary]:
    """Load geometry CSV and base well JSON, validate, compute Phase 4 outputs, and export CSV tables."""
    with open(geometry_csv_path, "r", encoding="utf-8") as f:
        geometry_rows = list(csv.DictReader(f))
    with open(well_json_path, "r", encoding="utf-8") as f:
        well_data = json.load(f)

    ds_res, ann_res, summary = evaluate_well_geometry_and_strokes(geometry_rows, well_data)
    export_phase4_tables(ds_res, ann_res, summary, ds_csv_path, ann_csv_path, stroke_csv_path)
    return ds_res, ann_res, summary


if __name__ == "__main__":
    run_phase4_pipeline()
