"""
Phase 2: Initial Pressure & Kill Mud Weight Calculations Module
Educational Well Control Simulator (Field Units)
"""

from dataclasses import dataclass
from typing import Dict, Any
import json
import math

HYDROSTATIC_CONSTANT = 0.052  # psi / (ppg * ft)


@dataclass(frozen=True)
class PressureCalculationResult:
    scenario_id: str
    well_name: str
    original_hydrostatic_pressure_psi: float
    formation_pressure_psi: float
    kill_mud_weight_ppg: float
    initial_circulating_pressure_psi: float
    final_circulating_pressure_psi: float
    pressure_stabilised: bool
    status_flag: str


def _validate_finite_number(value: Any, name: str) -> float:
    """Reject Booleans, non-numeric types, NaN, and positive/negative infinity."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be an int or float, not {type(value).__name__}.")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number (got {value}).")
    return float(value)


def _validate_strict_bool(value: Any, name: str) -> bool:
    """Accept only actual Python Boolean values True or False."""
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a strict Python bool (True or False), not {type(value).__name__}.")
    return value


def calculate_hydrostatic_pressure(omw_ppg: float, tvd_ft: float) -> float:
    """Calculate hydrostatic pressure (psi) = 0.052 * OMW (ppg) * TVD (ft)."""
    omw = _validate_finite_number(omw_ppg, "omw_ppg")
    tvd = _validate_finite_number(tvd_ft, "tvd_ft")
    if omw <= 0:
        raise ValueError("Original mud weight (omw_ppg) must be strictly positive.")
    if tvd <= 0:
        raise ValueError("True vertical depth (tvd_ft) must be strictly positive.")
    return HYDROSTATIC_CONSTANT * omw * tvd


def calculate_formation_pressure(hydrostatic_pressure_psi: float, sidpp_psi: float) -> float:
    """Calculate formation pore pressure (psi) = Hydrostatic Pressure (psi) + SIDPP (psi)."""
    p_hyd = _validate_finite_number(hydrostatic_pressure_psi, "hydrostatic_pressure_psi")
    sidpp = _validate_finite_number(sidpp_psi, "sidpp_psi")
    if p_hyd <= 0:
        raise ValueError("Hydrostatic pressure must be strictly positive.")
    if sidpp < 0:
        raise ValueError("SIDPP cannot be negative.")
    return p_hyd + sidpp


def calculate_kill_mud_weight(omw_ppg: float, sidpp_psi: float, tvd_ft: float) -> float:
    """Calculate Kill Mud Weight (ppg) = OMW + SIDPP / (0.052 * TVD)."""
    omw = _validate_finite_number(omw_ppg, "omw_ppg")
    sidpp = _validate_finite_number(sidpp_psi, "sidpp_psi")
    tvd = _validate_finite_number(tvd_ft, "tvd_ft")
    if omw <= 0:
        raise ValueError("Original mud weight (omw_ppg) must be strictly positive.")
    if tvd <= 0:
        raise ValueError("True vertical depth (tvd_ft) must be strictly positive.")
    if sidpp < 0:
        raise ValueError("SIDPP cannot be negative.")
    return omw + (sidpp / (HYDROSTATIC_CONSTANT * tvd))


def calculate_icp(sidpp_psi: float, krp_psi: float) -> float:
    """Calculate Initial Circulating Pressure (psi) = SIDPP + KRP."""
    sidpp = _validate_finite_number(sidpp_psi, "sidpp_psi")
    krp = _validate_finite_number(krp_psi, "krp_psi")
    if sidpp < 0:
        raise ValueError("SIDPP cannot be negative.")
    if krp <= 0:
        raise ValueError("Kill Rate Pressure (krp_psi) must be strictly positive.")
    return sidpp + krp


def calculate_fcp(krp_psi: float, kmw_ppg: float, omw_ppg: float) -> float:
    """Calculate Final Circulating Pressure (psi) = KRP * KMW / OMW."""
    krp = _validate_finite_number(krp_psi, "krp_psi")
    kmw = _validate_finite_number(kmw_ppg, "kmw_ppg")
    omw = _validate_finite_number(omw_ppg, "omw_ppg")
    if krp <= 0:
        raise ValueError("Kill Rate Pressure (krp_psi) must be strictly positive.")
    if omw <= 0:
        raise ValueError("Original mud weight (omw_ppg) must be strictly positive.")
    if kmw < omw:
        raise ValueError("Kill Mud Weight (kmw_ppg) cannot be less than Original Mud Weight (omw_ppg).")
    return krp * (kmw / omw)


def validate_well_input_dict(data: Dict[str, Any]) -> None:
    """Validate physical, geometric, and operational constraints on well JSON data."""
    if data.get("unit_system") != "field_units":
        raise ValueError("Unsupported unit system. Expected 'field_units'.")

    depths = data["well_depths"]
    md_ft = _validate_finite_number(depths["measured_depth_ft"], "measured_depth_ft")
    tvd_ft = _validate_finite_number(depths["true_vertical_depth_ft"], "true_vertical_depth_ft")
    if tvd_ft <= 0 or md_ft <= 0:
        raise ValueError("Measured depth and true vertical depth must be strictly positive.")
    if tvd_ft > md_ft:
        raise ValueError(f"Physical error: TVD ({tvd_ft} ft) cannot exceed MD ({md_ft} ft).")

    omw_ppg = _validate_finite_number(data["mud_properties"]["original_mud_weight_ppg"], "original_mud_weight_ppg")
    if omw_ppg <= 0:
        raise ValueError("Original mud weight must be strictly positive.")

    shut_in = data["shut_in_pressures"]
    sidpp_psi = _validate_finite_number(shut_in["sidpp_psi"], "sidpp_psi")
    sicp_psi = _validate_finite_number(shut_in["sicp_psi"], "sicp_psi")
    _validate_strict_bool(shut_in["pressure_stabilised"], "pressure_stabilised")
    if sidpp_psi < 0 or sicp_psi < 0:
        raise ValueError("Shut-in pressures (SIDPP, SICP) cannot be negative.")

    kill_params = data["kill_parameters"]
    krp_psi = _validate_finite_number(kill_params["kill_rate_pressure_psi"], "kill_rate_pressure_psi")
    kill_spm = _validate_finite_number(kill_params["kill_rate_spm"], "kill_rate_spm")
    circ_spm = _validate_finite_number(data["circulation"]["pump_speed_spm"], "pump_speed_spm")

    if krp_psi <= 0 or kill_spm <= 0 or circ_spm <= 0:
        raise ValueError("Kill rate pressure and pump speeds must be strictly positive.")
    if kill_spm != circ_spm:
        raise ValueError(
            f"Pump speed mismatch: kill_parameters.kill_rate_spm ({kill_spm} SPM) "
            f"must equal circulation.pump_speed_spm ({circ_spm} SPM)."
        )

    pump = data["pump"]
    pump_out = _validate_finite_number(pump["pump_output_bbl_per_stroke"], "pump_output_bbl_per_stroke")
    if pump_out <= 0:
        raise ValueError("Pump output (bbl/stroke) must be strictly positive.")
    if pump.get("pump_output_type") != "effective":
        raise ValueError("Pump output type must be explicitly specified as 'effective'.")

    pit_gain = _validate_finite_number(data["kick_data"]["pit_gain_bbl"], "pit_gain_bbl")
    if pit_gain < 0:
        raise ValueError("Pit gain (bbl) cannot be negative.")


def evaluate_scenario(data: Dict[str, Any], require_stabilised: bool = False) -> PressureCalculationResult:
    """Validate scenario dict and compute all Phase 2 pressure parameters."""
    _validate_strict_bool(require_stabilised, "require_stabilised")
    validate_well_input_dict(data)

    stabilised = _validate_strict_bool(data["shut_in_pressures"]["pressure_stabilised"], "pressure_stabilised")
    if require_stabilised and not stabilised:
        raise ValueError("Shut-in pressures have not stabilised; cannot issue final kill sheet.")

    tvd_ft = _validate_finite_number(data["well_depths"]["true_vertical_depth_ft"], "true_vertical_depth_ft")
    omw_ppg = _validate_finite_number(data["mud_properties"]["original_mud_weight_ppg"], "original_mud_weight_ppg")
    sidpp_psi = _validate_finite_number(data["shut_in_pressures"]["sidpp_psi"], "sidpp_psi")
    krp_psi = _validate_finite_number(data["kill_parameters"]["kill_rate_pressure_psi"], "kill_rate_pressure_psi")

    p_hyd = calculate_hydrostatic_pressure(omw_ppg, tvd_ft)
    p_form = calculate_formation_pressure(p_hyd, sidpp_psi)
    kmw = calculate_kill_mud_weight(omw_ppg, sidpp_psi, tvd_ft)
    icp = calculate_icp(sidpp_psi, krp_psi)
    fcp = calculate_fcp(krp_psi, kmw, omw_ppg)

    status_flag = "VERIFIED_STABILISED" if stabilised else "PROVISIONAL"

    return PressureCalculationResult(
        scenario_id=str(data.get("scenario_id", "UNKNOWN")),
        well_name=str(data.get("well_name", "UNKNOWN")),
        original_hydrostatic_pressure_psi=p_hyd,
        formation_pressure_psi=p_form,
        kill_mud_weight_ppg=kmw,
        initial_circulating_pressure_psi=icp,
        final_circulating_pressure_psi=fcp,
        pressure_stabilised=stabilised,
        status_flag=status_flag,
    )


def evaluate_scenario_from_json(filepath: str, require_stabilised: bool = False) -> PressureCalculationResult:
    """Load scenario from a JSON file and compute Phase 2 pressure parameters."""
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)
    return evaluate_scenario(data, require_stabilised=require_stabilised)
