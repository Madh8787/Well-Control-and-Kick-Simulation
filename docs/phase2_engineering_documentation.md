# Phase 2 Engineering Documentation & Assumptions

## 1. Fundamental Engineering Principles
1. **True Vertical Depth (TVD) vs. Measured Depth (MD):**
   - Hydrostatic pressure, formation pressure, and Kill Mud Weight (KMW) depend strictly on vertical fluid column height (`true_vertical_depth_ft = 10000 ft`), whereas tubular capacities and displacement strokes depend on `measured_depth_ft = 11000 ft`.
2. **Shut-In Drillpipe Pressure (SIDPP) vs. Shut-In Casing Pressure (SICP):**
   - `sidpp_psi` acts as a direct bottomhole manometer assuming an uncontaminated column of original mud (`10.0 ppg`) in the drillstring.
   - `sicp_psi` is a diagnostic annular input and is not substituted into the KMW formula. In Scenario B, `sicp_psi` (`750 psi`) and `pit_gain_bbl` (`20 bbl`) are independently specified hypothetical inputs.
3. **Kill Rate Pressure (KRP):**
   - Defined as the surface standpipe pressure (`450 psi`) measured at the selected kill circulation rate (`30 SPM`) using original mud, representing frictional pressure losses through the circulating system.
4. **Separated Pre-Shut-In and Post-Shut-In Time Series:**
   - `data/kick_detection_readings.csv` records raw pre-shut-in measurements (`pump_status`, `bop_status`, `flow_in_rate_gpm`, `flow_out_rate_gpm`, `standpipe_pressure_psi`, `pit_gain_bbl`) across normal drilling, influx onset, pump-off flow check, and BOP closure ($t = -6$ to $0\text{ min}$). Pre-calculated anomaly flags are omitted so kick-detection logic can evaluate raw measurements directly.
   - `data/pressure_readings.csv` records post-shut-in pressure build-up (`sidpp_psi` and `sicp_psi`) after BOP closure ($t = 0$ to $10\text{ min}$) until `pressure_stabilised = True`.
5. **Unambiguous Wellbore Geometry Schema:**
   - `data/well_geometry.csv` uses `bore_diameter_in` for `casing` and `open_hole` sections, and `tubular_od_in` / `tubular_id_in` for `drill_pipe` and `drill_collars`.

## 2. Software Validation Rules (`src/pressure_calculations.py`)
- **Strict Boolean Validation:** `pressure_stabilised` and `require_stabilised` accept only Python `bool` (`True` or `False`), rejecting strings, numbers, and `None`.
- **Finite Numeric Validation:** All numeric inputs are checked with `math.isfinite()` and `not isinstance(value, bool)` to reject `NaN`, `±inf`, and Booleans.
- **Pump Speed Synchronisation:** Enforces `kill_parameters.kill_rate_spm == circulation.pump_speed_spm`.
