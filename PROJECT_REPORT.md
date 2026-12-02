# Final Project Report: Well Control and Kick Simulation Using Python

> **EDUCATIONAL SIMULATION ONLY:** This software and report are developed strictly for academic instruction and Petroleum Engineering interview preparation. The simulator uses idealised, incompressible, single-phase hydrostatic and plug-displacement equations and must **never** be used for real-world well-control operations.

---

## 1. Introduction and Objectives
Well control is the engineering discipline of maintaining hydrostatic and circulating bottomhole pressure ($P_{bh}$) at or slightly above formation pore pressure ($P_f$) to prevent or safely remove an unwanted influx ("kick") of formation fluids into the wellbore. The primary objectives of this project are to:
1. Validate multi-scenario oilfield well-control input datasets (`field_units`).
2. Compute shut-in hydrostatic pressure, formation pressure, Kill Mud Weight ($	ext{KMW}$), Initial Circulating Pressure ($	ext{ICP}$), and Final Circulating Pressure ($	ext{FCP}$).
3. Diagnose pre-shut-in kick indicators from raw time-series drilling measurements without pre-calculated flags.
4. Calculate drillstring internal capacities, overlapping annular capacities, and continuous pump-stroke schedules using Measured Depth ($	ext{MD}$).
5. Simulate and compare the **Driller's Method** (two circulations) and the **Wait and Weight Method** (one circulation) across moderate and high-underbalance scenarios.
6. Perform parametric sensitivity analysis across six governing well-control variables.

---

## 2. Well-Control Fundamentals
- **True Vertical Depth ($	ext{TVD}$) vs. Measured Depth ($	ext{MD}$):** Gravity acts vertically; therefore, hydrostatic head, formation pressure, and $	ext{KMW}$ depend strictly on $	ext{TVD}$ ($10,000	ext{ ft}$). Conversely, fluid volume inside the pipe and annulus depends on the physical length along the wellbore path, $	ext{MD}$ ($11,000	ext{ ft}$).
- **Shut-In Drillpipe Pressure ($	ext{SIDPP}$) vs. Shut-In Casing Pressure ($	ext{SICP}$):** Assuming the drillstring contains a known, uncontaminated column of original mud ($	ext{OMW} = 10.0	ext{ ppg}$), $	ext{SIDPP}$ acts as a direct U-tube manometer to bottomhole formation pressure. $	ext{SICP}$ reflects the partially contaminated annular column and is used diagnostically rather than in the $	ext{KMW}$ formula.
- **Kill Rate Pressure ($	ext{KRP}$):** Surface standpipe pressure ($450	ext{ psi}$) measured at the slow kill circulation rate ($30	ext{ SPM}$) with original mud, representing frictional pressure losses through the circulating system.

---

## 3. Governing Equations (US Oilfield Units)
1. **Original Hydrostatic Pressure ($	ext{psi}$):**
   $$P_{	ext{hyd}} = 0.052 	imes 	ext{OMW} 	imes 	ext{TVD}$$
2. **Formation Pore Pressure ($	ext{psi}$):**
   $$P_f = P_{	ext{hyd}} + 	ext{SIDPP}$$
3. **Kill Mud Weight ($	ext{ppg}$):**
   $$	ext{KMW} = 	ext{OMW} + rac{	ext{SIDPP}}{0.052 	imes 	ext{TVD}}$$
4. **Initial Circulating Pressure ($	ext{psi}$):**
   $$	ext{ICP} = 	ext{SIDPP} + 	ext{KRP}$$
5. **Final Circulating Pressure ($	ext{psi}$):**
   $$	ext{FCP} = 	ext{KRP} 	imes rac{	ext{KMW}}{	ext{OMW}}$$
6. **Drillstring Internal Capacity ($	ext{bbl/ft}$):**
   $$C_{	ext{ds}} = rac{	ext{ID}^2}{1029.4}$$
7. **Annular Capacity ($	ext{bbl/ft}$):**
   $$C_{	ext{ann}} = rac{	ext{Bore ID}^2 - 	ext{Tubular OD}^2}{1029.4}$$
8. **Continuous Pump Strokes & Active Pumping Time:**
   $$N_{	ext{strokes}} = \left\lceil rac{V_{	ext{total}}}{q_{	ext{pump,eff}}} ightceil, \quad t_{	ext{active}} = rac{N_{	ext{strokes}}}{	ext{SPM}}$$

---

## 4. Project Methodology & Six Implemented Modules
| Phase / Module | File Path | Primary Responsibility |
| :--- | :--- | :--- |
| **Phase 2: Pressure Calculations** | `src/pressure_calculations.py` | Strict numeric/Boolean validation; computes $P_{	ext{hyd}}$, $P_f$, $	ext{KMW}$, $	ext{ICP}$, and $	ext{FCP}$. |
| **Phase 3: Kick Detection** | `src/kick_detection.py` | Evaluates raw flow-in, flow-out, pit gain, SPP, pump, and BOP states to classify pre-shut-in sequences. |
| **Phase 4: Well Geometry & Strokes** | `src/well_geometry.py` | Computes MD-based drillstring and overlapping annular volumes and continuous ceiling-rounded strokes. |
| **Phase 5: Driller's Method** | `src/drillers_method.py` | Simulates Circulation 1 (OMW at constant ICP) and Circulation 2 (KMW linear step-down ICP $ightarrow$ FCP, then FCP). |
| **Phase 6: Wait & Weight Method** | `src/wait_and_weight.py` | Simulates single-circulation well kill with pre-mixed KMW on a continuous $0	ext{--}6,937$ stroke counter. |
| **Phase 7: Comparison & Sensitivity** | `src/method_comparison.py` | Verifies integer-stroke identity ($0	ext{--}6,937$) between W&W and Driller's Circ 2 and runs 6-parameter sensitivity studies. |

---

## 5. Scenario A and Scenario B Verified Results
| Parameter | Units | Scenario A (Moderate Kick) | Scenario B (Higher Underbalance) |
| :--- | :--- | :--- | :--- |
| **Measured Depth ($	ext{MD}$) / True Vertical Depth ($	ext{TVD}$)** | $	ext{ft}$ | $11,000 / 10,000$ | $11,000 / 10,000$ |
| **Original Mud Weight ($	ext{OMW}$)** | $	ext{ppg}$ | $10.00$ | $10.00$ |
| **Shut-In Drillpipe Pressure ($	ext{SIDPP}$)** | $	ext{psi}$ | $300.00$ | $600.00$ |
| **Shut-In Casing Pressure ($	ext{SICP}$, Independent Input)** | $	ext{psi}$ | $400.00$ | $750.00$ |
| **Observed Pit Gain ($V_{	ext{pit}}$, Independent Input)** | $	ext{bbl}$ | $12.00$ | $20.00$ |
| **Original Hydrostatic Pressure ($P_{	ext{hyd}}$)** | $	ext{psi}$ | $5,200.00$ | $5,200.00$ |
| **Formation Pressure ($P_f$)** | $	ext{psi}$ | $5,500.00$ | $5,800.00$ |
| **Kill Mud Weight ($	ext{KMW}$)** | $	ext{ppg}$ | $10.5769$ | $11.1538$ |
| **Initial Circulating Pressure ($	ext{ICP}$)** | $	ext{psi}$ | $750.00$ | $1,050.00$ |
| **Final Circulating Pressure ($	ext{FCP}$)** | $	ext{psi}$ | $475.96$ | $501.92$ |
| **Drillstring Volume ($V_{	ext{ds}}$)** | $	ext{bbl}$ | $187.049344$ | $187.049344$ |
| **Annular Volume ($V_{	ext{ann}}$)** | $	ext{bbl}$ | $506.604629$ | $506.604629$ |
| **Total Well System Volume ($V_{	ext{sys}}$)** | $	ext{bbl}$ | $693.653973$ | $693.653973$ |

---

## 6. Comparison of Driller's Method vs. Wait and Weight Method
| Metric | Driller's Method (Scen A / B) | Wait and Weight Method (Scen A / B) | Engineering Comparison |
| :--- | :--- | :--- | :--- |
| **Number of Circulations** | $2$ | $1$ | W&W eliminates the first OMW circulation. |
| **Circulation 1 Strokes & Time** | $6,937	ext{ stk}$ ($231.2333	ext{ min}$) | N/A | Driller's circulates full well system ($V_{	ext{ds}}+V_{	ext{ann}}$) at constant $	ext{ICP}$. |
| **Kill-Mud Phase A (Surface $ightarrow$ Bit)** | $1,871	ext{ stk}$ ($62.3667	ext{ min}$) | $1,871	ext{ stk}$ ($62.3667	ext{ min}$) | Linear DPP step-down from $	ext{ICP}$ to $	ext{FCP}$. |
| **Kill-Mud Phase B (Bit $ightarrow$ Surface)** | $+5,066	ext{ stk}$ ($168.8667	ext{ min}$) | $+5,066	ext{ stk}$ ($168.8667	ext{ min}$) | Continuous counter: $6,937 - 1,871 = 5,066	ext{ stk}$ at constant $	ext{FCP}$. |
| **Total Method Strokes** | $13,874	ext{ stk}$ | $6,937	ext{ stk}$ | W&W saves $6,937	ext{ strokes}$ ($50\%$ reduction). |
| **Total Active Pumping Time (@ $30	ext{ SPM}$)** | $462.4667	ext{ min}$ | $231.2333	ext{ min}$ | W&W saves $231.2333	ext{ min}$ of active pumping time. |
| **Influx Top @ Surface Milestone** | $6,817 / 6,737	ext{ stk}$ (Circ 1) | $6,817 / 6,737	ext{ stk}$ (Circ 1) | Occurs at $\lceil(V_{	ext{ds}}+V_{	ext{ann}}-V_{	ext{pit}})/0.10ceil$. |
| **Integer-Stroke Schedule Match ($0\dots 6,937$)** | Reference (Circ 2) | $\max |\Delta P| = 0.000000	ext{ psi}$ | Verified across all $6,938$ integer strokes in both scenarios. |
| **Mud Preparation Requirement** | Mix $	ext{KMW}$ before Circ 2 | Mix $	ext{KMW}$ before Circ 1 | Driller's allows immediate pumping; W&W requires pre-circulation mixing. |

---

## 7. Parametric Sensitivity Analysis Summary
1. **Effect of $	ext{SIDPP}$ ($100	ext{--}700	ext{ psi}$):** Linearly increases $P_f$ ($+1	ext{ psi/psi}$), $	ext{ICP}$ ($+1	ext{ psi/psi}$), $	ext{KMW}$ ($+0.1923	ext{ ppg per }100	ext{ psi}$ at $	ext{TVD}=10,000	ext{ ft}$), and $	ext{FCP}$ ($+8.65	ext{ psi per }100	ext{ psi}$).
2. **Effect of $	ext{OMW}$ ($9.0	ext{--}12.0	ext{ ppg}$ at fixed $	ext{SIDPP}=300	ext{ psi}$):** Increases $P_{	ext{hyd}}$ ($+520	ext{ psi/ppg}$) and $	ext{KMW}$ ($+1	ext{ ppg/ppg}$), while slightly decreasing $	ext{FCP}$ because the relative density ratio $	ext{KMW}/	ext{OMW} = 1 + \Delta	ext{MW}/	ext{OMW}$ decreases as $	ext{OMW}$ rises.
3. **Effect of $	ext{TVD}$ ($8,000	ext{--}11,000	ext{ ft}$):** Linearly increases $P_{	ext{hyd}}$ ($+520	ext{ psi per }1,000	ext{ ft}$) and reduces the mud-weight increment $\Delta	ext{MW} = 	ext{SIDPP}/(0.052 	imes 	ext{TVD})$ required to balance a fixed $	ext{SIDPP}$.
4. **Effect of $	ext{KRP}$ ($300	ext{--}600	ext{ psi}$):** Linearly increases both $	ext{ICP}$ ($+1	ext{ psi/psi}$) and $	ext{FCP}$ ($+	ext{KMW}/	ext{OMW}	ext{ psi/psi}$) with zero effect on $	ext{KMW}$.
5. **Effect of Effective Pump Output ($0.08	ext{--}0.14	ext{ bbl/stroke}$):** Inversely reduces total circulation strokes ($8,671	ext{ stk}$ at $0.08	ext{ bbl/stk}$ down to $4,955	ext{ stk}$ at $0.14	ext{ bbl/stk}$) and active pumping time.
6. **Effect of Pit Gain ($4	ext{--}28	ext{ bbl}$):** Under the simplified plug-flow model, larger pit gain reduces the volume of clean mud above the influx ($V_{	ext{sys}} - V_{	ext{pit}}$), causing the influx leading edge to reach the surface choke earlier ($6,897	ext{ stk}$ at $4	ext{ bbl}$ vs. $6,657	ext{ stk}$ at $28	ext{ bbl}$), while complete removal remains at $6,937	ext{ stk}$.

---

## 8. Engineering Assumptions and Limitations
- **Incompressible Single-Phase Plug Displacement:** Influx is modelled as a piston-like plug without gas-law expansion ($PV=ZnRT$), multiphase slip velocity, or dispersion.
- **No Gas Migration During Shut-In / Waiting:** Assumes constant bottomhole and surface pressures once stabilised without percolation during Wait and Weight mud preparation.
- **No Annular Casing-Pressure / Shoe-Fracture Transient Model:** Simulates the **drillpipe circulating pressure schedule** ($	ext{ICP} ightarrow 	ext{FCP}$); dynamic annular casing pressure profiles and $	ext{MAASP}$ breakdown are outside the scope of this simplified model.
- **Active Pumping Time Only:** Reported times ($N_{	ext{strokes}}/	ext{SPM}$) exclude surface mud mixing, flow checks, shut-in stabilisation, and rig operational delays.

---

## 9. Conclusion and References
The six-module Python simulator and its 40-test verification suite rigorously validate well-control fundamentals, demonstrating that while Wait and Weight requires half the pump strokes and active pumping time of the Driller's Method ($6,937$ vs. $13,874	ext{ strokes}$), its kill-mud drillpipe pressure schedule is point-by-point identical to the Second Circulation of the Driller's Method.

### References
1. Bourgoyne, A. T., Millheim, K. K., Chenevert, M. E., & Young, F. S. (1986). *Applied Drilling Engineering* (SPE Textbook Series, Vol. 2). Society of Petroleum Engineers.
2. Grace, R. D. (2003). *Blowout and Well Control Handbook*. Gulf Professional Publishing.
3. International Well Control Forum (IWCF). *Drilling Well Control Level 3 & 4 Formula Sheet (Field Units)*.
