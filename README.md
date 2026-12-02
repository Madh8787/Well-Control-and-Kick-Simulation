# Well Control and Kick Simulation Using Python (Complete Project: Phases 2–7)

> **EDUCATIONAL SIMULATION ONLY:** All datasets, thresholds, and calculations in this repository are hypothetical and designed for Petroleum Engineering academic study and interview preparation. Not an operational well-control simulator.

## 1. Repository Structure (GitHub-Ready)
```text
.
├── README.md
├── PROJECT_REPORT.md
├── docs/
│   └── phase2_engineering_documentation.md
├── notebooks/
│   └── Well_Control_and_Kick_Simulation_Colab.ipynb
├── data/
│   ├── base_well_data.json
│   ├── scenario_B_high_underbalance.json
│   ├── well_geometry.csv
│   ├── kick_detection_readings.csv
│   └── pressure_readings.csv
├── src/
│   ├── __init__.py
│   ├── pressure_calculations.py
│   ├── kick_detection.py
│   ├── well_geometry.py
│   ├── drillers_method.py
│   ├── wait_and_weight.py
│   └── method_comparison.py
├── tests/
│   ├── __init__.py
│   ├── test_pressure_calculations.py
│   ├── test_kick_detection.py
│   ├── test_well_geometry.py
│   ├── test_drillers_method.py
│   ├── test_wait_and_weight.py
│   └── test_method_comparison.py
└── outputs/
    ├── tables/
    │   ├── kick_detection_results.csv
    │   ├── drillstring_capacity.csv
    │   ├── annular_capacity.csv
    │   ├── pump_stroke_summary.csv
    │   ├── drillers_method_schedule.csv
    │   ├── drillers_method_summary.csv
    │   ├── wait_and_weight_schedule.csv
    │   ├── wait_and_weight_summary.csv
    │   ├── method_comparison_summary.csv
    │   └── sensitivity_analysis_results.csv
    └── graphs/
        ├── kick_detection_flow_rates.png
        ├── kick_detection_pit_gain.png
        ├── kick_detection_standpipe_pressure.png
        ├── drillers_method_pressure_schedule.png
        ├── wait_and_weight_pressure_schedule.png
        ├── method_comparison_overlay.png
        └── sensitivity_analysis_6panel.png
```

## 2. Execution Instructions
1. **Run the complete automated test suite (40 tests across Phases 2–7):**
   ```bash
   python -m unittest discover -s tests -v
   ```
2. **Regenerate all CSV tables and engineering graphs:**
   ```bash
   python -m src.kick_detection
   python -m src.well_geometry
   python -m src.drillers_method
   python -m src.wait_and_weight
   python -m src.method_comparison
   ```
3. **Interactive Notebook:** Open `notebooks/Well_Control_and_Kick_Simulation_Colab.ipynb` in Google Colab or Jupyter.
