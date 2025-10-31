
# SPFRI — Sustainable Predictive Fleet & Route Intelligence

## Overview
This project is a prototype for the OFI Services Logistics Innovation Challenge (NexGen Logistics). It includes a Streamlit app that:
- Predicts delivery delays using historical orders and delivery execution data.
- Provides prototype route & fleet optimization logic.
- Builds a sustainability dashboard for CO₂ insights.
- Correlates customer feedback with delivery performance.

## Demo
[Watch it Here](https://drive.google.com/file/d/1BRGPlQNeYlyUF0TYZPWvbBRAAjJu2K8u/view?usp=sharing)

## Requirements
- Python 3.9+
- Install dependencies:
```bash
pip install -r requirements.txt
```

## Dataset
Place the provided CSV files into the `data/` directory at the project root. Required filenames:
- orders.csv
- delivery_performance.csv
- routes_distance.csv
- vehicle_fleet.csv
- warehouse_inventory.csv
- customer_feedback.csv
- cost_breakdown.csv

(The original dataset provided in the challenge can be extracted and placed into this folder.)

## Run
```bash
streamlit run app.py
```

## Files
- `app.py` — Streamlit application (entry point)
- `utils.py` — Data loading and preprocessing helpers
- `models.py` — Modeling and SHAP explanation utilities
- `requirements.txt` — Python dependencies
- `Innovation_Brief.pdf` — Short project brief (deliverable)
- `docs/` — supplementary docs and notes

## Notes & Next steps
- SHAP may require additional installation steps, and on some systems you may need to install `shap` binary dependencies.
- For production-grade routing optimization, integrate Google OR-Tools with a routing engine (OSRM/GraphHopper) and real-time traffic APIs.
