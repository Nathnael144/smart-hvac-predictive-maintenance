# Endterm Project: Smart HVAC Predictive Maintenance, Edge AI Control & Bellman SOA Cloud Optimization
**Course:** Internet of Things and Big Data (2026–2027) — KBTU  
**Team:** Amir Baimagambetov, Artur Knauer, Rakhimzhan Sadykov, Mengist Biresaw Nathnael

## Project Structure
```text
endterm iot project/
├── requirements.txt                         # Pinned production Python dependencies
├── code/
│   ├── run_full_endterm_pipeline.py         # Master 6-module reproducible pipeline (Metrics + XML + 4x 300-DPI Figs)
│   ├── edge_gateway.py                      # Production Edge Gateway (MAD Z-score + RbyE + 51B binary MQTT)
│   └── cloud_consumer.py                    # Production Async Cloud Consumer (RAM cap + Disk Spillover + Micro-Batching)
├── docker/
│   ├── docker-compose.yml                   # 1-command Mosquitto + InfluxDB + Edge + Cloud stack
│   └── mosquitto.conf                       # Bounded queues & persistent disk spillover config
├── figures/                                 # Publication-grade 300-DPI figures
│   ├── Fig_Impl_1_Edge_AI.png               # Report/Slide Fig 1: Edge Bandwidth + Anti-Poisoning
│   ├── Fig_Impl_2_Control_SOA.png           # Report/Slide Fig 2: Pre-Cooling Surge + 30s Chaos Spillover
│   ├── Fig1_Edge_Telemetry_HEAT_Bandwidth.png
│   ├── Fig2_AI_Diagnostics_XAI_RUL.png
│   ├── Fig3_Distance_Control_PreCooling.png
│   └── Fig4_SOA_Bellman_FaultTolerance_ROI.png
├── latex/
│   ├── endterm_paper.tex                    # Complete IEEE Conference Paper (Overleaf-ready)
│   └── endterm_presentation.tex             # Complete 16:9 Beamer Defense Slides (Overleaf-ready)
└── outputs/
    ├── soa_routing_policy.xml               # Auto-generated Bellman DP SOA routing XML
    └── endterm_metrics.json                 # Complete verified quantitative metrics
```

## Data
All data in this project is **simulated**; no field measurements are used.
- **Fault dataset (49,000 rows):** `generate_lbnl_fcu_dataset()` creates 49 fan coil unit scenarios from physics-based formulas and random noise. The fault types are inspired by the LBNL fan coil unit dataset, but no LBNL measurements are included.
- **Heat-load data and live gateway readings:** also generated in code.

The results show how the system behaves on simulated data. They do not prove the same performance on real equipment.

## Quick Start

### 1. Reproduce Full 6-Module Analytics, Metrics, XML & 300-DPI Dashboards
```bash
pip install -r requirements.txt
python code/run_full_endterm_pipeline.py
```

### 2. Run Local Dry-Run Verification (No Docker/Broker Needed)
```bash
python code/edge_gateway.py --dry-run --cycles 240 --interval 0.005
python code/cloud_consumer.py --dry-run
```

### 3. Run Live Docker IIoT Pipeline (Live Demo during Defense)
```bash
cd docker
docker compose up --build
```
This launches Eclipse Mosquitto (port 1883), InfluxDB v1.8 (port 8086), the binary MQTT Edge Gateway (51-byte packets), and the Asynchronous Micro-Batch Cloud Consumer.

### 4. Compile Paper & Slides in Overleaf
1. Upload `latex/endterm_paper.tex` (or `latex/endterm_presentation.tex`) together with `figures/Fig_Impl_1_Edge_AI.png` and `figures/Fig_Impl_2_Control_SOA.png` into one Overleaf project folder (or upload the entire `endterm iot project/` folder as a ZIP).
2. Click **Recompile** (`pdfLaTeX`). All code listings, tables, formulas, XML policy, and figures compile cleanly out of the box.
