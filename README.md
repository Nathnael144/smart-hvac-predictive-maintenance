# Endterm Project: Smart HVAC Predictive Maintenance, Edge AI Control & Bellman SOA Cloud Optimization
**Course:** Internet of Things and Big Data (2026вЂ“2027) вЂ” KBTU  
**Team:** Amir Baimagambetov, Artur Knauer, Rakhimzhan Sadykov, Mengist Biresaw Nathnael

## Project Structure
```text
endterm iot project/
в”њв”Ђв”Ђ requirements.txt                         # Pinned production Python dependencies
в”њв”Ђв”Ђ code/
в”‚   в”њв”Ђв”Ђ run_full_endterm_pipeline.py         # Master 6-module reproducible pipeline (Metrics + XML + 4x 300-DPI Figs)
в”‚   в”њв”Ђв”Ђ edge_gateway.py                      # Production Edge Gateway (MAD Z-score + RbyE + 51B binary MQTT)
в”‚   в””в”Ђв”Ђ cloud_consumer.py                    # Production Async Cloud Consumer (RAM cap + Disk Spillover + Micro-Batching)
в”њв”Ђв”Ђ docker/
в”‚   в”њв”Ђв”Ђ docker-compose.yml                   # 1-command Mosquitto + InfluxDB + Edge + Cloud stack
в”‚   в””в”Ђв”Ђ mosquitto.conf                       # Bounded queues & persistent disk spillover config
в”њв”Ђв”Ђ figures/                                 # Publication-grade 300-DPI figures
в”‚   в”њв”Ђв”Ђ Fig_Impl_1_Edge_AI.png               # Report/Slide Fig 1: Edge Bandwidth + Anti-Poisoning
в”‚   в”њв”Ђв”Ђ Fig_Impl_2_Control_SOA.png           # Report/Slide Fig 2: Pre-Cooling Surge + 30s Chaos Spillover
в”‚   в”њв”Ђв”Ђ Fig1_Edge_Telemetry_HEAT_Bandwidth.png
в”‚   в”њв”Ђв”Ђ Fig2_AI_Diagnostics_XAI_RUL.png
в”‚   в”њв”Ђв”Ђ Fig3_Distance_Control_PreCooling.png
в”‚   в””в”Ђв”Ђ Fig4_SOA_Bellman_FaultTolerance_ROI.png
в”њв”Ђв”Ђ latex/
в”‚   в”њв”Ђв”Ђ endterm_paper.tex                    # Complete IEEE Conference Paper (Overleaf-ready)
в”‚   в””в”Ђв”Ђ endterm_presentation.tex             # Complete 16:9 Beamer Defense Slides (Overleaf-ready)
в””в”Ђв”Ђ outputs/
    в”њв”Ђв”Ђ soa_routing_policy.xml               # Auto-generated Bellman DP SOA routing XML
    в””в”Ђв”Ђ endterm_metrics.json                 # Complete verified quantitative metrics
```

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
