FL-IDS: Federated Learning–Based Intrusion Detection System (FedAvg vs FedShield)
High-Performance Federated AI for Scalable and Secure IoT Systems: A Blockchain-Enabled Approach

This repository contains the full experimental codebase for evaluating Federated Learning (FL) methods for Intrusion Detection Systems (IDS) using real-world IoT security datasets. It includes baseline FedAvg and a novel robust FL algorithm FedShield, implemented using TensorFlow/Keras, Flower, Python multiprocessing, and optimized data pipelines.

🌟 Key Features
1. Complete Federated IDS Framework

Centralized and Federated Training (FedAvg & FedShield)

GPU-accelerated training using TensorFlow

Ray + multiprocessing for parallel simulation of multiple clients

Modular dataset loading and pipeline

2. Novel Algorithm: FedShield

FedShield integrates:

Proximal regularization (FedProx-like stability)

Client personalization

Cosine-similarity screening to reduce poisoned updates

Robust aggregation with outlier suppression

Configurable hyperparameters: mu, tau, screening threshold

3. Dataset Support

All datasets are configured in configs/dataset_paths.json:

CICIDS2017

TON_IoT

BoT-IoT (auto-downsampled due to huge size)

Edge-IIoTset (ML + DNN variants)

Binary versions of all datasets (*_bin)

📁 Repository Structure
fl-ids/
│
├── scripts/
│   ├── real_fl_run_fedavg.py
│   ├── real_fl_run_fedshield.py
│   ├── make_fedavg_fedshield_summary.py
│   └── utils/ (dataset loaders, model builder, metrics)
│
├── configs/
│   └── dataset_paths.json
│
├── runs/
│   ├── *.csv                # All experiment outputs
│   └── trash/               # Auto-filtered or debug files
│
├── models/                  # (optional future)
└── README.md

🚀 Running Experiments
1. FedAvg

Example (TON_IoT):

python scripts/real_fl_run_fedavg.py \
    --dataset toniots \
    --clients 5 \
    --rounds 10 \
    --out runs/toniots_fedavg_r10_c5.csv

2. FedShield

Example:

python scripts/real_fl_run_fedshield.py \
    --dataset cicids2017 \
    --clients 5 \
    --rounds 10 \
    --mu 0.0005 \
    --tau 0.2 \
    --out runs/cicids_fedshield_mu5e4_tau02_r10.csv

📊 Summaries & Comparison Tools
Generate full FedAvg vs FedShield summary across all datasets:
python scripts/make_fedavg_fedshield_summary.py --clean


This outputs:

runs/fedavg_fedshield_summary_clean.csv


Containing columns:

dataset

algo

clients

rounds

macro_f1

pr_auc

🧪 Datasets (Short Descriptions)
1. CICIDS2017

Large, widely-used dataset with:

8 attack classes (DDoS, PortScan, SQL, Bot, etc.)

Designed for academic IDS benchmarking

2. TON_IoT

Real IoT sensor network logs with:

Heterogeneous sensor data

Real-world anomalies and cyberattacks

3. BoT-IoT

Very large dataset (hundreds of GB)

DDoS, DoS, Keylogging, Data Exfiltration

Extremely imbalanced → downsampled for FL experiments

4. Edge-IIoTset

Industry-grade IoT dataset with:

Clean ML subset

DNN-friendly version

Complex industrial attack traces

💡 Results Overview (Short Summary)

Early results (Nov 2025) indicate:

FedShield consistently improves macro-F1 and PR-AUC compared to FedAvg

Improvements are largest under:

Non-IID data splits

Poisoning scenarios

Datasets with diverse feature distributions (TON_IoT, Edge-IIoT)

Overheads remain reasonable due to cosine screening + proximal stabilization

Full performance summary stored in:

runs/fedavg_fedshield_summary_clean.csv

📚 Research Context

This project forms part of the PhD dissertation:

“High-Performance Federated AI for Scalable and Secure IoT Systems:
A Blockchain-Enabled Approach”

Harrisburg University of Science and Technology
Advisor: Dr. Majid Shaalan

👨‍💻 Developer

Nakul Rajendra Deshpande
PhD Researcher · Network Engineer · AI + Blockchain Systems

GitHub: https://github.com/deshnakul

🔮 Roadmap

Integrate Hyperledger Fabric logging

Run FedShield on cyber-range (MITRE Caldera)

Add explainability (SHAP/LIME)

Deploy live FL clients on IoT devices

Add FedShield v2 (adaptive robust aggregation)
