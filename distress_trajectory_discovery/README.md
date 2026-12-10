# Distress Trajectory Discovery System

**Unsupervised Machine Learning for Understanding Distress Patterns Over Time**

> **Academic Disclaimer:** This project uses synthetic data for educational and academic demonstration purposes only. It is not a medical diagnostic tool and must not be used for clinical decisions or individual mental health assessment.

---

## 1. Problem Statement & Objective

Traditional mental health monitoring frequently relies on a single current distress score, even though individuals with the same score today can be following very different trajectories over time (escalating, recovering, remaining stable, or fluctuating).

This project implements a complete **Unsupervised Machine Learning** pipeline and an interactive **Streamlit** dashboard that:
1. Groups individuals by their **8-week distress trajectory shape** (using mean-centered weekly observations, `StandardScaler`, and `KMeans` with `k = 4`).
2. Evaluates clustering quality via **Silhouette Score** and visualizes clusters in 2D using **PCA**.
3. Analyzes **simulated follow-up outcome separation** strictly post-clustering.
4. Identifies the **earliest separable timepoint** across progressive observation windows (Weeks 1–2 through Weeks 1–8).
5. Benchmarks trajectory clustering against a **mandatory Week-8 current-score quantile baseline** (Low / Medium / High Distress).
6. Provides an **Analyze Individual Trajectory** module that assigns new user-entered 8-week scores using the pre-trained scaler and K-Means model.

---

## 2. Project Structure

```text
distress_trajectory_discovery/
├── app.py                     # Multi-page interactive Streamlit dashboard
├── generate_data.py           # Reproducible synthetic dataset generator (500 individuals)
├── model.py                   # Unsupervised ML pipeline, evaluation, and prediction module
├── requirements.txt           # Python dependencies
├── run.sh                     # One-command macOS launcher script
├── README.md                  # Project documentation and presentation guide
├── data/
│   └── distress_trajectory_data.csv
└── models/
    ├── scaler.pkl             # Fitted StandardScaler (centered 8-week trajectories)
    └── kmeans_model.pkl       # Fitted KMeans (k=4) model
```

---

## 3. Quick Start & Execution Instructions

### Option A: Standard Setup (macOS & Windows)

```bash
cd distress_trajectory_discovery
pip install -r requirements.txt
python generate_data.py
python model.py
streamlit run app.py
```

*(If using a virtual environment such as `.venv`, activate it first or run `.venv/bin/python` and `.venv/bin/streamlit`.)*

### Option B: macOS One-Click Script

```bash
cd distress_trajectory_discovery
./run.sh
```

---

## 4. Machine Learning Pipeline Summary

- **Dataset:** 500 synthetic individuals (`IND_001`–`IND_500`), ages 18–80, 8 weekly distress scores (`0–10`), zero missing values, and a synthetic follow-up outcome (`0–100`).
- **Strict Feature Isolation:** Only `week_1` through `week_8` are used for clustering. `age`, `follow_up_outcome`, and `synthetic_pattern` are excluded from model training.
- **Trajectory Centering:** Each individual's 8-week mean is subtracted from their weekly scores so K-Means clusters **trajectory shapes** rather than baseline severity.
- **Standardization & Clustering:** `StandardScaler` + `KMeans(n_clusters=4, random_state=42, n_init=20)`.
- **Automatic Cluster Naming:** Cluster IDs are never hardcoded; `describe_clusters()` inspects each inverse-transformed centroid's slope and volatility to assign accurate names (*Increasing*, *Decreasing*, *Stable Low*, *Fluctuating*).

---

## 5. Dashboard Pages

1. **Overview** — KPI summary cards, problem statement, objectives, and clustering methodology.
2. **Dataset Explorer** — Interactive table, cluster filter, individual inspector, trajectory plot, and CSV download.
3. **Trajectory Discovery** — All 4 cluster cards, raw vs. centered average trajectories, and 2D PCA scatter plot.
4. **Analyze Individual Trajectory** — Interactive Age + 8-week score sliders, *Analyze Trajectory* and *Try Sample Data* buttons, real-time K-Means prediction, and cluster-average comparison.
5. **Outcome Analysis** — Simulated post-clustering follow-up outcome comparison across clusters.
6. **Earliest Separable Timepoint** — Progressive Silhouette Score evaluation from Weeks 1–2 through Weeks 1–8.
7. **Baseline Comparison** — Week-8 quantile grouping vs. 8-week trajectory clustering with cross-tabulation and real overlapping examples.
8. **About the Project** — Plain-language explanations of Unsupervised Learning, K-Means, Trajectory Analysis, PCA, Silhouette Score, and Baseline Comparison.
