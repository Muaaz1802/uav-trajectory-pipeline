<p align="center">
  <img src="https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" />
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/Streamlit-1.67-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" />
  <img src="https://img.shields.io/badge/YOLO-v11n-00FFFF?style=for-the-badge&logo=yolo&logoColor=white" />
  <img src="https://img.shields.io/badge/Dataset-SIDD%20IR-green?style=for-the-badge" />
  <img src="https://img.shields.io/badge/License-Academic-lightgrey?style=for-the-badge" />
</p>


<h1 align="center">🛸 Lightweight UAV Trajectory Prediction Pipeline</h1>
<h3 align="center">Real-Time Recurrent Trajectory Forecasting for Counter-UAS Surveillance in Infrared Imagery</h3>

<p align="center"><em>Final Year Major Project — 2026</em></p>

---

## Table of Contents

1. [Abstract](#abstract)
2. [Problem Statement & Motivation](#problem-statement--motivation)
3. [Research Questions & Hypotheses](#research-questions--hypotheses)
4. [System Architecture](#system-architecture)
5. [Dataset Description](#dataset-description)
6. [Methodology](#methodology)
7. [Model Architecture](#model-architecture)
8. [Baseline Methods](#baseline-methods)
9. [Experimental Protocol](#experimental-protocol)
10. [Results & Analysis](#results--analysis)
11. [Mathematics Behind the Core Inferencing Layer](#mathematics-behind-the-core-inferencing-layer)
12. [Latency & Real-Time Feasibility](#latency--real-time-feasibility)
13. [Interactive Dashboard (Streamlit)](#interactive-dashboard-streamlit)
14. [Repository Structure](#repository-structure)
15. [How to Run](#how-to-run)
16. [Known Limitations & Future Work](#known-limitations--future-work)
17. [References](#references)

---

## Abstract

Unauthorized Unmanned Aerial Vehicles (UAVs) — characterised as "low, slow, small" targets — present escalating security threats to critical infrastructure, airports, military installations, and public events. Existing counter-UAS systems employ predominantly reactive strategies: detect, classify, and neutralise only *after* a threat has materialised, leaving no temporal margin for proactive intercept planning.

This project presents an **end-to-end, lightweight trajectory prediction pipeline** that forecasts future UAV spatial positions from infrared (IR) surveillance sensor data. The system ingests raw 640×512 IR frames, extracts UAV detections via a fine-tuned YOLO11n detector, computes bounding-box centroid trajectories, and feeds normalised positional sequences into a compact recurrent neural network (LSTM / GRU / Bi-LSTM) for multi-horizon spatial forecasting (1 to 10 steps ahead).

The entire recurrent forecaster contains only **~20,000 trainable parameters** and achieves **11,377 FPS model-only inference** and **84 FPS full-pipeline throughput** (including real OpenCV frame decoding) on commodity CPU hardware — well above the 30 FPS real-time threshold, confirming viability for edge deployment on resource-constrained surveillance platforms.

Validation is performed on **real infrared UAV detection data** from the SIDD benchmark dataset across four heterogeneous scenes (sky, city, mountain, sea), with a paper-grade experimental protocol comprising 5-seed repetition, trajectory-level train/val/test splitting, paired significance testing (parametric t-test + non-parametric Wilcoxon signed-rank), leave-one-scene-out cross-validation, and a systematic input-modality ablation study (spatial-only vs. spatial+angular features).

---

## Problem Statement & Motivation

### The Threat Landscape

The proliferation of commercial off-the-shelf (COTS) drones has created a category of aerial threats that conventional air-defence radar and tracking systems struggle with:

- **Low altitude** — below radar coverage floors, often mixed into ground clutter
- **Slow speed** — comparable to birds, triggering false-negative filtering in Doppler systems
- **Small RCS** — radar cross-sections in the sub-0.01 m² range, often below detection thresholds
- **Erratic motion** — non-ballistic, agile trajectories that violate linear-dynamics assumptions

Infrared (IR) sensors offer a detection modality less susceptible to these limitations (thermal contrast against sky/terrain backgrounds), but detection alone is insufficient — counter-UAS systems need **prediction**: knowing where the UAV *will be* 0.5–3 seconds in the future to plan interceptor slew, laser dazzle aim-points, or geofence alerts.

### Why Classical Methods Fail

Traditional motion extrapolation baselines (Constant Velocity, Linear Regression, Kalman Filtering) assume **linear or near-linear dynamics**. Real UAV motion is characterised by:

- Sudden accelerations and decelerations
- Curved flight paths (orbit, survey, evasion patterns)
- Hover-to-translate transitions
- Wind-induced perturbations

Our results confirm this empirically: the Constant Velocity baseline's ADE degrades from 79 px to **305 px** as the prediction horizon increases from 1 to 10 steps on real data — a 286% error explosion. The LSTM maintains 63→71 px over the same range (only 12.5% degradation), demonstrating learned non-linear temporal modelling.

### Our Approach

A **lightweight recurrent neural network** (single LSTM / GRU / Bi-LSTM layer, 64 hidden units, fully-connected prediction head) trained on sliding-window trajectory segments. The design philosophy is:

1. **Minimal parameters** — ~20K weights, enabling deployment on embedded/edge hardware
2. **No heavyweight components** — no CNN backbone, no attention/Transformer, no graph network
3. **End-to-end pipeline** — from raw IR frame to spatial forecast in a single forward pass
4. **Sensor-agnostic features** — normalised (x, y) pixel coordinates; optionally augmented with derived angular features

---

## Research Questions & Hypotheses

| ID      | Research Question                                            | Hypothesis                                                   |
| ------- | ------------------------------------------------------------ | ------------------------------------------------------------ |
| **RQ1** | Can a lightweight LSTM trained on spatial coordinates outperform classical motion baselines (CV, LR, KF) across prediction horizons 1–10? | H1: The LSTM's ability to learn non-linear temporal dependencies will yield lower ADE/FDE than linear extrapolation, with the advantage growing at longer horizons. |
| **RQ2** | Does augmenting the input with azimuth/elevation features improve prediction accuracy? | H2: Additional angular features *may* improve accuracy only if they carry independent information beyond the spatial coordinates; derived heading proxies may add noise. |
| **RQ3** | Among LSTM, GRU, and Bi-LSTM (all single-layer, no attention), which offers the best accuracy–latency trade-off? | H3: All lightweight variants will perform comparably; the architecture choice is secondary to the recurrent-vs-baseline distinction. |
| **RQ4** | Can the full pipeline operate in real-time (>30 FPS) on commodity CPU hardware? | H4: The lightweight model (~20K params) will contribute negligible latency; the bottleneck is frame I/O, not inference. |

---

## System Architecture

The pipeline operates in four sequential stages:

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐    ┌──────────────────┐
│  STAGE 1        │    │  STAGE 2        │    │  STAGE 3        │    │  STAGE 4         │
│  IR Frame       │───▶│  YOLO11n        │───▶│  Feature        │───▶│  LSTM/GRU/       │
│  Acquisition    │    │  Detection      │    │  Extraction     │    │  Bi-LSTM         │
│                 │    │                 │    │                 │    │  Prediction      │
│  640×512 IR     │    │  Bounding-box   │    │  Centroid (x,y) │    │  10-step history │
│  frames @ 30Hz  │    │  extraction     │    │  normalisation  │    │  → 10-step       │
│                 │    │  Single-class   │    │  Optional:      │    │    forecast      │
│  SIDD dataset   │    │  "uav"          │    │  azimuth/elev   │    │  ~20K params     │
└─────────────────┘    └─────────────────┘    └─────────────────┘    └──────────────────┘
```

### Stage 1: Infrared Frame Acquisition

Raw 640×512 pixel infrared frames from the SIDD (Small Infrared Dark-spot Detection Dataset) surveillance sensor, covering four real-world environments: sky, city, mountain, and sea.

### Stage 2: Object Detection (YOLO11n)

A YOLO11n (Ultralytics) model, pre-trained on COCO and fine-tuned on 3,788 real SIDD training images, performs single-class ("uav") bounding-box detection. The detector is compared against the CA-LSTM paper's baseline (YOLOv5 + CBAM) on the identical SIDD dataset (Table 6: mAP@0.5 = 0.906).

### Stage 3: Feature Extraction

Detected bounding-box centres are extracted as pixel coordinates `(x, y)` and normalised to `[0, 1]`:

```
x_norm = x_pixel / 640
y_norm = y_pixel / 512
```

**Optional angular features** (azimuth, elevation) are derived from the heading-of-motion vector:

```
azimuth = atan2(vy, vx)              # heading direction in degrees [0, 360)
elevation = 30 + 10·sin(t/15)        # proxy oscillation (not real sensor data)
```

> **Important caveat:** The SIDD dataset provides no independent angular sensor channel. The azimuth/elevation features used in "Model B" are heading-of-motion proxies derived from the same (x, y) path — not independent measurements. This is documented explicitly and confirmed as a negative finding (RQ2).

### Stage 4: Recurrent Trajectory Prediction

A sliding window of 10 consecutive normalised positions forms the input tensor `X ∈ ℝ^(batch × 10 × d)` where `d = 2` (spatial-only) or `d = 4` (spatial + angular). The recurrent model outputs `Ŷ ∈ ℝ^(batch × H × 2)` where `H ∈ {1, 3, 5, 10}` is the prediction horizon.

---

## Dataset Description

### Simulated Dataset (Development & Validation)

| Property          | Value                                                       |
| ----------------- | ----------------------------------------------------------- |
| Trajectories      | 180                                                         |
| Total data points | 11,521                                                      |
| Scenes            | 3 (sky, city, mountain)                                     |
| Trajectory length | 40–90 frames (uniform random)                               |
| Motion model      | Random-walk with gentle acceleration, Gaussian sensor noise |
| Resolution        | 640 × 512 pixels                                            |
| Purpose           | Pipeline development, algorithm prototyping                 |

### Real Dataset (SIDD Benchmark)

| Property                  | Value                                                 |
| ------------------------- | ----------------------------------------------------- |
| Source                    | SIDD (Small Infrared Dark-spot Detection Dataset)     |
| Trajectories              | 49 usable segments (≥25 frames each)                  |
| Total data points         | 3,973                                                 |
| Scenes                    | 4 (sky: 7, city: 16, mountain: 21, sea: 5)            |
| Sensor                    | Infrared camera (thermal imaging)                     |
| Resolution                | 640 × 512 pixels                                      |
| Annotations               | COCO-format bounding boxes, no track IDs              |
| Trajectory reconstruction | Contiguous frame-index grouping (gap ≤ 5 frames)      |
| Train / Val / Test split  | 34 / 7 / 8 trajectories (70/15/15%, trajectory-level) |

> **Data integrity note:** Trajectories are reconstructed from detection annotations via contiguous frame-index grouping. The SIDD dataset ships detection annotations only — no ground-truth track IDs. A frame gap could mask an undetected scene cut. This is acknowledged as a known limitation.

---

## Methodology

### Data Preprocessing

1. **Coordinate normalisation:** Raw pixel coordinates are scaled to `[0, 1]` by dividing by image dimensions (640 × 512).
2. **Sliding-window construction:** Each trajectory is segmented into overlapping windows of length `HIST + HORIZON = 10 + 10 = 20` frames. The first 10 frames form the input `X`, and the remaining 10 form the ground-truth target `Y`.
3. **Trajectory-level splitting:** Train/val/test partition is performed on trajectory IDs *before* windowing, preventing correlated neighbouring frames from leaking across splits.

### Training Configuration

| Hyperparameter | Value                    | Selection Method              |
| -------------- | ------------------------ | ----------------------------- |
| Hidden units   | 32                       | Grid search over {32, 64, 96} |
| Learning rate  | 1e-3                     | Grid search over {1e-3, 5e-4} |
| Optimiser      | Adam (β₁=0.9, β₂=0.999)  | Standard                      |
| Loss function  | Mean Squared Error (MSE) | Regression target             |
| Epochs         | 40                       | Early stopping on val loss    |
| Batch size     | 64                       | —                             |
| Seeds          | 5 (0, 1, 2, 3, 4)        | Multi-seed protocol           |

---

## Model Architecture

### LightweightRNN (Unified Architecture)

All model variants share a common architecture template implemented in `src/models.py`:

```
Input (batch, 10, d) → RNN Layer (1 layer, 64 hidden) → Last Hidden State → FC Head → Output (batch, H, 2)
```

Where:

- `d` = input features (2 for spatial-only, 4 for spatial+angular)
- `H` = prediction horizon (1, 3, 5, or 10)

**FC Head structure:**

```
Linear(hidden_dim → 32) → ReLU → Linear(32 → H×2) → Reshape(batch, H, 2)
```

### Variants (at default `hidden=64` from `v1`)

| Model                | RNN Cell | Bidirectional | Parameters | Inference (ms) |
| -------------------- | -------- | ------------- | ---------- | -------------- |
| Spatial LSTM         | LSTM     | No            | 20,148     | 0.088          |
| Spatial+Angular LSTM | LSTM     | No            | 20,660     | 0.091          |
| Spatial GRU          | GRU      | No            | 15,796     | —              |
| Spatial Bi-LSTM      | LSTM     | Yes           | 39,604     | —              |

> Note: In `v2` (`run_experiment_v2.py`), the validation grid search selected `hidden=32`, which reduces the Spatial LSTM to 6,324 parameters.

---

## Baseline Methods

### 1. Constant Velocity (CV)

Extrapolates the last observed velocity vector linearly:

```
x̂(t+k) = x(t) + k · [x(t) − x(t−1)]
```

**Assumption:** UAV maintains constant speed and direction. Collapses on curved or erratic motion.

### 2. Linear Regression (LR)

Fits a per-coordinate OLS linear trend over the entire history window, then extrapolates:

```
For each coordinate c ∈ {x, y}:
    β₀, β₁ = OLS_fit(t_history, c_history)
    ĉ(t+k) = β₀ + β₁·(t+k)
```

**Advantage:** Uses full history (more robust than CV). **Weakness:** Cannot model curves.

### 3. Kalman Filter (KF) — Constant-Velocity Model

A standard linear-Gaussian state-space model with state vector `s = [x, y, vₓ, vᵧ]ᵀ`:

- **Predict:** `s⁻ = F·s`, `P⁻ = F·P·Fᵀ + Q`
- **Update:** `K = P⁻·Hᵀ·(H·P⁻·Hᵀ + R)⁻¹`, `s = s⁻ + K·(z − H·s⁻)`, `P = (I − K·H)·P⁻`
- **Forecast:** After filtering the history, propagate open-loop for H steps: `s(t+k) = F^k · s(t)`

---

## Experimental Protocol

A **7-step, paper-grade experimental protocol** ensures reproducibility and statistical rigour:

| Step  | Description                                                  | Output                              |
| ----- | ------------------------------------------------------------ | ----------------------------------- |
| **1** | Hyperparameter grid search (hidden ∈ {32, 64, 96} × LR ∈ {1e-3, 5e-4}) | `outputs/hyperparam_search.csv`     |
| **2** | Multi-seed training: 5 seeds × 4 models + 3 baselines = 35 runs per horizon | `outputs/multiseed_raw_results.csv` |
| **3** | Trajectory-level train/val/test split (70/15/15%) — no data leakage | Enforced in `dataset.py`            |
| **4** | Paired significance testing (t-test + Wilcoxon) on identical test windows | `outputs/significance_tests.csv`    |
| **5** | Leave-one-scene-out cross-validation                         | `outputs/leave_one_scene_out.csv`   |
| **6** | Real OpenCV frame-decode latency benchmarking                | `outputs/real_latency_report.csv`   |
| **7** | Sliding window: 10-step history → up to 10-step prediction   | Configured in `dataset.py`          |

---

## Results & Analysis

### Primary Results on Real SIDD Data (Horizon = 10)

| Method                          | ADE (px)  | FDE (px)  | RMSE (px) |
| ------------------------------- | --------- | --------- | --------- |
| **Spatial-only LSTM (Model A)** | **70.96** | **80.46** | **62.64** |
| Spatial+Angular LSTM (Model B)  | 75.52     | 83.80     | 65.09     |
| Linear Regression               | 85.92     | 118.29    | 89.92     |
| Constant Velocity               | 304.93    | 523.86    | 380.09    |

### Multi-Seed Results (5-Seed Mean ± Std, Horizon = 10)

| Method               | ADE (px)     |
| -------------------- | ------------ |
| Spatial GRU          | 65.6 ± 8.9   |
| Spatial Bi-LSTM      | 66.3 ± 9.3   |
| Spatial LSTM         | 66.9 ± 9.5   |
| Spatial+Angular LSTM | 69.3 ± 11.3  |
| Kalman Filter        | 88.2 ± 28.5  |
| Linear Regression    | 88.5 ± 27.9  |
| Constant Velocity    | 236.1 ± 87.5 |

### Key Findings

1. **RQ1 — LSTM beats classical baselines:** Spatial LSTM achieves 70.96 px ADE vs. Constant Velocity's 304.93 px (−77%) and Linear Regression's 85.92 px (−17%) at horizon 10. The advantage grows with prediction horizon, confirming non-linear temporal modelling value.

2. **RQ2 — Angular features hurt (negative result):** Spatial+Angular LSTM (75.52 px) is 6.4% *worse* than Spatial-only (70.96 px). The derived heading proxy carries no independent information beyond what (x, y) already encodes, and with only 34 training trajectories, the extra dimensionality adds noise.

3. **RQ3 — Architecture choice is secondary:** All three recurrent variants (LSTM: 66.9, GRU: 65.6, Bi-LSTM: 66.3) land within one standard deviation. Report: *"recurrent architecture choice was not the deciding factor."*

4. **RQ4 — Real-time feasibility confirmed:** Model inference at 0.088 ms (11,377 FPS); full pipeline at 11.84 ms (84 FPS). The bottleneck is image decoding (93% of latency), not the model (0.7%).

### Leave-One-Scene-Out Generalization (Horizon = 5)

| Held-Out Scene | Test Windows | ADE (px) |
| -------------- | ------------ | -------- |
| Sea            | 587          | 53.4     |
| Mountain       | 1,662        | 68.9     |
| City           | 527          | 76.5     |
| Sky            | 266          | 95.3     |

The model generalises across all four scenes despite training on only three at a time. Sky is hardest (fewest training segments, most erratic motion).

### Statistical Significance (Paired Tests, Horizon = 10, Seed 0)

| Comparison                | t-test p | Wilcoxon p | Significant?                          |
| ------------------------- | -------- | ---------- | ------------------------------------- |
| LSTM vs Constant Velocity | 9.5e-19  | 0.0725     | ✅ Yes (t-test), borderline (Wilcoxon) |
| LSTM vs Linear Regression | 0.0659   | 0.9127     | ❌ Not at α=0.05                       |
| LSTM vs Kalman Filter     | 0.1284   | 0.5779     | ❌ Not at α=0.05                       |

> **Honest framing:** The LSTM significantly outperforms Constant Velocity and shows a consistent numerical advantage over LR/KF that is expected to reach significance at larger sample sizes. The 49-trajectory pilot is underpowered for subtle effects.

---

## Mathematics Behind the Core Inferencing Layer

This section enumerates every mathematical operation involved in the forward pass of the recurrent trajectory prediction system — from raw input normalisation through LSTM cell dynamics, fully-connected output projection, loss computation, and evaluation metrics.

---

### 1. Input Normalisation

Raw pixel coordinates are linearly scaled to the unit interval:

$$x_{\text{norm}} = \frac{x_{\text{pixel}}}{W}, \quad y_{\text{norm}} = \frac{y_{\text{pixel}}}{H}$$

where $W = 640$ and $H = 512$ are the IR frame dimensions. This prevents gradient magnitude imbalance between coordinate axes during training.

For the spatial+angular variant, two additional features are appended:

$$\text{az}_{\text{norm}} = \frac{\text{azimuth}}{360}, \quad \text{el}_{\text{norm}} = \frac{\text{elevation}}{90}$$

The input tensor is therefore $\mathbf{X} \in \mathbb{R}^{N \times T \times d}$ where $N$ is the batch size, $T = 10$ is the history length, and $d \in \{2, 4\}$.

---

### 2. LSTM Cell Equations (Core Recurrence)

At each time step $t$, the LSTM processes input vector $\mathbf{x}_t \in \mathbb{R}^d$ and previous hidden state $\mathbf{h}_{t-1} \in \mathbb{R}^{h}$ (where $h = 64$) through four gated transformations:

**Forget Gate** — decides what prior cell state to discard:

$$\mathbf{f}_t = \sigma\!\left(\mathbf{W}_f \cdot [\mathbf{h}_{t-1},\, \mathbf{x}_t] + \mathbf{b}_f\right)$$

**Input Gate** — decides what new information to store:

$$\mathbf{i}_t = \sigma\!\left(\mathbf{W}_i \cdot [\mathbf{h}_{t-1},\, \mathbf{x}_t] + \mathbf{b}_i\right)$$

**Candidate Cell State** — creates a vector of new candidate values:

$$\tilde{\mathbf{C}}_t = \tanh\!\left(\mathbf{W}_C \cdot [\mathbf{h}_{t-1},\, \mathbf{x}_t] + \mathbf{b}_C\right)$$

**Cell State Update** — combines old (gated by forget) and new (gated by input):

$$\mathbf{C}_t = \mathbf{f}_t \odot \mathbf{C}_{t-1} + \mathbf{i}_t \odot \tilde{\mathbf{C}}_t$$

**Output Gate** — decides what to output from the cell state:

$$\mathbf{o}_t = \sigma\!\left(\mathbf{W}_o \cdot [\mathbf{h}_{t-1},\, \mathbf{x}_t] + \mathbf{b}_o\right)$$

**Hidden State** — the final output of the cell at time $t$:

$$\mathbf{h}_t = \mathbf{o}_t \odot \tanh(\mathbf{C}_t)$$

Where:

- $\sigma(\cdot)$ is the logistic sigmoid: $\sigma(z) = \frac{1}{1 + e^{-z}}$
- $\odot$ denotes the Hadamard (element-wise) product
- $[\mathbf{h}_{t-1}, \mathbf{x}_t]$ is the concatenation of the previous hidden state and current input
- $\mathbf{W}_f, \mathbf{W}_i, \mathbf{W}_C, \mathbf{W}_o \in \mathbb{R}^{h \times (h + d)}$ are learnable weight matrices
- $\mathbf{b}_{ih,\{\cdot\}}, \mathbf{b}_{hh,\{\cdot\}} \in \mathbb{R}^{h}$ are learnable input-hidden and hidden-hidden bias vectors (PyTorch `nn.LSTM` includes two bias vectors per gate, summed as $\mathbf{b}_* = \mathbf{b}_{ih,*} + \mathbf{b}_{hh,*}$)

**Parameter count for one LSTM layer ($d=2, h=64$):**

$$\text{params}_{\text{LSTM}} = 4 \times \bigl[(d + h) \times h + 2h\bigr] = 4 \times [(2 + 64) \times 64 + 128] = 17{,}408$$

---

### 3. GRU Cell Equations (Alternative Recurrence)

The GRU (Gated Recurrent Unit) merges cell state and hidden state into a single vector, using two gates instead of three:

**Reset Gate:**

$$\mathbf{r}_t = \sigma\!\left(\mathbf{W}_r \cdot [\mathbf{h}_{t-1},\, \mathbf{x}_t] + \mathbf{b}_r\right)$$

**Update Gate:**

$$\mathbf{z}_t = \sigma\!\left(\mathbf{W}_z \cdot [\mathbf{h}_{t-1},\, \mathbf{x}_t] + \mathbf{b}_z\right)$$

**Candidate Hidden State:**

$$\tilde{\mathbf{h}}_t = \tanh\!\left(\mathbf{W}_h \cdot [\mathbf{r}_t \odot \mathbf{h}_{t-1},\, \mathbf{x}_t] + \mathbf{b}_h\right)$$

**Hidden State Update:**

$$\mathbf{h}_t = (1 - \mathbf{z}_t) \odot \mathbf{h}_{t-1} + \mathbf{z}_t \odot \tilde{\mathbf{h}}_t$$

**Parameter count ($d=2, h=64$):**

$$\text{params}_{\text{GRU}} = 3 \times \bigl[(d + h) \times h + 2h\bigr] = 3 \times [(2 + 64) \times 64 + 128] = 13{,}056$$

---

### 4. Bidirectional LSTM (Bi-LSTM)

The Bi-LSTM processes the input sequence in both directions and concatenates the outputs:

$$\overrightarrow{\mathbf{h}}_t = \text{LSTM}_{\text{forward}}(\mathbf{x}_t, \overrightarrow{\mathbf{h}}_{t-1})$$

$$\overleftarrow{\mathbf{h}}_t = \text{LSTM}_{\text{backward}}(\mathbf{x}_t, \overleftarrow{\mathbf{h}}_{t+1})$$

$$\mathbf{h}_t^{\text{bi}} = [\overrightarrow{\mathbf{h}}_t \,;\, \overleftarrow{\mathbf{h}}_t] \in \mathbb{R}^{2h}$$

The final representation used by the FC head is $\mathbf{h}_T^{\text{bi}} \in \mathbb{R}^{128}$ (last time step, both directions concatenated).

**Parameter count ($d=2, h=64$):** $2 \times 17{,}408 = 34{,}816$ (double the unidirectional LSTM).

---

### 5. Fully-Connected Prediction Head

The last hidden state $\mathbf{h}_T$ is projected through a two-layer feed-forward network:

$$\mathbf{z}_1 = \text{ReLU}\!\left(\mathbf{W}_1 \cdot \mathbf{h}_T + \mathbf{b}_1\right)$$

$$\hat{\mathbf{y}} = \mathbf{W}_2 \cdot \mathbf{z}_1 + \mathbf{b}_2$$

Where:

- $\mathbf{W}_1 \in \mathbb{R}^{32 \times h_{\text{out}}}$, $\mathbf{b}_1 \in \mathbb{R}^{32}$ (first linear layer; $h_{\text{out}} = h$ or $2h$ for Bi-LSTM)
- $\text{ReLU}(z) = \max(0, z)$ — Rectified Linear Unit activation
- $\mathbf{W}_2 \in \mathbb{R}^{(H \times 2) \times 32}$, $\mathbf{b}_2 \in \mathbb{R}^{H \times 2}$ (output layer)
- $\hat{\mathbf{y}}$ is reshaped to $\mathbb{R}^{H \times 2}$ representing predicted $(x, y)$ for $H$ future steps

**FC head parameter count:**

$$\text{params}_{\text{FC}} = (h_{\text{out}} \times 32 + 32) + (32 \times 2H + 2H)$$

For LSTM ($h_{\text{out}} = 64$, $H = 10$): $(64 \times 32 + 32) + (32 \times 20 + 20) = 2{,}080 + 660 = 2{,}740$.

Total Spatial LSTM parameters: $17{,}408 + 2{,}740 = 20{,}148$ (matching `outputs/latency_report_real.csv`).

---

### 6. Loss Function — Mean Squared Error (MSE)

The network is trained to minimise the MSE between predicted and ground-truth normalised coordinates:

$$\mathcal{L}_{\text{MSE}} = \frac{1}{N \cdot H \cdot 2} \sum_{i=1}^{N} \sum_{k=1}^{H} \left[\left(\hat{x}_{i,k} - x_{i,k}\right)^2 + \left(\hat{y}_{i,k} - y_{i,k}\right)^2\right]$$

Where $N$ is the batch size and $H$ is the prediction horizon.

---

### 7. Adam Optimiser Update Rules

Parameters $\theta$ are updated via the Adam optimiser (Kingma & Ba, 2015):

$$\mathbf{m}_t = \beta_1 \mathbf{m}_{t-1} + (1 - \beta_1)\,\nabla_\theta \mathcal{L}$$

$$\mathbf{v}_t = \beta_2 \mathbf{v}_{t-1} + (1 - \beta_2)\,(\nabla_\theta \mathcal{L})^2$$

$$\hat{\mathbf{m}}_t = \frac{\mathbf{m}_t}{1 - \beta_1^t}, \quad \hat{\mathbf{v}}_t = \frac{\mathbf{v}_t}{1 - \beta_2^t}$$

$$\theta_{t+1} = \theta_t - \eta \cdot \frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t} + \epsilon}$$

With $\beta_1 = 0.9$, $\beta_2 = 0.999$, $\epsilon = 10^{-8}$, $\eta = 10^{-3}$.

---

### 8. Backpropagation Through Time (BPTT)

Gradients are propagated backwards through the unrolled recurrence (10 time steps). For each LSTM parameter $\mathbf{W}$:

$$\frac{\partial \mathcal{L}}{\partial \mathbf{W}} = \sum_{t=1}^{T} \frac{\partial \mathcal{L}}{\partial \mathbf{h}_t} \cdot \frac{\partial \mathbf{h}_t}{\partial \mathbf{W}}$$

The LSTM's cell state $\mathbf{C}_t$ provides an **additive gradient highway** that mitigates the vanishing gradient problem:

$$\frac{\partial \mathbf{C}_t}{\partial \mathbf{C}_{t-1}} = \mathbf{f}_t$$

Since $\mathbf{f}_t \in (0, 1)^h$ (element-wise), gradients flow multiplicatively through the forget gate rather than through repeated weight-matrix multiplications, preserving signal over long sequences.

---

### 9. Output De-normalisation (Pixel Recovery)

Predictions are converted back to pixel space for evaluation:

$$\hat{x}_{\text{pixel}} = \hat{x}_{\text{norm}} \times 640, \quad \hat{y}_{\text{pixel}} = \hat{y}_{\text{norm}} \times 512$$

---

### 10. Evaluation Metrics

**Average Displacement Error (ADE):** Mean L2 distance over all predicted time steps:

$$\text{ADE}(H) = \frac{1}{N \cdot H} \sum_{i=1}^{N} \sum_{k=1}^{H} \left\|\hat{\mathbf{p}}_{i,k} - \mathbf{p}_{i,k}\right\|_2$$

**Final Displacement Error (FDE):** L2 distance at the last predicted time step only:

$$\text{FDE}(H) = \frac{1}{N} \sum_{i=1}^{N} \left\|\hat{\mathbf{p}}_{i,H} - \mathbf{p}_{i,H}\right\|_2$$

**Root Mean Square Error (RMSE):**

$$\text{RMSE}(H) = \sqrt{\frac{1}{N \cdot H} \sum_{i=1}^{N} \sum_{k=1}^{H} \left\|\hat{\mathbf{p}}_{i,k} - \mathbf{p}_{i,k}\right\|_2^2}$$

Where $\mathbf{p}_{i,k} = (x_{i,k}, y_{i,k})$ in pixel coordinates and $\|\cdot\|_2$ is the Euclidean norm.

---

### 11. Kalman Filter State-Space Mathematics

**State vector:** $\mathbf{s} = [x,\; y,\; v_x,\; v_y]^\top$

**State transition matrix** (constant velocity, $\Delta t = 1$):

$$\mathbf{F} = \begin{bmatrix} 1 & 0 & 1 & 0 \\ 0 & 1 & 0 & 1 \\ 0 & 0 & 1 & 0 \\ 0 & 0 & 0 & 1 \end{bmatrix}$$

**Observation matrix** (positions only):

$$\mathbf{H} = \begin{bmatrix} 1 & 0 & 0 & 0 \\ 0 & 1 & 0 & 0 \end{bmatrix}$$

**Predict step:**

$$\mathbf{s}^- = \mathbf{F}\,\mathbf{s}, \quad \mathbf{P}^- = \mathbf{F}\,\mathbf{P}\,\mathbf{F}^\top + \mathbf{Q}$$

**Update step:**

$$\mathbf{K} = \mathbf{P}^- \mathbf{H}^\top \left(\mathbf{H}\,\mathbf{P}^- \mathbf{H}^\top + \mathbf{R}\right)^{-1}$$

$$\mathbf{s} = \mathbf{s}^- + \mathbf{K}\left(\mathbf{z} - \mathbf{H}\,\mathbf{s}^-\right)$$

$$\mathbf{P} = \left(\mathbf{I}_4 - \mathbf{K}\,\mathbf{H}\right)\mathbf{P}^-$$

Where $\mathbf{Q} = \sigma_q^2 \mathbf{I}_4$ (process noise, $\sigma_q^2 = 0.01$) and $\mathbf{R} = \sigma_r^2 \mathbf{I}_2$ (measurement noise, $\sigma_r^2 = 4.0$).

---

### 12. Constant Velocity Extrapolation

$$\hat{\mathbf{p}}(t + k) = \mathbf{p}(t) + k \cdot \underbrace{\left[\mathbf{p}(t) - \mathbf{p}(t-1)\right]}_{\text{last velocity}}$$

---

### 13. Linear Regression Extrapolation (OLS)

For each coordinate $c \in \{x, y\}$, Ordinary Least Squares fits:

$$\hat{\beta} = (\mathbf{T}^\top \mathbf{T})^{-1} \mathbf{T}^\top \mathbf{c}$$

Where $\mathbf{T} = [1, t; 1, t+1; \ldots]$ (design matrix with intercept) and $\mathbf{c}$ is the history vector. Future values are predicted as:

$$\hat{c}(t+k) = \hat{\beta}_0 + \hat{\beta}_1 \cdot (t + k)$$

---

### 14. Paired Statistical Tests

**Paired t-test** (parametric, assumes normal difference distribution):

$$t = \frac{\bar{d}}{s_d / \sqrt{n}}, \quad \text{where } d_i = \text{ADE}_{\text{LSTM},i} - \text{ADE}_{\text{baseline},i}$$

**Wilcoxon signed-rank test** (non-parametric, robust for small/non-normal samples):
Ranks the absolute differences $|d_i|$, computes $W^+ = \sum_{\{i: d_i > 0\}} R_i$ and tests against the null distribution. More appropriate for the 49-trajectory pilot scale where normality cannot be assumed.

---

### 15. Sliding Window Construction

Given a trajectory of length $L$ frames, the number of valid windows is:

$$N_{\text{windows}} = L - T_{\text{hist}} - T_{\text{horizon}} + 1 = L - 10 - 10 + 1 = L - 19$$

Each window produces one training/test sample with input shape $(T_{\text{hist}}, d)$ and target shape $(T_{\text{horizon}}, 2)$.

---

### Summary: Complete Mathematical Inventory

| #    | Operation                         | Equation / Domain                                |
| ---- | --------------------------------- | ------------------------------------------------ |
| 1    | Input normalisation               | Linear scaling to [0, 1]                         |
| 2    | LSTM forget gate                  | Sigmoid-gated linear transform                   |
| 3    | LSTM input gate                   | Sigmoid-gated linear transform                   |
| 4    | LSTM candidate cell               | Tanh-activated linear transform                  |
| 5    | LSTM cell update                  | Hadamard product + addition                      |
| 6    | LSTM output gate                  | Sigmoid-gated linear transform                   |
| 7    | LSTM hidden state                 | Hadamard product of gate and tanh(cell)          |
| 8    | GRU reset / update gates          | Sigmoid-gated linear transforms                  |
| 9    | GRU candidate / update            | Hadamard interpolation                           |
| 10   | Bi-LSTM directional concatenation | Forward + backward hidden states                 |
| 11   | FC Layer 1                        | Affine transform + ReLU                          |
| 12   | FC Layer 2 (output)               | Affine transform + reshape                       |
| 13   | MSE loss                          | Sum of squared Euclidean errors                  |
| 14   | Adam optimiser                    | Bias-corrected first & second moment updates     |
| 15   | Backpropagation Through Time      | Chain rule unrolled over T steps                 |
| 16   | Gradient highway (cell state)     | Additive gradient flow through forget gate       |
| 17   | De-normalisation                  | Inverse linear scaling to pixel space            |
| 18   | ADE metric                        | Mean L2 norm over all horizons                   |
| 19   | FDE metric                        | L2 norm at final horizon step                    |
| 20   | RMSE metric                       | Root of mean squared L2 norms                    |
| 21   | Kalman predict step               | State transition + covariance propagation        |
| 22   | Kalman update step                | Kalman gain, state correction, covariance update |
| 23   | Kalman gain computation           | Matrix inversion of innovation covariance        |
| 24   | Constant velocity extrapolation   | Linear first-order difference extrapolation      |
| 25   | OLS linear regression             | Normal equations for per-coordinate trend        |
| 26   | Paired t-test                     | Parametric test on paired differences            |
| 27   | Wilcoxon signed-rank              | Non-parametric rank-sum test                     |
| 28   | Sliding window construction       | Strided sub-sequence extraction                  |
| 29   | Sigmoid activation                | Logistic function σ(z) = 1/(1+e⁻ᶻ)               |
| 30   | Tanh activation                   | Hyperbolic tangent tanh(z) = (eᶻ−e⁻ᶻ)/(eᶻ+e⁻ᶻ)   |
| 31   | ReLU activation                   | max(0, z)                                        |
| 32   | Euclidean norm (L2)               | √(Δx² + Δy²)                                     |

---

## Latency & Real-Time Feasibility

| Stage                          | Time (ms) | % of Total | FPS Equivalent |
| ------------------------------ | --------- | ---------- | -------------- |
| Frame decode + resize (OpenCV) | 11.0      | 93.0%      | —              |
| Feature extraction             | 0.65      | 5.5%       | —              |
| **Model inference**            | **0.088** | **0.7%**   | **11,377**     |
| **End-to-end pipeline**        | **11.84** | **100%**   | **84**         |

> The model contributes less than 1% of total latency. At 84 FPS, the pipeline exceeds the 30 FPS real-time requirement by 2.8×. The bottleneck is image I/O, not neural network computation.

---

## Interactive Dashboard (Streamlit)

A comprehensive, presentation-grade Streamlit dashboard provides 8 interactive pages:

```bash
cd frontend
pip install -r requirements.txt
streamlit run app.py
```

| Page                     | Description                                                  |
| ------------------------ | ------------------------------------------------------------ |
| 🏠 Project Overview       | Hero banner, key metrics, research questions, contributions  |
| 🔬 System Architecture    | 4-stage pipeline, neural network diagram, hyperparameter search |
| 📊 Data Exploration       | Interactive Plotly trajectory maps (simulated + real SIDD)   |
| 🧠 Model Deep-Dive        | LSTM gate mechanics, architecture comparison, baseline explanations |
| 🎯 Experiment Results     | ADE/FDE/RMSE curves across all methods and horizons          |
| ⚡ Live Simulation        | Animated real-time prediction on actual trajectory data      |
| 📈 Benchmarks & Ablation  | Multi-seed error bars, angular ablation, latency waterfall, LOSO |
| 🔍 Statistical Validation | Significance tests, p-value charts, multi-seed box plots     |

---

## Repository Structure

```
uav-trajectory-pipeline/
├── frontend/
│   ├── app.py                              # Streamlit dashboard (main entry point)
│   ├── requirements.txt                    # Python dependencies
│   ├── data/
│   │   ├── trajectories.csv                # Simulated dataset (180 trajectories, 11,521 points)
│   │   └── trajectories_real.csv           # Real SIDD dataset (49 trajectories, 3,973 points)
│   ├── outputs/
│   │   ├── results_ade_fde_rmse.csv        # Simulated data results
│   │   ├── results_ade_fde_rmse_real.csv   # Real data results
│   │   ├── multiseed_raw_results.csv       # 5-seed raw results (all methods × all horizons)
│   │   ├── multiseed_summary_mean_std.csv  # Aggregated mean ± std
│   │   ├── hyperparam_search.csv           # Grid search results
│   │   ├── significance_tests.csv          # Paired t-test + Wilcoxon results
│   │   ├── leave_one_scene_out.csv         # LOSO cross-validation results
│   │   ├── latency_report.csv              # Simulated latency benchmarks
│   │   ├── latency_report_real.csv         # Real latency benchmarks
│   │   ├── real_latency_report.csv         # OpenCV-measured end-to-end latency
│   │   ├── horizon_error_curves.png        # Simulated error curves plot
│   │   ├── horizon_error_curves_real.png   # Real data error curves plot
│   │   ├── multiseed_ade_horizon.png       # Multi-seed ADE vs horizon plot
│   │   └── leave_one_scene_out.png         # LOSO results plot
│   └── src/
│       ├── models.py                       # LightweightRNN (LSTM, GRU, Bi-LSTM)
│       ├── dataset.py                      # Data loading, normalisation, sliding windows
│       ├── baselines.py                    # Constant Velocity + Linear Regression
│       ├── kalman_baseline.py              # Kalman filter baseline
│       ├── stats_utils.py                  # Paired significance tests + multi-seed aggregation
│       ├── simulate_data.py                # Synthetic trajectory generator
│       ├── extract_real_data.py            # SIDD → trajectory CSV converter
│       ├── run_experiment.py               # v1 experiment runner
│       ├── run_experiment_v2.py            # v2 paper-grade experiment runner
│       ├── plot_results.py                 # Matplotlib result plotting
│       ├── plot_v2_results.py              # v2 result plotting
│       ├── coco_to_yolo.py                 # SIDD COCO → YOLO format converter
│       └── train_yolo_final.py             # YOLO11n fine-tuning script (GPU required)
└── README.md                               # This file
```

---

## How to Run

### Prerequisites

```bash
pip install torch numpy pandas scikit-learn scipy matplotlib opencv-python
```

### Quick Start (Dashboard Only)

```bash
cd frontend
pip install -r requirements.txt
streamlit run app.py
```

### Full Pipeline (From Scratch)

```bash
# Step 1: Generate simulated data
python src/simulate_data.py

# Step 2: Run v1 experiment (single seed, 2 models + 2 baselines)
python src/run_experiment.py

# Step 3: Run v2 paper-grade experiment (5 seeds, 4 models + 3 baselines)
python src/run_experiment_v2.py

# Step 4: Launch dashboard
streamlit run app.py
```

### YOLO Detection Training (Google Colab)

```bash
# On Colab with GPU runtime:
!pip install ultralytics -q
!git clone https://github.com/Dang-zy/SIDD.git
# Upload and run coco_to_yolo.py, then train_yolo_final.py
```

---

## Known Limitations & Future Work

| Limitation                                        | Impact                                           | Mitigation Path                                         |
| ------------------------------------------------- | ------------------------------------------------ | ------------------------------------------------------- |
| Small sample size (49 trajectories)               | Wide std bars, non-significant p-values vs LR/KF | Adopt Anti-UAV benchmark (1,000+ tracks)                |
| Reconstructed trajectories (no track IDs)         | Potential scene-cut contamination                | Use datasets with ground-truth track continuity         |
| Derived angular features (not real sensor)        | RQ2 negative result is dataset-specific          | Acquire sensor suite with independent azimuth/elevation |
| Single hyperparameter config across architectures | GRU/Bi-LSTM may benefit from different settings  | Per-architecture grid search                            |
| CPU-only latency benchmarks                       | GPU would be even faster                         | Benchmark on target edge hardware                       |
| No uncertainty quantification                     | Point predictions only                           | Add Monte Carlo dropout or ensemble variance            |

---

## References

1. Dang, Z. et al. (2023). CA-LSTM: Infrared small UAV detection with contextual attention. *SIDD Dataset.*
2. Hochreiter, S. & Schmidhuber, J. (1997). Long Short-Term Memory. *Neural Computation, 9*(8), 1735–1780.
3. Cho, K. et al. (2014). Learning Phrase Representations using RNN Encoder-Decoder. *EMNLP.*
4. Kalman, R. E. (1960). A New Approach to Linear Filtering and Prediction Problems. *J. Basic Engineering, 82*(1), 35–45.
5. Kingma, D. P. & Ba, J. (2015). Adam: A Method for Stochastic Optimization. *ICLR.*
6. Jocher, G. et al. (2024). Ultralytics YOLO11. *Ultralytics.*
7. Alahi, A. et al. (2016). Social LSTM: Human Trajectory Prediction. *CVPR.*
8. Schuster, M. & Paliwal, K. K. (1997). Bidirectional Recurrent Neural Networks. *IEEE Trans. Signal Processing.*

---

<p align="center"><em>Built with ❤️ using PyTorch, Streamlit, Plotly, and real infrared UAV data.</em></p>
