# System Architecture & Mathematical Design

**Project:** AI-Optimized 6G Wireless Communication Using MIMO, Beamforming and 3D Ray Tracing  
**Phase:** 1 of 15 — Foundation and Architecture

---

## 1. Architectural Overview

The platform follows a strict **layered, decoupled architecture** separating physics/communication math, 3D ray tracing, AI optimization, orchestration, visualization, and the Streamlit UI:

```text
+-----------------------------------------------------------------------+
|                     Frontend: Streamlit Dashboard                      |
|   (8 Pages: Overview, 6G Config, MIMO, Beamforming, 3D Ray Tracing,   |
|    AI Optimization, Performance Analysis, Results & Comparison)       |
+-----------------------------------+-----------------------------------+
                                    | Typed Configs & Result Objects
                                    v
+-----------------------------------------------------------------------+
|               Backend Orchestrator (backend/simulation)               |
|  - Pydantic Config Schemas   - End-to-End Pipeline   - Scenario Batch |
+-------+---------------------------+---------------------------+-------+
        |                           |                           |
        v                           v                           v
+---------------+         +-------------------+         +---------------+
| 3D Ray Tracer | ------> | Wireless Modules  | <-----> | AI Optimizer  |
| (ray_tracing) |  Paths  | (wireless)        |  Params | (ai_models)   |
| - 3D Scene    |  (delay,| - Mod 1: 6G Link  |  (beam, | - Dataset Gen |
| - LoS & NLoS  |   AoA/  | - Mod 2: MIMO     |  power) | - Neural/ML   |
| - Path Loss   |   AoD)  | - Mod 3: Beamform |         | - Baselines   |
+-------+-------+         +---------+---------+         +-------+-------+
        |                           |                           |
        +---------------------------+---------------------------+
                                    | Actual Computed Data
                                    v
+-----------------------------------------------------------------------+
|          Visualization & Persistence (visualization, datasets, results)|
|   - Interactive 3D Plotly Scenes  - Polar Beam Plots  - CSV/NPZ/PNG   |
+-----------------------------------------------------------------------+
```

### Design Principles
- **Zero Fake Data:** Every metric, plot, and comparison table is computed directly from deterministic/stochastic physics and trained AI inference—no hardcoded or mocked performance curves.
- **Single Source of Truth for Configs:** All modules accept typed configuration objects (`Pydantic` dataclasses/models) so parameters flow cleanly from the UI or batch scripts into every solver.
- **Physics-First Integration:** The 3D ray tracer generates multipath geometry (path lengths, Angles of Departure $\text{AoD}$, Angles of Arrival $\text{AoA}$, reflection attenuation, and delays), which directly feeds the MIMO channel matrix $\mathbf{H}$ and beamforming algorithms.

---

## 2. Module Specifications

### Module 1: 6G Wireless Communication System (`backend/wireless/`)
- **Purpose:** Models fundamental physical-layer 6G link characteristics across mmWave (28–71 GHz) and sub-THz (100–300 GHz) bands.
- **Inputs:** Carrier frequency $f_c$, channel bandwidth $B$, transmit power $P_t$, Tx/Rx noise figure $NF$, temperature $T$, modulation order $M$-QAM, distance $d$, atmospheric humidity/gas attenuation parameters.
- **Core Equations:**
  - Free-Space Path Loss (FSPL): $\text{FSPL}(d, f_c) = 20\log_{10}\left(\frac{4\pi d f_c}{c}\right)$
  - Simplified ITU-inspired atmospheric absorption term: $L_{\text{atm}}(d, f_c) = \gamma(f_c) \cdot d$
  - Thermal Noise Power: $N_0 = k_B T B \cdot 10^{NF/10}$
  - Signal-to-Noise Ratio: $\text{SNR} = \frac{P_t G_t G_r}{L_{\text{total}} N_0}$
- **Outputs:** Path loss (dB), noise floor (dBm), received power $P_r$ (dBm), SNR (dB), spectral efficiency, and theoretical/simulated Bit Error Rate (BER).

### Module 2: MIMO System (`backend/wireless/`)
- **Purpose:** Models multi-antenna arrays (ULA / UPA), constructs multipath MIMO channel matrices $\mathbf{H} \in \mathbb{C}^{N_r \times N_t}$, and evaluates spatial multiplexing capacity.
- **Inputs:** Number of Tx antennas $N_t$, number of Rx antennas $N_r$, array geometry (ULA/UPA) and element spacing $d_{\text{elem}} = \lambda/2$, multipath components from ray tracing or statistical Rician/Saleh-Valenzuela fallback, total transmit power $P_t$.
- **Core Equations:**
  - Ray-traced MIMO Channel Matrix:
    $$\mathbf{H} = \sqrt{\frac{N_t N_r}{L}} \sum_{\ell=1}^{L} \alpha_\ell \, \mathbf{a}_r(\theta_\ell^r, \phi_\ell^r) \, \mathbf{a}_t^H(\theta_\ell^t, \phi_\ell^t)$$
  - Spatial Multiplexing via Singular Value Decomposition: $\mathbf{H} = \mathbf{U}\mathbf{\Sigma}\mathbf{V}^H$
  - Equal-Power & Water-Filling Channel Capacity:
    $$C = \sum_{i=1}^{\text{rank}(\mathbf{H})} B \log_2\left(1 + \frac{P_i \sigma_i^2}{\sigma_n^2}\right)$$
- **Outputs:** Complex channel matrix $\mathbf{H}$, singular value spectrum $\{\sigma_i\}$, effective rank, condition number, equal-power capacity, and water-filling capacity (bps/Hz and Gbps).

### Module 3: Beamforming (`backend/wireless/`)
- **Purpose:** Synthesizes and compares conventional phased-array steering against adaptive interference-suppressing beamforming.
- **Inputs:** Array steering vectors $\mathbf{a}(\theta, \phi)$, desired user angle $(\theta_0, \phi_0)$, interfering user/scatterer angles $\{(\theta_k, \phi_k)\}$, channel matrix $\mathbf{H}$, noise variance $\sigma_n^2$, codebook resolution.
- **Algorithms:**
  - **Conventional Beamforming:** Codebook/matched-filter steering $\mathbf{w}_{\text{conv}} = \frac{1}{\sqrt{N_t}}\mathbf{a}_t(\theta_0, \phi_0)$ and Maximum Ratio Transmission (MRT).
  - **Adaptive Beamforming:** Minimum Variance Distortionless Response (MVDR / Capon) and Regularized Zero-Forcing / MMSE precoding:
    $$\mathbf{w}_{\text{MMSE}} \propto \left(\mathbf{H}^H \mathbf{H} + \alpha \mathbf{I}\right)^{-1} \mathbf{h}_0^H$$
- **Outputs:** Beamforming weight vectors $\mathbf{w}$, 2D/3D array factor & radiation pattern $G(\theta, \phi)$, peak gain (dBi), Half-Power Beamwidth (HPBW), Side-Lobe Level (SLL), and Signal-to-Interference-plus-Noise Ratio (SINR).

### Module 4: 3D Ray Tracing Engine (`backend/ray_tracing/`)
- **Purpose:** Models a configurable 3D indoor/urban wireless environment, traces direct (LoS) and specular reflected (NLoS) rays, and calculates physical propagation characteristics.
- **Inputs:** 3D room/street bounding box $(X, Y, Z)$, obstacle/building/wall boxes with material permittivity/reflectivity $(\varepsilon_r, \rho)$, Tx position $(x_t, y_t, z_t)$, Rx position(s) $(x_r, y_r, z_r)$, max reflection order ($0, 1, 2$), carrier frequency $f_c$.
- **Algorithms:**
  - Ray-AABB (Axis-Aligned Bounding Box) slab intersection for LoS occlusion detection.
  - Image-source method + reflection validation (checking incidence segment and reflected segment are unobstructed) for 1st/2nd-order specular reflections.
  - Complex path gain $\alpha_\ell$ incorporating path length $d_\ell$, phase shift $e^{-j 2\pi f_c d_\ell / c}$, and Fresnel reflection coefficient $\Gamma(\theta_i, \varepsilon_r)$.
- **Outputs:** List of valid ray paths (waypoints, path length, delay $\tau_\ell$, AoD, AoA, path loss, RSS), Power Delay Profile (PDP), RMS delay spread, and 3D scene geometry for visualization.

### Module 5: AI Optimization (`backend/ai_models/`)
- **Purpose:** Replaces exhaustive codebook search and uniform power allocation with an AI optimizer that predicts near-optimal beam steering angles/weights and per-stream/per-user power allocation directly from environment and CSI features.
- **Inputs:** State features (Tx/Rx 3D coordinates, LoS availability, dominant ray AoD/AoA, channel singular values, interference angles, SNR budget).
- **Models & Workflow:**
  - **Dataset Generation:** Runs Modules 1–4 across randomized/grid Rx trajectories and obstacle layouts to create labeled optimization datasets stored in `datasets/`.
  - **AI Models:** PyTorch Multi-Layer Perceptron (MLP) / Residual Policy Network trained to maximize sum-rate / spectral efficiency subject to total power constraint $\sum P_i \le P_{\max}$, alongside a `scikit-learn` Random Forest / Gradient Boosting comparator.
  - **Baselines:** Exhaustive/coarse codebook search, conventional MRT without power control, and equal-power allocation.
- **Outputs:** Predicted beam angle corrections / precoding parameters, optimized power allocation vector $\mathbf{p}^*$, inference latency (ms), and quantitative gain over conventional baselines (SNR gain, capacity gain %, outage reduction).

---

## 3. Simulation Assumptions & Physical Boundaries

To maintain strict scientific honesty in an academic research context, the simulator enforces and documents these explicit assumptions:
1. **Narrowband / Flat-Fading vs. Subband Approximation:** Initial MIMO capacity assumes narrowband block-fading per subcarrier; wideband frequency-selective effects are represented via the ray-traced Power Delay Profile (PDP) and RMS delay spread.
2. **Specular Reflections Only:** The 3D ray tracer models LoS and specular planar reflections (up to configurable order, default 1–2); diffuse scattering and edge diffraction are approximated or omitted unless explicitly added.
3. **Ideal Channel Estimation Toggle:** Channel State Information (CSI) is assumed known at Tx/Rx by default, with optional Gaussian CSI estimation noise $\Delta\mathbf{H}$ for robustness sensitivity tests.
4. **Far-Field Planar Wavefront:** Array steering vectors assume far-field operation ($d > \frac{2D^2}{\lambda}$), with a warning flag surfaced if a user places Rx inside the radiative near-field at high sub-THz frequencies and large apertures.
5. **Atmospheric Absorption:** Simplified frequency-dependent attenuation curve (dB/km) calibrated for typical sea-level humidity, suitable for link-budget trends rather than site-specific meteorological forecasting.

---

## 4. Planned Streamlit Dashboard (`frontend/dashboard/`)

| Page # | Page Title | Primary Purpose |
| :--- | :--- | :--- |
| 1 | **Home / Project Overview** | Abstract, system block diagram, live status of datasets/models, quick-start presets |
| 2 | **6G System Configuration** | Carrier frequency, bandwidth, modulation, noise figure, interactive link budget & FSPL/atmospheric curves |
| 3 | **MIMO Simulation** | $N_t \times N_r$ array config, channel heatmap, singular value spectrum, SVD vs. water-filling capacity |
| 4 | **Beamforming Simulation** | Conventional vs. adaptive beamforming, polar/Cartesian radiation patterns, interferer nulling |
| 5 | **3D Ray Tracing Visualization** | Interactive 3D Plotly scene with Tx, Rx, obstacles, LoS/NLoS rays, PDP, and RSS spatial map |
| 6 | **AI Optimization** | Dataset generation trigger, model training/loading, live inference comparing AI vs. conventional beam/power |
| 7 | **Performance Analysis** | Parametric sweeps (SNR vs. Capacity, Frequency vs. Path Loss, Antennas vs. Spectral Efficiency, BER) |
| 8 | **Results and Comparison** | Consolidated benchmark tables, percentage gains, assumption summary, CSV/PNG export to `results/` |
