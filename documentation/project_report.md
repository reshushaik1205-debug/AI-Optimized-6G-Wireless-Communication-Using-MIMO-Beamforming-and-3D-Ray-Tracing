# Final-Year ECE Project Report

**Title:** AI-Optimized 6G Wireless Communication Using MIMO, Beamforming and 3D Ray Tracing

> [!NOTE]
> **Academic Disclaimer:** All experimental data and metrics reported below are generated from deterministic/stochastic Python physical-layer simulations (simplified Geometrical Optics, Rayleigh/Rician channel models, and analytical atmospheric trends). This work is an academic simulation testbed and does **not** claim commercial 6G hardware deployment or full-wave electromagnetic validation.

---

## 1. Abstract
Next-generation 6G wireless networks targeting millimeter-wave (mmWave) and sub-terahertz (sub-THz) bands promise multi-gigabit throughput over ultra-wide bandwidths, yet suffer from severe free-space path loss, molecular atmospheric absorption, and blockage sensitivity. This project presents an end-to-end, physics-grounded Python simulation platform and 13-page interactive Streamlit dashboard integrating: (1) a configurable 6G RF link engine, (2) $1\times 1$ to $16\times 16$ Massive MIMO spatial multiplexing and Alamouti/MRC diversity, (3) ULA/UPA Conventional, Phase-Shift, MRT, Zero-Forcing, and MMSE beamforming, (4) a deterministic 3D urban wireless environment and image-method ray tracer with TE/TM Fresnel reflections, and (5) simulation-trained AI optimizers (Random Forest, Gradient Boosting, and MLP Neural Network) verified through the ground-truth physics simulator.

---

## 2. Introduction & Problem Statement
- **Introduction:** Transitioning toward 6G (28–300 GHz) unlocks GHz-scale bandwidths, enabling multi-Gbps links when paired with Massive MIMO arrays and adaptive directional beamforming.
- **Problem Statement:** High-frequency signals experience rapid distance-dependent attenuation and sharp Line-of-Sight (LoS) blockage. Conventional exhaustive codebook search incurs high beam-training latency, while fixed power allocation wastes energy or fails to meet target rates under NLoS multipath fading.
- **Objectives:** Build a modular, reproducible, zero-mock simulation pipeline that couples 3D ray tracing with MIMO/beamforming and benchmarks AI-predicted beam steering and power allocation against conventional and numerical baselines.

---

## 3. Literature Review Outline
1. **Sub-THz & mmWave Propagation:** Friis spreading loss, oxygen/water-vapor absorption bands (ITU-R P.676), and 3GPP TR 38.901 spatial channel modeling principles.
2. **Massive MIMO & Linear Detection:** Spatial multiplexing capacity via log-determinant theory ($\log_2\det(\mathbf{I} + \frac{\text{SNR}}{N_t}\mathbf{H}\mathbf{H}^H)$), Zero-Forcing vs. MMSE trade-offs, and Alamouti space-time block coding.
3. **Array Beamforming:** ULA/UPA steering manifolds, phased-array beamsteering, MRT, and interference-nulling ZF/MMSE precoding.
4. **Deterministic 3D Ray Tracing:** Geometrical Optics (GO) image-source reflection tracing, slab ray-AABB intersection, and Fresnel TE/TM interface coefficients.
5. **AI-Assisted Wireless Optimization:** Supervised/surrogate regression models predicting beam direction and power control directly from environment and CSI features to replace costly online numerical search.

---

## 4. System Architecture & Workflow

```mermaid
flowchart LR
    UI["13-Page Streamlit Dashboard"] --> CFG["Pydantic Config & 3D Scene"]
    CFG --> RT["Module 4: 3D Ray Tracer (LoS + 1st/2nd-Bounce)"]
    RT -->|"Rays, Delays, AoD/AoA, Fresnel Loss"| MIMO["Module 2 & 3: MIMO Channel H_RT & Beamforming W"]
    MIMO -->|"11 Physical Features + Optimal Grid Labels"| AI["Module 5: RF / GB / MLP AI Optimizer"]
    AI -->|"Predicted Angle & Power (Physics-Verified)"| RES["Results, CSV/JSON & Statistical Plots"]
```

---

## 5. Methodology & Mathematical Models

1. **6G Link Budget & Shannon Capacity:**
   $$\text{FSPL}_{\text{dB}} = 20\log_{10}\left(\frac{4\pi d f_c}{c}\right), \qquad N = k_B T B \cdot 10^{NF/10}, \qquad C = B\log_2(1 + \text{SNR}_{\text{linear}})$$
2. **MIMO Transmission & Capacity:**
   $$\mathbf{y} = \mathbf{H}\mathbf{x} + \mathbf{n}, \qquad C_{\text{MIMO}} = B \log_2 \det\!\left(\mathbf{I}_{N_r} + \frac{\text{SNR}}{N_t}\mathbf{H}\mathbf{H}^H\right)$$
3. **Integrated MIMO + Beamforming:**
   $$\mathbf{y} = \mathbf{H}\mathbf{W}\mathbf{s} + \mathbf{n}, \qquad \|\mathbf{W}\|_F = 1$$
4. **3D Ray-Traced Multipath MIMO Channel:**
   $$\mathbf{H}_{\text{RT}} = \sqrt{N_t N_r} \sum_{\ell=1}^{L} h_\ell \, \mathbf{a}_r(\theta_\ell^{\text{AoA}}, \phi_\ell^{\text{AoA}}) \, \mathbf{a}_t^H(\theta_\ell^{\text{AoD}}, \phi_\ell^{\text{AoD}})$$
5. **Fresnel Reflection (TE/TM):**
   $$\tilde{\varepsilon}_r = \varepsilon_r - j\frac{17.975\,\sigma}{f_{\text{GHz}}}, \qquad \Gamma_{\text{TE}} = \frac{\cos\theta_i - \sqrt{\tilde{\varepsilon}_r - \sin^2\theta_i}}{\cos\theta_i + \sqrt{\tilde{\varepsilon}_r - \sin^2\theta_i}}$$

---

## 6. Implementation Details
- **Phase 1 (`backend/wireless/channel_model.py`, `system_6g.py`, `experiments.py`):** Vectorized 6G link engine, QPSK AWGN verification, and 35-run baseline experiment suite.
- **Phase 2 (`backend/wireless/mimo_channel.py`, `mimo_system.py`, `beamforming.py`, `mimo_beamforming.py`):** SISO to 16×16 MIMO, ZF/MMSE/Alamouti/MRC, ULA/UPA beamforming, and `y = HWs + n` integration.
- **Phase 3 (`backend/ray_tracing/environment_3d.py`, `ray_tracer.py`, `ray_mimo_integration.py`):** 3D city/material geometry, Order 0–2 image reflections, Fresnel TE/TM, PDP/RMS delay spread, and 5-scenario comparisons.
- **Phase 4 (`backend/ai_models/dataset_generator.py`, `models.py`, `optimizer.py`, `research_analysis.py`):** 160-sample ray-traced MIMO dataset, leakage-free scaling, Random Forest / Gradient Boosting / MLP regressors, Differential Evolution baseline, and 6-stage statistical comparison.
- **Phase 5 (`frontend/app.py`, `frontend/dashboard/`, `tests/`):** 13-page Streamlit dashboard and 77 automated `pytest` checks.

---

## 7. Experimental Results (Verified Simulation Outputs)

### A. AI Model Benchmark (Held-Out Test Split, 160 Simulation Samples)

| Model Architecture | MAE | RMSE | $R^2$ Score | Angle MAE (°) | Power MAE (dBm) | Train Time (s) | Predict Time (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MLP Neural Network** | **2.473** | **5.556** | **0.668** | 4.632 | 1.855 | **0.057** | **0.027** |
| Gradient Boosting Regressor | 2.546 | 5.686 | 0.571 | **4.455** | **1.800** | 0.335 | 1.928 |
| Random Forest Regressor | 3.336 | 6.230 | 0.483 | 6.422 | 2.024 | 0.381 | 3.612 |

### B. Optimization Benchmark (`Urban Street Canyon`, $8 \times 4$ MIMO, 140 GHz, 1 GHz BW)

| Method | Beam Angle (°) | Tx Power (dBm / mW) | Spectral Efficiency (bps/Hz) | Throughput (Gbps) | SINR (dB) | Execution Time (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. Default Config | 0.00 | 23.00 / 199.5 | 1.882 | 1.882 | 7.72 | 0.0003 |
| 2. Conventional Beamforming | 4.40 | 23.00 / 199.5 | 1.955 | 1.955 | 8.23 | 0.0003 |
| 3. Numerical Optimizer (DE) | 3.79 | 32.98 / 1988.2 | 5.034 | 5.034 | 18.20 | 45.71 |
| **4. AI-Assisted Optimization (MLP)** | 6.55 | 33.00 / 1995.3 | **4.998** | **4.998** | **17.96** | **0.355** |

### C. 6-Stage Statistical Comparison (6 Independent LoS + NLoS Trials)

| Stage | Mean SNR (dB) | Mean SINR (dB) | Mean SE (bps/Hz) | Std SE | Mean Capacity (Gbps) | Mean Power (mW) | Exec Time (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. SISO *(+25 dBi link budget)* | 15.75 | 15.75 | 4.78 | 0.53 | 4.78 | 199.5 | 6.29 |
| 2. MIMO ($8\times 4$) | 15.75 | 15.75 | 19.45 | 2.73 | 19.45 | 199.5 | 9.34 |
| 3. MIMO + Conventional BF | 24.69 | 13.11 | 19.73 | 2.38 | 19.73 | 199.5 | 19.58 |
| 4. MIMO + Advanced BF (MMSE) | 18.06 | 6.06 | 14.13 | 2.58 | 14.13 | 199.5 | 16.94 |
| 5. MIMO + 3D Ray Tracing *(0 dBi isotropic + NLoS)* | 7.72 | 7.69 | 1.37 | 0.54 | 1.37 | 199.5 | 2.39 |
| **6. AI-Optimized (MIMO+BF+RT)** | 12.68 | 12.18 | **4.99** | 1.13 | **4.99** | 1995.3 | **0.77** |

---

## 8. Advantages, Limitations, Conclusion & Future Scope
- **Advantages:** Modular, unit-tested, 100% physics-verified pipeline; deterministic ray tracing scientifically validated against Friis FSPL and analytical Two-Ray models; AI optimization achieves ~129× faster inference than Differential Evolution (`0.355 ms` vs `45.71 ms`) with <1% rate gap.
- **Limitations:** Geometrical Optics models specular reflections only (no diffraction/diffuse scattering); simplified atmospheric absorption; idealized RF front-end linearity; Windows Application Control on this host blocks Cython `scikit-learn` `.pyd` binaries, mitigated by our pure-NumPy ML implementations.
- **Conclusion:** Integrating 3D ray-traced spatial channels with Massive MIMO, adaptive beamforming, and AI-based joint angle/power optimization provides substantial spectral-efficiency and inference-latency benefits in simulated 6G environments.
- **Future Scope:** Knife-edge UTD diffraction, Reconfigurable Intelligent Surfaces (RIS), wideband OFDM frequency-selective precoding, and hardware-in-the-loop SDR validation.

---

## 9. Verifiable Technical References
1. D. Tse and P. Viswanath, *Fundamentals of Wireless Communication*, Cambridge University Press, 2005.
2. C. A. Balanis, *Antenna Theory: Analysis and Design*, 4th ed., Wiley, 2016.
3. T. S. Rappaport, *Wireless Communications: Principles and Practice*, 2nd ed., Prentice Hall, 2002.
4. ITU-R Recommendation P.676, *Attenuation by atmospheric gases and related effects*, International Telecommunication Union.
5. 3GPP TR 38.901, *Study on channel model for frequencies from 0.5 to 100 GHz*, 3rd Generation Partnership Project.
6. S. M. Alamouti, "A simple transmit diversity technique for wireless communications," *IEEE Journal on Selected Areas in Communications*, vol. 16, no. 8, pp. 1451–1458, Oct. 1998.
