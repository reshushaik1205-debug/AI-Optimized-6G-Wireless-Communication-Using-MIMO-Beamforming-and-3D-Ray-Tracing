# AI-Optimized 6G Wireless Communication Using MIMO, Beamforming and 3D Ray Tracing

> **Final-Year ECE Academic Simulation & Research Project**  
> Complete 5-phase Python simulation platform and 13-page interactive Streamlit dashboard coupling 6G link budgets, $1\times 1$ to $16\times 16$ Massive MIMO, ULA/UPA beamforming, deterministic 3D ray tracing, and physics-verified AI optimization.

> [!NOTE]
> **Academic Scope & Disclaimer:** This project is a simulation- and research-oriented academic testbed built on standard wireless communication theory, deterministic 3D Geometrical Optics ray tracing, and machine learning optimization. It does **not** claim full-wave electromagnetic simulation or commercial real-world 6G hardware deployment.

---

## Implemented Phases & Capabilities

| Phase | Modules | Key Capabilities |
| :---: | :--- | :--- |
| **1** | `backend/wireless/channel_model.py`, `system_6g.py`, `backend/simulation/experiments.py` | Friis FSPL, sub-THz atmospheric absorption trend, thermal noise, Shannon capacity, QPSK AWGN link, 5-axis baseline experiments |
| **2** | `backend/wireless/mimo_channel.py`, `mimo_system.py`, `beamforming.py`, `mimo_beamforming.py` | SISO to $16\times 16$ Rayleigh/Rician/AWGN MIMO, ZF & MMSE detectors, Alamouti/MRC diversity, `slogdet` capacity, ULA/UPA Conventional/Phase-Shift/MRT/ZF/MMSE beamforming, integrated $\mathbf{y} = \mathbf{H}\mathbf{W}\mathbf{s} + \mathbf{n}$ |
| **3** | `backend/ray_tracing/environment_3d.py`, `ray_tracer.py`, `ray_mimo_integration.py` | Interactive 3D city/buildings/materials, LoS slab intersection, 0/1/2-bounce specular image ray tracing, TE/TM Fresnel reflections, PDP/RMS delay spread, coupled $\mathbf{H}_{\text{RT}}$ |
| **4** | `backend/ai_models/dataset_generator.py`, `models.py`, `optimizer.py`, `backend/simulation/research_analysis.py` | Simulation-driven dataset generator, leakage-free preprocessing, Random Forest / Gradient Boosting / MLP models, constrained AI optimizer + Differential Evolution baseline, 6-stage statistical study |
| **5** | `frontend/app.py`, `frontend/dashboard/`, `tests/`, `documentation/` | 13-page Streamlit application, 77 automated `pytest` tests, academic report, presentation outline, and viva Q&A |

---

## 13-Page Streamlit Dashboard

1. **Home Dashboard** — Architecture overview and live baseline RF metrics.
2. **System Configuration** — Active validated RF, noise, channel, and MIMO parameters.
3. **Baseline 6G Simulation** — Link budget and 6 interactive distance/frequency/SNR plots.
4. **MIMO Simulation** — Antenna presets ($1\times 1$ to $16\times 16$), channel heatmap, constellation, BER & capacity comparisons.
5. **Beamforming Simulation** — ULA/UPA polar & Cartesian patterns, steering, HPBW, SLL, and SINR comparisons.
6. **Integrated MIMO + Beamforming** — Combined $\mathbf{y} = \mathbf{H}\mathbf{W}\mathbf{s} + \mathbf{n}$ block diagram & 4-scenario fair comparison.
7. **3D Environment** — Interactive 3D scene editor (Tx/Rx coordinates, buildings, materials, LoS checker).
8. **3D Ray Tracing** — Order 0–2 3D ray paths, reflection points, PDP, and 5-scenario benchmark.
9. **AI Model Training** — Dataset generation, training/validation curves, and model RMSE/$R^2$ benchmark.
10. **AI Optimization** — Objective-driven beam & power prediction verified through the physics engine.
11. **Performance Analysis** — 6-stage multi-trial statistical analysis (mean, std, 95% CI, LoS vs. NLoS).
12. **Results and Reports** — Inspect and download saved CSV/JSON experiment & research reports.
13. **About the Project** — Scope, disclaimer, and academic summary.

---

## Installation & Execution Instructions

- **Required Python:** Python 3.11 or 3.12 (verified on Python 3.12.14).

1. **Create & activate virtual environment and install dependencies:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

2. **Run the complete automated test suite (`77` tests):**
   ```powershell
   python -m pytest -v
   ```

3. **Launch the 13-page Streamlit dashboard:**
   ```powershell
   python -m streamlit run frontend/app.py
   ```
   Dashboard URL: `http://localhost:8501`

   > [!TIP]
   > On Windows systems with **Application Control / Smart App Control** blocking unsigned `.venv\Scripts\*.exe` wrappers, run `pytest` and `streamlit` using your signed Python binary with `.venv\Lib\site-packages` on `PYTHONPATH`:
   > ```powershell
   > $env:PYTHONPATH = "$PWD\.venv\Lib\site-packages;$PWD"
   > & "C:\Users\LENOVO\AppData\Roaming\uv\python\cpython-3.12.14-windows-x86_64-none\python.exe" -m pytest -v
   > & "C:\Users\LENOVO\AppData\Roaming\uv\python\cpython-3.12.14-windows-x86_64-none\python.exe" -m streamlit run frontend/app.py
   > ```

---

## Academic Documentation

- [Complete Academic Project Report](documentation/project_report.md)
- [System Architecture & Mathematical Models](documentation/architecture.md)
- [15-Phase Implementation Roadmap](documentation/roadmap.md)
- [Final-Year ECE Presentation Outline](documentation/presentation_outline.md)
- [Viva Voce Questions & Answers](documentation/viva_qa.md)
