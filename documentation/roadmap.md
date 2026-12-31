# 15-Prompt Implementation Roadmap

This roadmap outlines the staged delivery plan across all 15 phases of the project. **Only Prompt 1 is executed now.**

| Prompt | Milestone | Key Deliverables |
| :---: | :--- | :--- |
| **1** | **Project Foundation & Architecture** *(Current)* | Workspace inspection, modular folder structure, `requirements.txt`, `README.md`, `architecture.md`, `roadmap.md` |
| **2** | **Configuration Schemas & Core Utilities** | `Pydantic` config models, physical constants, dB/linear unit converters, logging & validation helpers |
| **3** | **Module 1: 6G Wireless System Engine** | Sub-THz/mmWave path loss, atmospheric attenuation, thermal noise, SNR, link budget, QAM BER engine |
| **4** | **Module 2: Massive MIMO Channel & Capacity** | ULA/UPA steering vectors, complex $\mathbf{H}$ builder, SVD spatial multiplexing, water-filling power & capacity |
| **5** | **Module 3: Conventional & Adaptive Beamforming** | MRT/codebook steering, MVDR/MMSE/ZF adaptive weights, array factor, HPBW, SLL, SINR calculator |
| **6** | **Module 4A: 3D Geometry & Ray Tracing Engine** | 3D scene/obstacle builder, ray-box intersection, LoS check, 1st/2nd-order image reflection tracer |
| **7** | **Module 4B: Ray-Traced Multipath Channel Integration** | Fresnel reflection loss, PDP, RMS delay spread, coupling ray tracer paths into MIMO $\mathbf{H}$ |
| **8** | **Module 5A: Simulation Dataset Generator** | Parametric scenario sampler producing clean training/validation/test datasets in `datasets/` |
| **9** | **Module 5B: AI Beam & Power Optimizer** | PyTorch MLP/policy optimizer + `scikit-learn` baseline models, training pipeline, checkpointing |
| **10** | **End-to-End Simulation Orchestrator & Benchmarks** | Unified pipeline comparing Conventional vs. Adaptive vs. AI-Optimized configurations |
| **11** | **Visualization Engine** | Reusable Plotly & Matplotlib builders (3D ray scene, polar patterns, heatmaps, sweep curves) |
| **12** | **Streamlit Dashboard (Pages 1–4)** | App shell, sidebar preset manager, Home, 6G System Config, MIMO, and Beamforming pages |
| **13** | **Streamlit Dashboard (Pages 5–8)** | 3D Ray Tracing interactive view, AI Optimization studio, Performance Analysis, Results & Export |
| **14** | **Automated Test Suite & Scientific Validation** | Unit tests for physics/math invariants, integration tests for pipeline & AI inference via `pytest` |
| **15** | **Final Polish, Academic Report & Viva Prep** | Full verification run, clean `results/` benchmarks, user guide, and final-year ECE presentation summary |
