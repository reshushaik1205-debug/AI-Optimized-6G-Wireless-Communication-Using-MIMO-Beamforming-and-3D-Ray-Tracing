# Final-Year ECE Presentation Outline

**Project Title:** AI-Optimized 6G Wireless Communication Using MIMO, Beamforming and 3D Ray Tracing

| Slide | Section | Key Talking Points & Visuals |
| :---: | :--- | :--- |
| **1** | **Title Slide** | Project title, team/student details, department (ECE), academic disclaimer (simulation testbed) |
| **2** | **Motivation & Problem Statement** | Severe sub-THz/mmWave path loss, atmospheric absorption, blockage sensitivity, and high search overhead of conventional codebook beamforming |
| **3** | **Project Objectives** | 5-phase architecture: 6G RF Link Engine, Massive MIMO, Adaptive Beamforming, 3D Ray Tracing, AI Optimization |
| **4** | **System Architecture** | Layered block diagram showing `RayTracer3D -> MIMO (H_RT) -> Beamforming (W) -> AI Optimizer` feeding the 13-page Streamlit dashboard |
| **5** | **Module 1: 6G Link & Channel Model** | Friis FSPL, sub-THz atmospheric absorption curve (60 & 183 GHz peaks), thermal noise floor, Shannon capacity, QPSK AWGN verification |
| **6** | **Module 2: Massive MIMO System** | $\mathbf{y} = \mathbf{H}\mathbf{x} + \mathbf{n}$, Rayleigh vs. Rician ($K$-factor) vs. AWGN, ZF vs. MMSE detection, Alamouti STBC, `slogdet` capacity scaling ($1\times 1 \to 16\times 16$) |
| **7** | **Module 3 & Integration: Beamforming** | ULA/UPA steering vectors, Conventional, Phase-Shift, MRT, ZF, MMSE, polar/Cartesian patterns, $\mathbf{y} = \mathbf{H}\mathbf{W}\mathbf{s} + \mathbf{n}$ |
| **8** | **Module 4: 3D Environment & Ray Tracing** | Interactive 3D city/road obstacles, material library, image-method 0/1/2-bounce rays, Fresnel TE/TM reflection, PDP & RMS delay spread |
| **9** | **Scientific Validation of Ray Tracer** | Exact agreement of Order-0 LoS with Friis FSPL and Order-1 flat-ground rays with the analytical Two-Ray Ground-Reflection model |
| **10** | **Module 5: AI Dataset & Models** | Simulation-labeled dataset (11 physical features), leakage-free preprocessing, Random Forest vs. Gradient Boosting vs. MLP comparison |
| **11** | **AI Optimization & Statistical Benchmarks** | Constrained optimization vs. Differential Evolution and Conventional BF; 6-stage LoS/NLoS comparison with 95% CI |
| **12** | **Live Dashboard Demo Plan** | Walkthrough of 3D Ray Tracing view, Beamforming polar pattern, AI Optimization page, and exported CSV reports |
| **13** | **Limitations & Future Scope** | Specular-only GO vs. diffraction/RIS/real SDR hardware-in-the-loop testbeds; Conclusion & References |
