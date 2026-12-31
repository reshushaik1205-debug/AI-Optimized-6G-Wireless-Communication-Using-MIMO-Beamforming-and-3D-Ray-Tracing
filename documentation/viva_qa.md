# Viva Voce Questions and Answers (ECE Final-Year Review)

1. **Q: Why do candidate 6G sub-THz bands (e.g., 140 GHz) experience much higher path loss than sub-6 GHz 5G?**  
   **A:** By the Friis equation $\text{FSPL} = \left(\frac{4\pi d f_c}{c}\right)^2$, free-space spreading loss scales quadratically with carrier frequency $f_c$ (assuming fixed isotropic antenna effective aperture $\propto \lambda^2$). Additionally, molecular oxygen (around 60 and 118.75 GHz) and water vapor (around 183.3 GHz) introduce frequency-selective atmospheric absorption. High-gain directional beamforming arrays compensate for this aperture loss.

2. **Q: Why does our MIMO capacity formula use `np.linalg.slogdet` instead of `np.linalg.det`?**  
   **A:** For large antenna arrays (e.g., $16\times 16$) at high SNR, the product of eigenvalues in $\det(\mathbf{I} + \frac{\text{SNR}}{N_t}\mathbf{H}\mathbf{H}^H)$ can overflow IEEE-754 floating-point range or suffer numerical conditioning loss. `slogdet` directly computes $\ln\det(\cdot)$ cleanly and stably.

3. **Q: What is the key mathematical difference between Zero-Forcing (ZF) and MMSE MIMO detectors/beamformers?**  
   **A:** ZF completely inverts the channel ($\mathbf{H}^+$), nulling inter-stream or multi-user interference completely, but amplifies thermal noise when $\mathbf{H}$ is ill-conditioned (low singular values). MMSE adds the noise-to-signal regularization term $\frac{\sigma_n^2}{P_{\text{stream}}}\mathbf{I}$, balancing interference suppression against noise enhancement to achieve superior BER and SINR at low-to-moderate SNR.

4. **Q: How does Rician $K$-factor affect MIMO spatial multiplexing capacity?**  
   **A:** At high $K$-factor, the deterministic rank-1 Line-of-Sight component dominates $\mathbf{H}$, reducing the effective matrix rank and limiting spatial multiplexing gain compared to rich-scattering Rayleigh fading (though beamforming gain remains strong).

5. **Q: How does the 3D ray tracer calculate reflections and why do we sum complex gains instead of powers?**  
   **A:** The engine uses the 3D image-source method over the ground plane and vertical building facades, validates obstacle occlusion via ray-AABB slab intersection, and weights each bounce with complex TE/TM Fresnel reflection coefficients. Summing complex amplitudes $h_\ell = |h_\ell| e^{-j2\pi f_c \tau_\ell}$ captures phase-dependent constructive and destructive multipath interference (verified against the analytical Two-Ray Ground-Reflection model).

6. **Q: Why do we always verify AI-predicted beam angles and transmit power through the physics simulator?**  
   **A:** Regression models (Random Forest, Gradient Boosting, MLP) approximate the objective landscape and can produce slightly suboptimal or out-of-bounds predictions on unseen geometries. Clipping predictions to valid physical bounds and re-evaluating with the exact physics engine guarantees constraint satisfaction and prevents reporting unverified AI gains.

7. **Q: What are the main limitations of this simulation compared to a real commercial 6G testbed?**  
   **A:** It models specular reflections via Geometrical Optics without edge diffraction or diffuse scattering, assumes idealized RF front-ends (no phase noise or PA non-linearity), and evaluates simplified analytical atmospheric trends rather than full ITU-R P.676 line-by-line tables or SDR hardware measurements.
