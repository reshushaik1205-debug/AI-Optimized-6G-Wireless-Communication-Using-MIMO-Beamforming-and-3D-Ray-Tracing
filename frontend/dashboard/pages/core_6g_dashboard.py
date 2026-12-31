"""Unified 13-page Streamlit router and Phase 1 / Home / Config / About views."""

from __future__ import annotations

import json
from datetime import datetime

import pandas as pd
import streamlit as st

from backend.simulation.config import WirelessSystemConfig
from backend.simulation.experiments import DEFAULT_EXPERIMENTS_DIR, run_baseline_experiments
from backend.simulation.runner import Core6GSimulationResult, run_core_6g_simulation
from backend.visualization.plots_6g import (
    plot_capacity_vs_snr,
    plot_frequency_vs_path_loss,
    plot_path_loss_vs_distance,
    plot_received_power_vs_distance,
    plot_snr_vs_distance,
    plot_spectral_efficiency_vs_snr,
)
from frontend.dashboard.components.sidebar_controls import DASHBOARD_PAGES, render_6g_sidebar
from frontend.dashboard.pages.ai_research_dashboard import (
    render_ai_optimization_page,
    render_ai_training_page,
    render_performance_analysis_page,
    render_results_and_reports_page,
)
from frontend.dashboard.pages.beamforming_dashboard import (
    render_beamforming_page,
    render_integrated_mimo_bf_page,
)
from frontend.dashboard.pages.mimo_dashboard import render_mimo_dashboard
from frontend.dashboard.pages.ray_tracing_dashboard import (
    render_3d_environment_page,
    render_ray_tracing_page,
)


@st.cache_data(show_spinner=False)
def _cached_simulation(config_json: str) -> Core6GSimulationResult:
    cfg = WirelessSystemConfig.model_validate_json(config_json)
    return run_core_6g_simulation(cfg)


def _render_home_dashboard(config: WirelessSystemConfig, res: Core6GSimulationResult) -> None:
    st.header("Home Dashboard")
    st.markdown(
        """
        Welcome to the **AI-Optimized 6G Wireless Communication** research simulator. Use the sidebar
        navigation to explore all five project phases—from baseline sub-THz link physics to Massive MIMO,
        adaptive beamforming, 3D geometric ray tracing, and AI parameter optimization.
        """
    )
    m = res.point_metrics
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Carrier Frequency", f"{m.carrier_frequency_ghz:.1f} GHz")
    c2.metric("Tx–Rx Distance", f"{m.distance_m:.1f} m")
    c3.metric("Baseline SNR", f"{m.snr_db:.2f} dB")
    c4.metric("Received Power", f"{m.received_power_dbm:.2f} dBm")
    c5.metric("SISO Capacity", f"{m.shannon_capacity_gbps:.3f} Gbps")

    st.subheader("System Architecture & Available Modules")
    arch_rows = [
        ("Phase 1", "Baseline 6G Simulation", "Friis FSPL, atmospheric loss, thermal noise, Shannon capacity, QPSK AWGN"),
        ("Phase 2", "MIMO Simulation", "SISO to 16×16 Rayleigh/Rician/AWGN, ZF/MMSE, Alamouti/MRC, slogdet capacity"),
        ("Phase 2", "Beamforming & Integrated MIMO+BF", "ULA/UPA arrays, Conventional, Phase-Shift, MRT, ZF, MMSE, y = HWs + n"),
        ("Phase 3", "3D Environment & 3D Ray Tracing", "Buildings, EM materials, LoS + 1st/2nd-order image reflections, Fresnel, PDP"),
        ("Phase 4", "AI Training & Optimization", "Simulation dataset, Random Forest / Gradient Boosting / MLP, DE benchmark"),
        ("Phase 5", "Performance Analysis & Reports", "6-stage statistical comparison (95% CI), LoS/NLoS breakdown, CSV exports"),
    ]
    st.dataframe(
        pd.DataFrame(arch_rows, columns=["Phase", "Module", "Capabilities"]),
        width="stretch",
        hide_index=True,
    )

    col_a, col_b = st.columns(2)
    with col_a:
        st.info(f"**Standardized Physics:** {res.assumptions['standardized_models']}")
    with col_b:
        st.warning(f"**Illustrative 6G Assumptions:** {res.assumptions['illustrative_assumptions']}")


def _render_system_configuration(config: WirelessSystemConfig) -> None:
    st.header("System Configuration")
    cfg_rows = [
        ("Carrier Frequency", f"{config.transmitter.carrier_frequency_ghz:.2f} GHz", "Operating RF carrier"),
        ("Transmit Power", f"{config.transmitter.tx_power_dbm:.2f} dBm", "RF power at Tx antenna"),
        ("Tx Antenna Gain", f"{config.transmitter.tx_antenna_gain_dbi:.2f} dBi", "Transmitter gain"),
        ("Rx Antenna Gain", f"{config.receiver.rx_antenna_gain_dbi:.2f} dBi", "Receiver gain"),
        ("Noise Figure", f"{config.receiver.noise_figure_db:.2f} dB", "Receiver noise figure"),
        ("Noise Temperature", f"{config.receiver.temperature_k:.1f} K", "Thermal reference temperature"),
        ("Bandwidth", f"{config.channel.bandwidth_mhz:.1f} MHz", "Channel bandwidth"),
        ("Distance", f"{config.channel.distance_m:.1f} m", "Tx–Rx link distance"),
        ("Path Loss Exponent (n)", f"{config.channel.path_loss_exponent:.2f}", "2.0 = free space"),
        ("Atmospheric Loss", str(config.channel.include_atmospheric_loss), "Sub-THz molecular absorption"),
        ("Default MIMO Array", f"{config.mimo.num_tx_antennas}×{config.mimo.num_rx_antennas}", "Default MIMO preset"),
        ("Random Seed", str(config.simulation.random_seed), "Reproducibility seed"),
    ]
    st.dataframe(
        pd.DataFrame(cfg_rows, columns=["Parameter", "Configured Value", "Description"]),
        width="stretch",
        hide_index=True,
    )


def _render_baseline_6g_simulation(config: WirelessSystemConfig, res: Core6GSimulationResult) -> None:
    st.header("Baseline 6G Simulation")
    m = res.point_metrics

    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("SNR", f"{m.snr_db:.2f} dB")
    col2.metric("Received Power", f"{m.received_power_dbm:.2f} dBm")
    col3.metric("FSPL / Total PL", f"{m.fspl_db:.2f} / {m.total_path_loss_db:.2f} dB")
    col4.metric("Shannon Capacity", f"{m.shannon_capacity_gbps:.3f} Gbps")
    col5.metric("Spectral Efficiency", f"{m.spectral_efficiency_bps_hz:.2f} bps/Hz")

    r1, r2 = st.columns(2)
    with r1:
        st.plotly_chart(plot_received_power_vs_distance(res.distance_sweep_df, m.distance_m, m.received_power_dbm), width="stretch")
    with r2:
        st.plotly_chart(plot_snr_vs_distance(res.distance_sweep_df, m.distance_m, m.snr_db), width="stretch")

    r3, r4 = st.columns(2)
    with r3:
        st.plotly_chart(plot_path_loss_vs_distance(res.distance_sweep_df, m.distance_m, m.fspl_db, m.total_path_loss_db), width="stretch")
    with r4:
        st.plotly_chart(plot_frequency_vs_path_loss(res.frequency_sweep_df, m.carrier_frequency_ghz, m.fspl_db, m.total_path_loss_db, m.distance_m), width="stretch")

    r5, r6 = st.columns(2)
    with r5:
        st.plotly_chart(plot_capacity_vs_snr(res.snr_capacity_df, m.snr_db, m.shannon_capacity_gbps, m.bandwidth_mhz), width="stretch")
    with r6:
        st.plotly_chart(plot_spectral_efficiency_vs_snr(res.snr_capacity_df, m.snr_db, m.spectral_efficiency_bps_hz), width="stretch")

    if st.button("Run & Save Baseline Experiments", key="baseline_exp_save_btn"):
        suite = run_baseline_experiments(config, output_dir=DEFAULT_EXPERIMENTS_DIR, base_seed=config.simulation.random_seed)
        st.success(f"Saved {len(suite.combined_summary)} baseline experiment rows to `{DEFAULT_EXPERIMENTS_DIR}`.")


def _render_about_project() -> None:
    st.header("About the Project")
    st.markdown(
        """
        ### AI-Optimized 6G Wireless Communication Using MIMO, Beamforming and 3D Ray Tracing

        **Academic Purpose:** Final-year Electronics & Communication Engineering (ECE) research and simulation project
        demonstrating how physical-layer propagation modeling (3D Ray Tracing), multi-antenna signal processing
        (Massive MIMO & Adaptive Beamforming), and machine learning (Random Forest, Gradient Boosting, MLP)
        work together in candidate 6G mmWave/sub-THz links.

        **Important Academic Disclaimer:**
        - All metrics and graphs are computed from mathematical models and deterministic/stochastic Python simulations.
        - Simplified geometrical optics and analytical atmospheric curves are used; this platform does **not** claim
          full-wave electromagnetic simulation or commercial real-world 6G hardware validation.
        """
    )
    st.markdown(f"**Total Dashboard Pages:** `{len(DASHBOARD_PAGES)}`")


def render_core_6g_page() -> None:
    """Main 13-page Streamlit application dispatcher."""
    st.title("AI-Optimized 6G Wireless Communication Using MIMO, Beamforming and 3D Ray Tracing")
    st.caption("Final-Year ECE Academic Research & Simulation Platform")

    try:
        default_cfg = WirelessSystemConfig.from_yaml()
    except Exception:
        default_cfg = WirelessSystemConfig()

    try:
        selected_page, config, run_clicked = render_6g_sidebar(default_cfg)
    except Exception as exc:
        st.error(f"Configuration Validation Error: {exc}")
        return

    status_placeholder = st.empty()
    try:
        if run_clicked:
            _cached_simulation.clear()
        result = _cached_simulation(json.dumps(config.model_dump(), sort_keys=True))
        st.session_state["last_run_time"] = datetime.now().strftime("%H:%M:%S")
    except Exception as exc:
        status_placeholder.error(f"Simulation Status: Error — {exc}")
        return

    m = result.point_metrics
    status_placeholder.success(
        f"System Ready ({st.session_state.get('last_run_time', '')}) | "
        f"f_c = {m.carrier_frequency_ghz:.1f} GHz | d = {m.distance_m:.1f} m | "
        f"B = {m.bandwidth_mhz:.0f} MHz | Baseline SNR = {m.snr_db:.2f} dB"
    )

    if selected_page == "Home Dashboard":
        _render_home_dashboard(config, result)
    elif selected_page == "System Configuration":
        _render_system_configuration(config)
    elif selected_page == "Baseline 6G Simulation":
        _render_baseline_6g_simulation(config, result)
    elif selected_page == "MIMO Simulation":
        render_mimo_dashboard(config)
    elif selected_page == "Beamforming Simulation":
        render_beamforming_page(config)
    elif selected_page == "Integrated MIMO + Beamforming":
        render_integrated_mimo_bf_page(config)
    elif selected_page == "3D Environment":
        render_3d_environment_page()
    elif selected_page == "3D Ray Tracing":
        render_ray_tracing_page(config)
    elif selected_page == "AI Model Training":
        render_ai_training_page(config)
    elif selected_page == "AI Optimization":
        render_ai_optimization_page(config)
    elif selected_page == "Performance Analysis":
        render_performance_analysis_page(config)
    elif selected_page == "Results and Reports":
        render_results_and_reports_page()
    elif selected_page == "About the Project":
        _render_about_project()
