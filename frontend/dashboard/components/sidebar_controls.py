"""Shared sidebar navigation (13 pages) and global RF/simulation parameter controls."""

from __future__ import annotations

import streamlit as st

from backend.simulation.config import (
    ChannelConfig,
    ReceiverConfig,
    SimulationRunConfig,
    TransmitterConfig,
    WirelessSystemConfig,
)

DASHBOARD_PAGES = [
    "Home Dashboard",
    "System Configuration",
    "Baseline 6G Simulation",
    "MIMO Simulation",
    "Beamforming Simulation",
    "Integrated MIMO + Beamforming",
    "3D Environment",
    "3D Ray Tracing",
    "AI Model Training",
    "AI Optimization",
    "Performance Analysis",
    "Results and Reports",
    "About the Project",
]


def render_6g_sidebar(
    default_config: WirelessSystemConfig,
) -> tuple[str, WirelessSystemConfig, bool]:
    """Render 13-page sidebar navigation and validated global simulation controls."""
    st.sidebar.title("6G Simulation Navigation")
    selected_page = st.sidebar.radio(
        "Select Page",
        options=DASHBOARD_PAGES,
        index=0,
        key="nav_page_radio",
    )

    st.sidebar.divider()
    st.sidebar.header("Global RF & Channel Parameters")

    carrier_freq_ghz = st.sidebar.slider(
        "Carrier Frequency (GHz)",
        min_value=1.0,
        max_value=300.0,
        value=float(default_config.transmitter.carrier_frequency_ghz),
        step=1.0,
        key="sb_freq_ghz",
    )
    tx_power_dbm = st.sidebar.slider(
        "Transmit Power (dBm)",
        min_value=-10.0,
        max_value=50.0,
        value=float(default_config.transmitter.tx_power_dbm),
        step=1.0,
        key="sb_tx_pwr",
    )
    tx_gain_dbi = st.sidebar.slider(
        "Tx Antenna Gain (dBi)",
        min_value=0.0,
        max_value=40.0,
        value=float(default_config.transmitter.tx_antenna_gain_dbi),
        step=0.5,
        key="sb_tx_gain",
    )
    rx_gain_dbi = st.sidebar.slider(
        "Rx Antenna Gain (dBi)",
        min_value=0.0,
        max_value=40.0,
        value=float(default_config.receiver.rx_antenna_gain_dbi),
        step=0.5,
        key="sb_rx_gain",
    )
    noise_figure_db = st.sidebar.slider(
        "Noise Figure (dB)",
        min_value=0.0,
        max_value=20.0,
        value=float(default_config.receiver.noise_figure_db),
        step=0.5,
        key="sb_nf",
    )
    bandwidth_mhz = st.sidebar.slider(
        "Bandwidth (MHz)",
        min_value=10.0,
        max_value=10000.0,
        value=float(default_config.channel.bandwidth_mhz),
        step=50.0,
        key="sb_bw",
    )
    distance_m = st.sidebar.slider(
        "Tx–Rx Distance (m)",
        min_value=1.0,
        max_value=500.0,
        value=float(default_config.channel.distance_m),
        step=1.0,
        key="sb_dist",
    )
    path_loss_exp = st.sidebar.slider(
        "Path Loss Exponent (n)",
        min_value=2.0,
        max_value=4.5,
        value=float(default_config.channel.path_loss_exponent),
        step=0.1,
        key="sb_ple",
    )
    include_atm = st.sidebar.checkbox(
        "Include Atmospheric Loss",
        value=bool(default_config.channel.include_atmospheric_loss),
        key="sb_atm",
    )

    with st.sidebar.expander("Advanced Settings", expanded=False):
        temperature_k = float(
            st.number_input("Noise Temperature (K)", 50.0, 500.0, float(default_config.receiver.temperature_k), 10.0, key="sb_temp")
        )
        max_dist_m = float(
            st.number_input("Max Sweep Distance (m)", 20.0, 2000.0, float(default_config.simulation.max_distance_m), 20.0, key="sb_maxd")
        )
        seed = int(
            st.number_input("Random Seed", 0, 100000, int(default_config.simulation.random_seed), 1, key="sb_seed")
        )

    c_run, c_rst = st.sidebar.columns(2)
    run_clicked = c_run.button("Run Simulation", type="primary", width="stretch", key="sb_run")
    if c_rst.button("Reset", width="stretch", key="sb_reset"):
        for k in list(st.session_state.keys()):
            if k.startswith("sb_") or k in ("env_3d", "ai_opt_report", "research_suite"):
                del st.session_state[k]
        st.rerun()

    config = WirelessSystemConfig(
        simulation=SimulationRunConfig(
            scenario_name=default_config.simulation.scenario_name,
            random_seed=seed,
            num_samples_sweep=default_config.simulation.num_samples_sweep,
            min_distance_m=1.0,
            max_distance_m=max(max_dist_m, float(distance_m) + 1.0),
            min_frequency_ghz=default_config.simulation.min_frequency_ghz,
            max_frequency_ghz=max(default_config.simulation.max_frequency_ghz, float(carrier_freq_ghz)),
            num_awgn_symbols=default_config.simulation.num_awgn_symbols,
        ),
        transmitter=TransmitterConfig(
            carrier_frequency_ghz=float(carrier_freq_ghz),
            tx_power_dbm=float(tx_power_dbm),
            tx_antenna_gain_dbi=float(tx_gain_dbi),
        ),
        receiver=ReceiverConfig(
            rx_antenna_gain_dbi=float(rx_gain_dbi),
            noise_figure_db=float(noise_figure_db),
            temperature_k=temperature_k,
        ),
        channel=ChannelConfig(
            bandwidth_mhz=float(bandwidth_mhz),
            distance_m=float(distance_m),
            path_loss_exponent=float(path_loss_exp),
            include_atmospheric_loss=bool(include_atm),
            snr_sweep_min_db=default_config.channel.snr_sweep_min_db,
            snr_sweep_max_db=default_config.channel.snr_sweep_max_db,
        ),
        mimo=default_config.mimo,
    )
    return selected_page, config, run_clicked
