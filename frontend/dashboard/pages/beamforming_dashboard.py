"""Streamlit pages for Beamforming Simulation and Integrated MIMO + Beamforming."""

from __future__ import annotations

import json

import streamlit as st

from backend.simulation.config import WirelessSystemConfig
from backend.visualization.plots_beamforming import (
    plot_beamforming_sinr_comparison,
    plot_cartesian_beam_pattern,
    plot_polar_beam_pattern,
)
from backend.visualization.plots_integrated_mimo_bf import (
    plot_integrated_ber_comparison,
    plot_integrated_block_diagram,
    plot_integrated_capacity_throughput,
    plot_integrated_snr_sinr,
)
from backend.visualization.plots_mimo import (
    plot_channel_matrix_heatmap,
    plot_mimo_antenna_diagram,
    plot_tx_rx_constellation,
)
from backend.wireless.beamforming import BeamformingEngine, BeamformingResult, VALID_BF_ALGORITHMS
from backend.wireless.mimo_beamforming import IntegratedMIMOBFEngine, IntegratedMIMOBFResult
from backend.wireless.system_6g import SixGWirelessEngine


@st.cache_data(show_spinner=False)
def _cached_beamforming(
    algo: str,
    n_ant: int,
    arr_type: str,
    d_lam: float,
    f_ghz: float,
    az: float,
    el: float,
    int_az1: float,
    int_az2: float,
    pt_dbm: float,
    pl_db: float,
    noise_dbm: float,
    phase_bits: int,
) -> BeamformingResult:
    return BeamformingEngine().evaluate_beamforming(
        algorithm=algo,
        num_antennas=n_ant,
        array_type=arr_type,
        spacing_wavelengths=d_lam,
        carrier_frequency_ghz=f_ghz,
        target_azimuth_deg=az,
        target_elevation_deg=el,
        interferer_azimuths_deg=(int_az1, int_az2),
        tx_power_dbm=pt_dbm,
        path_loss_db=pl_db,
        noise_power_dbm=noise_dbm,
        phase_bits=phase_bits,
    )


@st.cache_data(show_spinner=False)
def _cached_integrated_mimo_bf(
    config_json: str,
    nt: int,
    nr: int,
    ns: int,
    bf_algo: str,
    az: float,
    int_az1: float,
    int_az2: float,
    arr_type: str,
    d_lam: float,
) -> IntegratedMIMOBFResult:
    cfg = WirelessSystemConfig.model_validate_json(config_json)
    return IntegratedMIMOBFEngine().run_integrated_comparison(
        config=cfg,
        num_tx=nt,
        num_rx=nr,
        num_streams=ns,
        bf_algorithm=bf_algo,
        target_azimuth_deg=az,
        interferer_azimuths_deg=(int_az1, int_az2),
        array_type=arr_type,
        spacing_wavelengths=d_lam,
    )


def render_beamforming_page(config: WirelessSystemConfig) -> None:
    """Render Page 5: Beamforming Simulation."""
    st.header("Beamforming Simulation")
    st.markdown(
        "Configure ULA/UPA antenna arrays, steer beams toward target users, suppress "
        "interferers, and compare Conventional, Phase-Shift, MRT, Zero-Forcing, and MMSE beamforming."
    )

    link_m = SixGWirelessEngine().evaluate_point_link(config)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        arr_type = st.selectbox("Array Geometry", ["ULA", "UPA"], index=0, key="bf_array_type")
        n_ant = int(st.select_slider("Antenna Elements (N)", options=[2, 4, 8, 16, 32], value=8, key="bf_n"))
    with c2:
        algo = st.selectbox("Beamforming Algorithm", list(VALID_BF_ALGORITHMS), index=5, key="bf_algo")
        d_lam = float(st.slider("Element Spacing (d / λ)", 0.25, 1.0, 0.5, 0.05, key="bf_dlam"))
    with c3:
        target_az = float(st.slider("Target Beam Azimuth (deg)", -75.0, 75.0, 20.0, 1.0, key="bf_az"))
        target_el = float(st.slider("Target Elevation (deg, UPA)", -45.0, 45.0, 0.0, 1.0, key="bf_el"))
    with c4:
        int_az1 = float(st.slider("Interferer 1 Angle (deg)", -80.0, 80.0, -35.0, 1.0, key="bf_int1"))
        int_az2 = float(st.slider("Interferer 2 Angle (deg)", -80.0, 80.0, 45.0, 1.0, key="bf_int2"))
        phase_bits = int(st.slider("Phase-Shifter Bits", 2, 6, 4, 1, key="bf_pbits"))

    res = _cached_beamforming(
        algo, n_ant, arr_type, d_lam, config.transmitter.carrier_frequency_ghz,
        target_az, target_el, int_az1, int_az2,
        config.transmitter.tx_power_dbm, link_m.total_path_loss_db, link_m.noise_power_dbm,
        phase_bits,
    )
    m = res.metrics

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Main Lobe", f"{m.main_lobe_azimuth_deg:.1f}°", delta=f"Target: {m.target_azimuth_deg:.1f}°", delta_color="off")
    k2.metric("3-dB Beamwidth", f"{m.beamwidth_3db_deg:.2f}°")
    k3.metric("Side-Lobe Level", f"{m.sidelobe_level_db:.2f} dB")
    k4.metric("Array Gain", f"{m.array_gain_db:.2f} dBi")
    k5.metric("Output SINR", f"{m.sinr_db:.2f} dB", delta=f"SNR: {m.snr_db:.2f} dB", delta_color="off")

    g1, g2 = st.columns(2)
    with g1:
        st.plotly_chart(
            plot_polar_beam_pattern(res.all_patterns_df, algo, target_az, (int_az1, int_az2)),
            width="stretch",
        )
    with g2:
        st.plotly_chart(
            plot_cartesian_beam_pattern(res.all_patterns_df, algo, target_az, (int_az1, int_az2)),
            width="stretch",
        )

    st.plotly_chart(plot_beamforming_sinr_comparison(res.comparison_df), width="stretch")
    st.dataframe(res.comparison_df.round(3), width="stretch", hide_index=True)


def render_integrated_mimo_bf_page(config: WirelessSystemConfig) -> None:
    """Render Page 6: Integrated MIMO + Beamforming Simulation."""
    st.header("Integrated MIMO + Beamforming Simulation")
    st.markdown(
        "Evaluates the combined transmission equation $\\mathbf{y} = \\mathbf{H}\\mathbf{W}\\mathbf{s} + \\mathbf{n}$ "
        "under consistent RF power and bandwidth across four fair reference architectures."
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        nt = int(st.select_slider("Tx Antennas (Nt)", options=[2, 4, 8, 16], value=8, key="int_nt"))
        nr = int(st.select_slider("Rx Antennas (Nr)", options=[2, 4, 8, 16], value=8, key="int_nr"))
    with c2:
        max_streams = min(nt, nr)
        ns = int(st.slider("Data Streams (Ns)", min_value=1, max_value=max_streams, value=min(4, max_streams), key="int_ns"))
        ch_model = st.selectbox("Channel Model", ["Rayleigh", "Rician", "AWGN"], index=0, key="int_ch")
    with c3:
        bf_algo = st.selectbox("Beamforming Algorithm", ["MMSE", "Zero-Forcing", "MRT", "Conventional", "Phase-Shift"], index=0, key="int_bf")
        arr_type = st.selectbox("Array Type", ["ULA", "UPA"], index=0, key="int_arr")
    with c4:
        target_az = float(st.slider("Beam Direction (deg)", -70.0, 70.0, 20.0, 1.0, key="int_az"))
        int_az1 = float(st.slider("Interferer Azimuth (deg)", -80.0, 80.0, -35.0, 1.0, key="int_i1"))

    run_btn = st.button("Run Integrated Simulation", type="primary", key="run_int_mimo_bf_btn")
    active_cfg = config.model_copy(update={"mimo": config.mimo.model_copy(update={"channel_model": ch_model})})
    if run_btn:
        _cached_integrated_mimo_bf.clear()

    with st.spinner("Running integrated MIMO + Beamforming simulation..."):
        res = _cached_integrated_mimo_bf(
            json.dumps(active_cfg.model_dump(), sort_keys=True),
            nt, nr, ns, bf_algo, target_az, int_az1, 45.0, arr_type, 0.5,
        )

    sm = res.selected_metrics
    st.success(
        f"Integrated Simulation Completed | {nt}×{nr} MIMO ({ns} streams) + {bf_algo} BF | "
        f"Capacity: {sm.capacity_gbps:.3f} Gbps | SINR: {sm.sinr_db:.2f} dB"
    )

    st.plotly_chart(plot_integrated_block_diagram(nt, nr, ns, bf_algo, ch_model), width="stretch")

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Integrated Capacity", f"{sm.capacity_gbps:.3f} Gbps")
    k2.metric("Spectral Efficiency", f"{sm.spectral_efficiency_bps_hz:.2f} bps/Hz")
    k3.metric("Effective Throughput", f"{sm.effective_throughput_gbps:.3f} Gbps")
    k4.metric("SINR / SNR", f"{sm.sinr_db:.2f} / {sm.snr_db:.2f} dB")
    k5.metric("BER", f"{sm.ber:.2e}")

    r1, r2 = st.columns(2)
    with r1:
        st.plotly_chart(plot_integrated_capacity_throughput(res.comparison_df), width="stretch")
    with r2:
        st.plotly_chart(plot_integrated_snr_sinr(res.comparison_df), width="stretch")

    r3, r4 = st.columns(2)
    with r3:
        st.plotly_chart(plot_integrated_ber_comparison(res.comparison_df), width="stretch")
    with r4:
        st.plotly_chart(plot_mimo_antenna_diagram(nt, nr, res.channel_matrix), width="stretch")

    r5, r6 = st.columns(2)
    with r5:
        st.plotly_chart(plot_channel_matrix_heatmap(res.channel_matrix, ch_model), width="stretch")
    with r6:
        st.plotly_chart(plot_tx_rx_constellation(res.tx_symbols_sample, res.rx_symbols_sample, f"{bf_algo} + MMSE"), width="stretch")

    st.dataframe(res.comparison_df.round(4), width="stretch", hide_index=True)
