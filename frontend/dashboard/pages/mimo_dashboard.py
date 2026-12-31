"""Streamlit dashboard page for Module 2: Advanced MIMO Wireless Communication."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import streamlit as st

from backend.simulation.config import WirelessSystemConfig
from backend.visualization.plots_mimo import (
    plot_channel_matrix_heatmap,
    plot_mimo_antenna_diagram,
    plot_mimo_ber_vs_snr,
    plot_mimo_capacity_vs_snr,
    plot_siso_vs_mimo_channel_comparison,
    plot_throughput_vs_antenna_count,
    plot_tx_rx_constellation,
)
from backend.wireless.mimo_system import MIMOEngine, MIMOSimulationResult

MIMO_PRESETS: dict[str, tuple[int, int]] = {
    "SISO (1×1)": (1, 1),
    "2×2 MIMO": (2, 2),
    "4×4 MIMO": (4, 4),
    "8×8 MIMO": (8, 8),
    "16×16 MIMO": (16, 16),
    "Custom (Nt × Nr)": (4, 4),
}


@st.cache_data(show_spinner=False)
def _cached_mimo_simulation(config_json: str) -> MIMOSimulationResult:
    cfg = WirelessSystemConfig.model_validate_json(config_json)
    return MIMOEngine().run_mimo_suite(cfg)


def render_mimo_dashboard(base_config: WirelessSystemConfig) -> None:
    """Render the interactive MIMO Simulation section inside the Streamlit dashboard."""
    st.header("MIMO Simulation")
    st.markdown(
        """
        Models multi-antenna **Spatial Multiplexing** and **Diversity** systems over complex-valued
        Rayleigh, Rician (with configurable $K$-factor), and AWGN channels ($\\mathbf{y} = \\mathbf{H}\\mathbf{x} + \\mathbf{n}$),
        using Zero-Forcing (ZF) and MMSE linear detection alongside numerically stable log-determinant
        MIMO channel capacity.
        """
    )

    with st.expander("MIMO Modelling Assumptions", expanded=False):
        st.markdown(
            """
            - **Power Normalization:** Total transmit power across active streams is normalized to unity
              ($\\mathbb{E}[\\|\\mathbf{x}\\|^2] = 1$) and fading matrices satisfy $\\mathbb{E}[|h_{i,j}|^2] = 1$,
              consistent with $C = B \\log_2 \\det(\\mathbf{I} + \\frac{\\text{SNR}}{N_t}\\mathbf{H}\\mathbf{H}^H)$.
            - **Spatial Multiplexing Streams:** Transmits $N_s = \\min(N_t, N_r)$ independent Gray-QPSK streams;
              **Diversity Mode** uses MRC ($N_t=1$), Alamouti STBC ($N_t=2$), or dominant SVD eigenmode ($N_t>2$).
            - **Link-Budget Coupling:** By default, operating SNR and received power reuse the Phase 1 RF link budget
              from the sidebar; manual SNR override is also available for sweep exploration.
            """
        )

    # Interactive MIMO configuration panel
    st.subheader("1. Antenna, Channel & Detector Configuration")
    c_a, c_b, c_c, c_d = st.columns(4)
    with c_a:
        preset = st.selectbox(
            "MIMO Preset",
            options=list(MIMO_PRESETS.keys()),
            index=2,  # 4x4 MIMO default
            key="mimo_preset",
        )
        default_nt, default_nr = MIMO_PRESETS[preset]
        if preset == "Custom (Nt × Nr)":
            nt = int(
                st.number_input("Tx Antennas (Nt)", min_value=1, max_value=32, value=default_nt, step=1)
            )
            nr = int(
                st.number_input("Rx Antennas (Nr)", min_value=1, max_value=32, value=default_nr, step=1)
            )
        else:
            nt, nr = default_nt, default_nr
            st.caption(f"Active Array: **{nt} Tx × {nr} Rx**")

    with c_b:
        ch_model = st.selectbox(
            "Channel Model",
            options=["Rayleigh", "Rician", "AWGN"],
            index=0,
            key="mimo_channel_model",
        )
        k_factor_db = float(
            st.slider(
                "Rician K-Factor (dB)",
                min_value=-10.0,
                max_value=25.0,
                value=float(base_config.mimo.rician_k_factor_db),
                step=1.0,
                disabled=(ch_model != "Rician"),
                key="mimo_k_factor",
            )
        )

    with c_c:
        tx_mode = st.selectbox(
            "Transmission Technique",
            options=["Spatial Multiplexing", "Diversity"],
            index=0,
            key="mimo_tx_mode",
        )
        detector = st.selectbox(
            "MIMO Detector",
            options=["MMSE", "ZF"],
            index=0,
            disabled=(tx_mode != "Spatial Multiplexing"),
            key="mimo_detector",
        )

    with c_d:
        use_link_snr = st.checkbox(
            "Use Phase 1 Link-Budget SNR",
            value=bool(base_config.mimo.use_link_budget_snr),
            key="mimo_use_link_snr",
        )
        manual_snr_db = float(
            st.slider(
                "Manual Target SNR (dB)",
                min_value=-5.0,
                max_value=35.0,
                value=float(base_config.mimo.manual_snr_db),
                step=1.0,
                disabled=use_link_snr,
                key="mimo_manual_snr",
            )
        )

    mimo_updated = base_config.mimo.model_copy(
        update={
            "num_tx_antennas": nt,
            "num_rx_antennas": nr,
            "channel_model": ch_model,
            "rician_k_factor_db": k_factor_db,
            "transmission_mode": tx_mode,
            "detector_type": detector,
            "use_link_budget_snr": use_link_snr,
            "manual_snr_db": manual_snr_db,
        }
    )
    active_cfg = base_config.model_copy(update={"mimo": mimo_updated})

    run_mimo_clicked = st.button("Run MIMO Simulation", type="primary", key="run_mimo_btn")

    try:
        if run_mimo_clicked:
            _cached_mimo_simulation.clear()
        with st.spinner("Running MIMO channel & detection simulations..."):
            res = _cached_mimo_simulation(json.dumps(active_cfg.model_dump(), sort_keys=True))
    except Exception as exc:
        st.error(f"MIMO Simulation Error: {exc}")
        return

    m = res.metrics
    st.success(
        f"MIMO Simulation Completed | {m.num_tx}×{m.num_rx} ({m.transmission_mode}, "
        f"{m.detector_type}) | Channel: {m.channel_model} | SNR: {m.snr_db:.2f} dB"
    )

    # KPI Metric Cards
    st.subheader("2. MIMO Capacity, Throughput & Error Performance")
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("MIMO Capacity", f"{m.ergodic_capacity_gbps:.3f} Gbps", delta=f"SISO: {m.siso_capacity_gbps:.3f} Gbps", delta_color="off")
    k2.metric("Spectral Efficiency", f"{m.spectral_efficiency_bps_hz:.2f} bps/Hz", delta=f"SISO: {m.siso_spectral_efficiency_bps_hz:.2f}", delta_color="off")
    k3.metric("Spatial Mux Gain", f"{m.spatial_multiplexing_gain:.2f}×", help="Ratio of MIMO ergodic capacity to SISO capacity")
    k4.metric("QPSK BER", f"{m.ber:.2e}")
    k5.metric("Effective Throughput", f"{m.effective_throughput_gbps:.3f} Gbps")
    k6.metric("Rx Signal Power", f"{m.received_power_dbm:.2f} dBm")

    # Row 1: Topology Diagram + Channel Matrix Heatmap + Singular Values
    st.subheader("3. Antenna Topology & Channel Matrix Analysis")
    t1, t2 = st.columns(2)
    with t1:
        st.plotly_chart(
            plot_mimo_antenna_diagram(m.num_tx, m.num_rx, res.sample_channel_matrix),
            width="stretch",
        )
    with t2:
        st.plotly_chart(
            plot_channel_matrix_heatmap(res.sample_channel_matrix, m.channel_model),
            width="stretch",
        )

    # Row 2: Transmitted/Received Signal Constellation + Channel Stats
    st.subheader("4. Transmitted & Received Signal Analysis")
    s1, s2 = st.columns([3, 2])
    with s1:
        det_label = m.detector_type if m.transmission_mode == "Spatial Multiplexing" else "Diversity Combiner"
        st.plotly_chart(
            plot_tx_rx_constellation(res.sample_tx_symbols, res.sample_rx_symbols, det_label),
            width="stretch",
        )
    with s2:
        sv_df = pd.DataFrame(
            {
                "Subchannel Index": [f"λ_{i+1}" for i in range(len(res.singular_values))],
                "Singular Value σ_i": np.round(res.singular_values, 4),
                "Subchannel Gain σ_i²": np.round(res.singular_values ** 2, 4),
            }
        )
        st.markdown(
            f"- **Active Spatial Streams:** `{m.num_spatial_streams}`\n"
            f"- **Avg Element Power Gain:** `{m.avg_channel_gain_linear:.3f}`\n"
            f"- **Mean Condition Number:** `{m.condition_number:.2f}`"
        )
        st.dataframe(sv_df, width="stretch", hide_index=True)

    # Row 3: Capacity vs SNR + BER vs SNR (ZF vs MMSE & SISO)
    st.subheader("5. SISO vs. MIMO & Detector Performance Comparisons")
    p1, p2 = st.columns(2)
    with p1:
        st.plotly_chart(plot_mimo_capacity_vs_snr(res.antenna_snr_sweep_df), width="stretch")
    with p2:
        st.plotly_chart(
            plot_mimo_ber_vs_snr(res.antenna_snr_sweep_df, res.detector_comparison_df),
            width="stretch",
        )

    # Row 4: Throughput vs Antenna Count + Channel Conditions Comparison
    p3, p4 = st.columns(2)
    with p3:
        st.plotly_chart(
            plot_throughput_vs_antenna_count(res.antenna_scaling_df, m.snr_db),
            width="stretch",
        )
    with p4:
        st.plotly_chart(
            plot_siso_vs_mimo_channel_comparison(res.channel_comparison_df, m.num_tx, m.num_rx),
            width="stretch",
        )

    with st.expander("Calculated MIMO Comparison Tables", expanded=False):
        tab_scale, tab_chan, tab_det = st.tabs(
            ["SISO to 16×16 Scaling", "Channel Conditions", "ZF vs. MMSE Sweep"]
        )
        with tab_scale:
            st.dataframe(res.antenna_scaling_df.round(5), width="stretch", hide_index=True)
        with tab_chan:
            st.dataframe(res.channel_comparison_df.round(5), width="stretch", hide_index=True)
        with tab_det:
            st.dataframe(res.detector_comparison_df.round(6), width="stretch", hide_index=True)
