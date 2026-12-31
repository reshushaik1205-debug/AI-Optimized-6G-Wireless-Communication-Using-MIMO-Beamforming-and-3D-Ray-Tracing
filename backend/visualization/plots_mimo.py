"""Interactive Plotly visualizations for Module 2: Advanced MIMO System."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go


def plot_mimo_antenna_diagram(num_tx: int, num_rx: int, H: np.ndarray | None = None) -> go.Figure:
    """Plot an interactive Tx-Rx MIMO antenna array and wireless channel link diagram."""
    fig = go.Figure()

    tx_y = np.linspace(-(num_tx - 1) / 2.0, (num_tx - 1) / 2.0, num_tx) if num_tx > 1 else np.array([0.0])
    rx_y = np.linspace(-(num_rx - 1) / 2.0, (num_rx - 1) / 2.0, num_rx) if num_rx > 1 else np.array([0.0])

    # Draw channel links (thin lines for large arrays so diagram stays clean)
    max_gain = float(np.max(np.abs(H))) if H is not None and H.size > 0 else 1.0
    for r_idx, ry in enumerate(rx_y):
        for t_idx, ty in enumerate(tx_y):
            alpha = 0.25
            if H is not None and r_idx < H.shape[0] and t_idx < H.shape[1] and max_gain > 0:
                alpha = 0.12 + 0.55 * (abs(H[r_idx, t_idx]) / max_gain)
            fig.add_trace(
                go.Scatter(
                    x=[0.0, 1.0],
                    y=[float(ty), float(ry)],
                    mode="lines",
                    line=dict(color=f"rgba(31, 119, 180, {alpha:.2f})", width=1.4),
                    hoverinfo="skip",
                    showlegend=False,
                )
            )

    fig.add_trace(
        go.Scatter(
            x=np.zeros(num_tx),
            y=tx_y,
            mode="markers+text",
            name=f"Tx Antennas ({num_tx})",
            text=[f"Tx{i+1}" for i in range(num_tx)] if num_tx <= 16 else None,
            textposition="middle left",
            marker=dict(size=13, color="#1f77b4", symbol="triangle-right"),
            hovertemplate="Transmitter %{text}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=np.ones(num_rx),
            y=rx_y,
            mode="markers+text",
            name=f"Rx Antennas ({num_rx})",
            text=[f"Rx{i+1}" for i in range(num_rx)] if num_rx <= 16 else None,
            textposition="middle right",
            marker=dict(size=13, color="#d62728", symbol="triangle-left"),
            hovertemplate="Receiver %{text}<extra></extra>",
        )
    )

    fig.update_layout(
        title=f"MIMO Antenna & Channel Topology ({num_tx}×{num_rx})",
        template="plotly_white",
        height=390,
        margin=dict(l=40, r=40, t=55, b=35),
        xaxis=dict(
            showgrid=False,
            zeroline=False,
            tickvals=[0.0, 1.0],
            ticktext=["Transmitter Array (Tx)", "Receiver Array (Rx)"],
            range=[-0.35, 1.35],
        ),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False, title="Antenna Element Index"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
    )
    return fig


def plot_channel_matrix_heatmap(H: np.ndarray, channel_model: str) -> go.Figure:
    """Plot magnitude heatmap |h_{i,j}| of the generated complex MIMO channel matrix H."""
    mag = np.abs(H)
    nr, nt = H.shape
    fig = go.Figure(
        data=go.Heatmap(
            z=mag,
            x=[f"Tx {j+1}" for j in range(nt)],
            y=[f"Rx {i+1}" for i in range(nr)],
            colorscale="Viridis",
            colorbar=dict(title="|h_ij|"),
            hovertemplate="Rx: %{y}<br>Tx: %{x}<br>|h|: %{z:.3f}<extra></extra>",
        )
    )
    fig.update_layout(
        title=f"MIMO Channel Matrix Magnitude |H| ({nr}×{nt}, {channel_model})",
        template="plotly_white",
        height=390,
        margin=dict(l=55, r=25, t=55, b=50),
    )
    return fig


def plot_tx_rx_constellation(
    tx_symbols: np.ndarray,
    rx_equalized_symbols: np.ndarray,
    detector_name: str,
) -> go.Figure:
    """Plot transmitted vs. equalized received QPSK I/Q constellation scatter."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=np.real(rx_equalized_symbols),
            y=np.imag(rx_equalized_symbols),
            mode="markers",
            name=f"Equalized Rx ({detector_name})",
            marker=dict(size=5, color="rgba(31, 119, 180, 0.55)"),
            hovertemplate="I: %{x:.3f}<br>Q: %{y:.3f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=np.real(tx_symbols),
            y=np.imag(tx_symbols),
            mode="markers",
            name="Ideal Transmitted QPSK",
            marker=dict(size=10, color="#d62728", symbol="x"),
            hovertemplate="Ideal I: %{x:.3f}<br>Ideal Q: %{y:.3f}<extra></extra>",
        )
    )
    fig.update_layout(
        title=f"Transmitted vs. Equalized Received Signal Constellation ({detector_name})",
        xaxis_title="In-Phase (I)",
        yaxis_title="Quadrature (Q)",
        template="plotly_white",
        height=390,
        margin=dict(l=55, r=25, t=55, b=50),
        yaxis=dict(scaleanchor="x", scaleratio=1),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
    )
    return fig


def plot_mimo_capacity_vs_snr(antenna_snr_df: pd.DataFrame) -> go.Figure:
    """Plot MIMO ergodic channel capacity (Gbps) vs. SNR (dB) across SISO to 16x16."""
    fig = go.Figure()
    for label, grp in antenna_snr_df.groupby("config_label", sort=False):
        fig.add_trace(
            go.Scatter(
                x=grp["snr_db"],
                y=grp["capacity_gbps"],
                mode="lines+markers",
                name=str(label),
                marker=dict(size=5),
                hovertemplate=f"{label}<br>SNR: %{{x:.1f}} dB<br>Capacity: %{{y:.3f}} Gbps<extra></extra>",
            )
        )
    fig.update_layout(
        title="MIMO Channel Capacity vs. SNR (SISO to 16×16)",
        xaxis_title="SNR (dB)",
        yaxis_title="Ergodic Channel Capacity (Gbps)",
        template="plotly_white",
        hovermode="x unified",
        height=400,
        margin=dict(l=55, r=25, t=55, b=50),
    )
    return fig


def plot_mimo_ber_vs_snr(
    antenna_snr_df: pd.DataFrame,
    detector_df: pd.DataFrame,
) -> go.Figure:
    """Plot log-scale BER vs. SNR comparing ZF vs. MMSE and SISO vs. MIMO."""
    fig = go.Figure()
    for det_label, grp in detector_df.groupby("detector", sort=False):
        fig.add_trace(
            go.Scatter(
                x=grp["snr_db"],
                y=grp["ber"],
                mode="lines+markers",
                name=str(det_label),
                marker=dict(size=6),
                hovertemplate=f"{det_label}<br>SNR: %{{x:.1f}} dB<br>BER: %{{y:.2e}}<extra></extra>",
            )
        )
    siso_df = antenna_snr_df[antenna_snr_df["config_label"] == "SISO (1x1)"]
    if not siso_df.empty:
        fig.add_trace(
            go.Scatter(
                x=siso_df["snr_db"],
                y=siso_df["ber"],
                mode="lines+markers",
                name="SISO (1x1) Baseline",
                line=dict(dash="dash", color="#7f7f7f"),
                marker=dict(size=5),
                hovertemplate="SISO (1x1)<br>SNR: %{x:.1f} dB<br>BER: %{y:.2e}<extra></extra>",
            )
        )
    fig.update_layout(
        title="Bit Error Rate (BER) vs. SNR — ZF vs. MMSE & SISO",
        xaxis_title="SNR (dB)",
        yaxis_title="Bit Error Rate (BER, log scale)",
        yaxis_type="log",
        template="plotly_white",
        hovermode="x unified",
        height=400,
        margin=dict(l=55, r=25, t=55, b=50),
    )
    return fig


def plot_throughput_vs_antenna_count(antenna_scaling_df: pd.DataFrame, snr_db: float) -> go.Figure:
    """Plot channel capacity & effective QPSK throughput vs. antenna count (1x1 to 16x16)."""
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=antenna_scaling_df["config_label"],
            y=antenna_scaling_df["capacity_gbps"],
            name="Shannon MIMO Capacity (Gbps)",
            marker_color="#1f77b4",
            hovertemplate="%{x}<br>Capacity: %{y:.3f} Gbps<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            x=antenna_scaling_df["config_label"],
            y=antenna_scaling_df["effective_throughput_gbps"],
            name="Effective QPSK Throughput (Gbps)",
            marker_color="#2ca02c",
            hovertemplate="%{x}<br>Effective Throughput: %{y:.3f} Gbps<extra></extra>",
        )
    )
    fig.update_layout(
        title=f"Capacity & Throughput vs. Antenna Count (at SNR = {snr_db:.2f} dB)",
        xaxis_title="Antenna Configuration",
        yaxis_title="Data Rate (Gbps)",
        barmode="group",
        template="plotly_white",
        height=400,
        margin=dict(l=55, r=25, t=55, b=50),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
    )
    return fig


def plot_siso_vs_mimo_channel_comparison(
    channel_df: pd.DataFrame,
    nt: int,
    nr: int,
) -> go.Figure:
    """Compare SISO vs. MIMO spectral efficiency across Rayleigh, Rician, and AWGN channels."""
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=channel_df["channel_condition"],
            y=channel_df["siso_se_bps_hz"],
            name="SISO (1×1)",
            marker_color="#9467bd",
            hovertemplate="%{x}<br>SISO SE: %{y:.2f} bps/Hz<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            x=channel_df["channel_condition"],
            y=channel_df["mimo_se_bps_hz"],
            name=f"MIMO ({nt}×{nr})",
            marker_color="#ff7f0e",
            hovertemplate=f"%{{x}}<br>MIMO ({nt}×{nr}) SE: %{{y:.2f}} bps/Hz<extra></extra>",
        )
    )
    fig.update_layout(
        title=f"SISO vs. {nt}×{nr} MIMO Spectral Efficiency Across Channel Conditions",
        xaxis_title="Channel Condition",
        yaxis_title="Spectral Efficiency (bits/s/Hz)",
        barmode="group",
        template="plotly_white",
        height=400,
        margin=dict(l=55, r=25, t=55, b=50),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
    )
    return fig
