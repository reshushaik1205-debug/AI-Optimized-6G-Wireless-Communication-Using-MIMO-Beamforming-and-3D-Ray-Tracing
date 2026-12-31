"""Interactive Plotly visualizations for the Phase 1 core 6G wireless engine."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go


def _apply_common_layout(fig: go.Figure, title: str, x_title: str, y_title: str) -> go.Figure:
    fig.update_layout(
        title=title,
        xaxis_title=x_title,
        yaxis_title=y_title,
        template="plotly_white",
        hovermode="x unified",
        height=390,
        margin=dict(l=60, r=25, t=60, b=50),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
    )
    return fig


def plot_received_power_vs_distance(
    distance_df: pd.DataFrame,
    current_distance_m: float,
    current_rx_power_dbm: float,
) -> go.Figure:
    """Plot calculated received signal power (dBm) versus Tx-Rx distance (m)."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=distance_df["distance_m"],
            y=distance_df["received_power_dbm"],
            mode="lines",
            name="Received Power (dBm)",
            line=dict(color="#1f77b4", width=2.5),
            hovertemplate="Distance: %{x:.2f} m<br>Rx Power: %{y:.2f} dBm<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[current_distance_m],
            y=[current_rx_power_dbm],
            mode="markers",
            name="Operating Point",
            marker=dict(color="#d62728", size=10, symbol="diamond"),
            hovertemplate="Selected: %{x:.2f} m<br>Rx Power: %{y:.2f} dBm<extra></extra>",
        )
    )
    return _apply_common_layout(
        fig,
        title="1. Received Signal Power vs. Distance",
        x_title="Tx–Rx Distance (m)",
        y_title="Received Power (dBm)",
    )


def plot_snr_vs_distance(
    distance_df: pd.DataFrame,
    current_distance_m: float,
    current_snr_db: float,
) -> go.Figure:
    """Plot calculated Signal-to-Noise Ratio (dB) versus Tx-Rx distance (m)."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=distance_df["distance_m"],
            y=distance_df["snr_db"],
            mode="lines",
            name="SNR (dB)",
            line=dict(color="#2ca02c", width=2.5),
            hovertemplate="Distance: %{x:.2f} m<br>SNR: %{y:.2f} dB<extra></extra>",
        )
    )
    fig.add_hline(
        y=0.0,
        line_dash="dot",
        line_color="#7f7f7f",
        annotation_text="0 dB SNR Threshold",
        annotation_position="bottom right",
    )
    fig.add_trace(
        go.Scatter(
            x=[current_distance_m],
            y=[current_snr_db],
            mode="markers",
            name="Operating Point",
            marker=dict(color="#d62728", size=10, symbol="diamond"),
            hovertemplate="Selected: %{x:.2f} m<br>SNR: %{y:.2f} dB<extra></extra>",
        )
    )
    return _apply_common_layout(
        fig,
        title="2. Signal-to-Noise Ratio (SNR) vs. Distance",
        x_title="Tx–Rx Distance (m)",
        y_title="SNR (dB)",
    )


def plot_path_loss_vs_distance(
    distance_df: pd.DataFrame,
    current_distance_m: float,
    current_fspl_db: float,
    current_total_pl_db: float,
) -> go.Figure:
    """Plot Free-Space Path Loss and Total Distance-Dependent Path Loss vs. distance."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=distance_df["distance_m"],
            y=distance_df["fspl_db"],
            mode="lines",
            name="Standardized FSPL (dB)",
            line=dict(color="#9467bd", width=2.2, dash="dash"),
            hovertemplate="Distance: %{x:.2f} m<br>FSPL: %{y:.2f} dB<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=distance_df["distance_m"],
            y=distance_df["total_path_loss_db"],
            mode="lines",
            name="Total Path Loss (dB)",
            line=dict(color="#ff7f0e", width=2.5),
            hovertemplate="Distance: %{x:.2f} m<br>Total PL: %{y:.2f} dB<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[current_distance_m, current_distance_m],
            y=[current_fspl_db, current_total_pl_db],
            mode="markers",
            name="Operating Point",
            marker=dict(color="#d62728", size=10, symbol="diamond"),
            hovertemplate="Selected: %{x:.2f} m<br>Path Loss: %{y:.2f} dB<extra></extra>",
        )
    )
    return _apply_common_layout(
        fig,
        title="3. Path Loss vs. Distance (FSPL vs. Total Model)",
        x_title="Tx–Rx Distance (m)",
        y_title="Path Loss (dB)",
    )


def plot_capacity_vs_snr(
    snr_df: pd.DataFrame,
    current_snr_db: float,
    current_capacity_gbps: float,
    bandwidth_mhz: float,
) -> go.Figure:
    """Plot theoretical Shannon channel capacity (Gbps) versus SNR (dB)."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=snr_df["snr_db"],
            y=snr_df["capacity_gbps"],
            mode="lines",
            name=f"Shannon Capacity (B = {bandwidth_mhz:.0f} MHz)",
            line=dict(color="#17becf", width=2.5),
            hovertemplate="SNR: %{x:.2f} dB<br>Capacity: %{y:.3f} Gbps<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[current_snr_db],
            y=[current_capacity_gbps],
            mode="markers",
            name="Operating Point",
            marker=dict(color="#d62728", size=10, symbol="diamond"),
            hovertemplate="Selected SNR: %{x:.2f} dB<br>Capacity: %{y:.3f} Gbps<extra></extra>",
        )
    )
    return _apply_common_layout(
        fig,
        title="4. Shannon Channel Capacity vs. SNR",
        x_title="SNR (dB)",
        y_title="Channel Capacity (Gbps)",
    )


def plot_spectral_efficiency_vs_snr(
    snr_df: pd.DataFrame,
    current_snr_db: float,
    current_se_bps_hz: float,
) -> go.Figure:
    """Plot theoretical Shannon spectral efficiency (bits/s/Hz) versus SNR (dB)."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=snr_df["snr_db"],
            y=snr_df["spectral_efficiency_bps_hz"],
            mode="lines",
            name="Spectral Efficiency log2(1 + SNR)",
            line=dict(color="#8c564b", width=2.5),
            hovertemplate="SNR: %{x:.2f} dB<br>SE: %{y:.3f} bits/s/Hz<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[current_snr_db],
            y=[current_se_bps_hz],
            mode="markers",
            name="Operating Point",
            marker=dict(color="#d62728", size=10, symbol="diamond"),
            hovertemplate="Selected SNR: %{x:.2f} dB<br>SE: %{y:.3f} bits/s/Hz<extra></extra>",
        )
    )
    return _apply_common_layout(
        fig,
        title="5. Spectral Efficiency vs. SNR",
        x_title="SNR (dB)",
        y_title="Spectral Efficiency (bits/s/Hz)",
    )


def plot_frequency_vs_path_loss(
    freq_df: pd.DataFrame,
    current_freq_ghz: float,
    current_fspl_db: float,
    current_total_pl_db: float,
    distance_m: float,
) -> go.Figure:
    """Plot carrier frequency (GHz) versus FSPL and total path loss (dB) at fixed distance."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=freq_df["frequency_ghz"],
            y=freq_df["fspl_db"],
            mode="lines",
            name="Standardized FSPL (dB)",
            line=dict(color="#9467bd", width=2.2, dash="dash"),
            hovertemplate="Freq: %{x:.1f} GHz<br>FSPL: %{y:.2f} dB<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=freq_df["frequency_ghz"],
            y=freq_df["total_path_loss_db"],
            mode="lines",
            name="Total Path Loss (dB)",
            line=dict(color="#e377c2", width=2.5),
            hovertemplate="Freq: %{x:.1f} GHz<br>Total PL: %{y:.2f} dB<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[current_freq_ghz, current_freq_ghz],
            y=[current_fspl_db, current_total_pl_db],
            mode="markers",
            name="Operating Frequency",
            marker=dict(color="#d62728", size=10, symbol="diamond"),
            hovertemplate="Selected Freq: %{x:.1f} GHz<br>Path Loss: %{y:.2f} dB<extra></extra>",
        )
    )
    return _apply_common_layout(
        fig,
        title=f"6. Frequency vs. Path Loss (at d = {distance_m:.1f} m)",
        x_title="Carrier Frequency (GHz)",
        y_title="Path Loss (dB)",
    )
