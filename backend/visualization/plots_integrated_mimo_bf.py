"""Interactive Plotly visualizations for Prompt 6: Integrated MIMO + Beamforming."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go


def plot_integrated_block_diagram(
    num_tx: int,
    num_rx: int,
    num_streams: int,
    bf_algorithm: str,
    channel_model: str,
) -> go.Figure:
    """Plot a clean system block diagram for y = H * W * s + n."""
    fig = go.Figure()
    blocks = [
        (0.5, 0.5, f"Data Streams<br><b>s</b> ({num_streams}×1)", "#1f77b4"),
        (2.0, 0.5, f"Beamforming<br><b>W</b> ({num_tx}×{num_streams})<br>{bf_algorithm}", "#ff7f0e"),
        (3.5, 0.5, f"Tx Array<br>{num_tx} Antennas", "#2ca02c"),
        (5.0, 0.5, f"MIMO Channel<br><b>H</b> ({num_rx}×{num_tx})<br>{channel_model}", "#9467bd"),
        (6.5, 0.5, f"Rx Array + MMSE<br>{num_rx} Antennas<br><b>y = HWs + n</b>", "#d62728"),
    ]
    for idx in range(len(blocks) - 1):
        fig.add_trace(
            go.Scatter(
                x=[blocks[idx][0] + 0.45, blocks[idx + 1][0] - 0.45],
                y=[0.5, 0.5],
                mode="lines+markers",
                line=dict(color="#444444", width=2.5),
                marker=dict(symbol="arrow-right", size=10),
                showlegend=False,
                hoverinfo="skip",
            )
        )
    for x, y, text, color in blocks:
        fig.add_shape(
            type="rect",
            x0=x - 0.45,
            y0=0.22,
            x1=x + 0.45,
            y1=0.78,
            fillcolor=color,
            opacity=0.18,
            line=dict(color=color, width=2),
        )
        fig.add_annotation(x=x, y=y, text=text, showarrow=False, font=dict(size=12))

    fig.update_layout(
        title="Integrated Transmitter–Receiver Signal Flow (y = HWs + n)",
        xaxis=dict(range=[-0.1, 7.1], showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(range=[0.0, 1.0], showgrid=False, zeroline=False, showticklabels=False),
        template="plotly_white",
        height=240,
        margin=dict(l=15, r=15, t=45, b=15),
    )
    return fig


def plot_integrated_capacity_throughput(df: pd.DataFrame) -> go.Figure:
    """Compare Capacity and Effective Throughput across the 4 integrated scenarios."""
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=df["scenario"],
            y=df["capacity_gbps"],
            name="Channel Capacity (Gbps)",
            marker_color="#1f77b4",
        )
    )
    fig.add_trace(
        go.Bar(
            x=df["scenario"],
            y=df["throughput_gbps"],
            name="Effective Throughput (Gbps)",
            marker_color="#2ca02c",
        )
    )
    fig.update_layout(
        title="Capacity & Throughput Comparison Across Scenarios",
        xaxis_title="Transmission Architecture",
        yaxis_title="Data Rate (Gbps)",
        barmode="group",
        template="plotly_white",
        height=390,
        margin=dict(l=55, r=25, t=55, b=65),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
    )
    return fig


def plot_integrated_ber_comparison(df: pd.DataFrame) -> go.Figure:
    """Compare Bit Error Rate (log scale) across the 4 integrated scenarios."""
    fig = go.Figure(
        data=go.Bar(
            x=df["scenario"],
            y=df["ber"],
            marker_color=["#7f7f7f", "#9467bd", "#ff7f0e", "#2ca02c"],
            text=[f"{v:.2e}" for v in df["ber"]],
            textposition="auto",
        )
    )
    fig.update_layout(
        title="Bit Error Rate (BER) Comparison",
        xaxis_title="Transmission Architecture",
        yaxis_title="BER (log scale)",
        yaxis_type="log",
        template="plotly_white",
        height=380,
        margin=dict(l=55, r=25, t=55, b=65),
    )
    return fig


def plot_integrated_snr_sinr(df: pd.DataFrame) -> go.Figure:
    """Compare effective SNR and SINR across the 4 integrated scenarios."""
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=df["scenario"],
            y=df["snr_db"],
            name="Effective SNR (dB)",
            marker_color="#17becf",
        )
    )
    fig.add_trace(
        go.Bar(
            x=df["scenario"],
            y=df["sinr_db"],
            name="Effective SINR (dB)",
            marker_color="#d62728",
        )
    )
    fig.update_layout(
        title="SNR & SINR Comparison Across Scenarios",
        xaxis_title="Transmission Architecture",
        yaxis_title="Ratio (dB)",
        barmode="group",
        template="plotly_white",
        height=380,
        margin=dict(l=55, r=25, t=55, b=65),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
    )
    return fig
