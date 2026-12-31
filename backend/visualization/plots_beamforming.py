"""Interactive Plotly visualizations for Module 3: Antenna Arrays & Beamforming."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go


def plot_polar_beam_pattern(
    all_patterns_df: pd.DataFrame,
    selected_algorithm: str,
    target_azimuth_deg: float,
    interferer_azimuths_deg: list[float] | tuple[float, ...],
) -> go.Figure:
    """Plot polar radiation pattern (normalized dB, clipped at -40 dB)."""
    fig = go.Figure()
    angles = all_patterns_df["angle_deg"]

    for col in all_patterns_df.columns:
        if col == "angle_deg":
            continue
        is_sel = col == selected_algorithm
        r_vals = all_patterns_df[col].clip(lower=-40.0)
        fig.add_trace(
            go.Scatterpolar(
                r=r_vals,
                theta=angles,
                mode="lines",
                name=col,
                line=dict(width=3.0 if is_sel else 1.5, dash="solid" if is_sel else "dot"),
                opacity=1.0 if is_sel else 0.65,
            )
        )

    fig.add_trace(
        go.Scatterpolar(
            r=[-40.0, 0.0],
            theta=[target_azimuth_deg, target_azimuth_deg],
            mode="lines",
            name=f"Target ({target_azimuth_deg:.0f}°)",
            line=dict(color="#2ca02c", width=2.2, dash="dash"),
        )
    )
    for idx, int_az in enumerate(interferer_azimuths_deg):
        fig.add_trace(
            go.Scatterpolar(
                r=[-40.0, 0.0],
                theta=[int_az, int_az],
                mode="lines",
                name=f"Interferer {idx+1} ({int_az:.0f}°)",
                line=dict(color="#d62728", width=1.8, dash="dashdot"),
            )
        )

    fig.update_layout(
        title=f"Polar Beam Pattern — {selected_algorithm} (Normalized Gain, dB)",
        polar=dict(
            sector=[-90, 90],
            radialaxis=dict(range=[-40, 2], tickvals=[-40, -30, -20, -10, -3, 0]),
            angularaxis=dict(direction="clockwise", rotation=90),
        ),
        template="plotly_white",
        height=440,
        margin=dict(l=40, r=40, t=60, b=40),
    )
    return fig


def plot_cartesian_beam_pattern(
    all_patterns_df: pd.DataFrame,
    selected_algorithm: str,
    target_azimuth_deg: float,
    interferer_azimuths_deg: list[float] | tuple[float, ...],
) -> go.Figure:
    """Plot Cartesian array factor (dB) vs. azimuth angle (-90° to +90°)."""
    fig = go.Figure()
    angles = all_patterns_df["angle_deg"]

    for col in all_patterns_df.columns:
        if col == "angle_deg":
            continue
        is_sel = col == selected_algorithm
        fig.add_trace(
            go.Scatter(
                x=angles,
                y=all_patterns_df[col].clip(lower=-40.0),
                mode="lines",
                name=col,
                line=dict(width=3.0 if is_sel else 1.5, dash="solid" if is_sel else "dot"),
                opacity=1.0 if is_sel else 0.7,
            )
        )

    fig.add_vline(
        x=target_azimuth_deg,
        line_dash="dash",
        line_color="#2ca02c",
        annotation_text="Target",
    )
    for int_az in interferer_azimuths_deg:
        fig.add_vline(
            x=int_az,
            line_dash="dashdot",
            line_color="#d62728",
            annotation_text="Interferer",
        )

    fig.update_layout(
        title="Cartesian Array Factor vs. Azimuth Angle",
        xaxis_title="Azimuth Angle (deg)",
        yaxis_title="Normalized Gain (dB)",
        yaxis=dict(range=[-42, 3]),
        template="plotly_white",
        hovermode="x unified",
        height=410,
        margin=dict(l=55, r=25, t=55, b=50),
    )
    return fig


def plot_beamforming_sinr_comparison(comparison_df: pd.DataFrame) -> go.Figure:
    """Compare SNR, SINR, and array gain across beamforming algorithms."""
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=comparison_df["algorithm"],
            y=comparison_df["array_gain_db"],
            name="Array Gain (dB)",
            marker_color="#1f77b4",
        )
    )
    fig.add_trace(
        go.Bar(
            x=comparison_df["algorithm"],
            y=comparison_df["snr_db"],
            name="SNR (dB)",
            marker_color="#2ca02c",
        )
    )
    fig.add_trace(
        go.Bar(
            x=comparison_df["algorithm"],
            y=comparison_df["sinr_db"],
            name="SINR (dB)",
            marker_color="#ff7f0e",
        )
    )
    fig.update_layout(
        title="Beamforming Performance Comparison (Gain, SNR & SINR)",
        xaxis_title="Beamforming Technique",
        yaxis_title="Power Ratio (dB)",
        barmode="group",
        template="plotly_white",
        height=400,
        margin=dict(l=55, r=25, t=55, b=50),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
    )
    return fig
