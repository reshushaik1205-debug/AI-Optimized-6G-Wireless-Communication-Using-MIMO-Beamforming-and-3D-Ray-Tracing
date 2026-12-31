"""Interactive Plotly 3D visualizations for Environment & 3D Ray Tracing."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from backend.ray_tracing.environment_3d import MATERIAL_LIBRARY, BuildingObstacle, WirelessEnvironment3D
from backend.ray_tracing.ray_tracer import RayTracingResult


def _add_building_mesh(fig: go.Figure, b: BuildingObstacle) -> None:
    """Add a 3D shaded Mesh3d box for a building obstacle."""
    bmin, bmax = b.min_bounds, b.max_bounds
    x0, y0, z0 = float(bmin[0]), float(bmin[1]), float(bmin[2])
    x1, y1, z1 = float(bmax[0]), float(bmax[1]), float(bmax[2])
    color = MATERIAL_LIBRARY[b.material].color

    vx = [x0, x1, x1, x0, x0, x1, x1, x0]
    vy = [y0, y0, y1, y1, y0, y0, y1, y1]
    vz = [z0, z0, z0, z0, z1, z1, z1, z1]
    # 12 triangles forming a closed box
    i = [0, 0, 4, 4, 0, 0, 1, 1, 2, 2, 3, 3]
    j = [1, 2, 5, 6, 1, 5, 2, 6, 3, 7, 0, 4]
    k = [2, 3, 6, 7, 5, 4, 6, 5, 7, 6, 4, 7]

    fig.add_trace(
        go.Mesh3d(
            x=vx,
            y=vy,
            z=vz,
            i=i,
            j=j,
            k=k,
            color=color,
            opacity=0.62,
            name=f"{b.name} ({b.material})",
            hovertemplate=(
                f"<b>{b.name}</b><br>Material: {b.material}<br>"
                f"Size: {b.width_x:.1f}×{b.depth_y:.1f}×{b.height_z:.1f} m<extra></extra>"
            ),
            showlegend=True,
        )
    )


def plot_3d_environment_and_rays(
    env: WirelessEnvironment3D,
    ray_result: RayTracingResult | None = None,
    show_los_guide: bool = True,
) -> go.Figure:
    """Render interactive 3D city/indoor scene, Tx/Rx antennas, and traced rays."""
    fig = go.Figure()

    # Ground plane
    gx0, gx1 = env.bounds_x
    gy0, gy1 = env.bounds_y
    fig.add_trace(
        go.Mesh3d(
            x=[gx0, gx1, gx1, gx0],
            y=[gy0, gy0, gy1, gy1],
            z=[0.0, 0.0, 0.0, 0.0],
            i=[0, 0],
            j=[1, 2],
            k=[2, 3],
            color="#e5e7e9",
            opacity=0.8,
            name="Ground Plane",
            hoverinfo="skip",
        )
    )

    # Road strip
    ry0, ry1 = env.road_y_range
    fig.add_trace(
        go.Mesh3d(
            x=[gx0, gx1, gx1, gx0],
            y=[ry0, ry0, ry1, ry1],
            z=[0.02, 0.02, 0.02, 0.02],
            i=[0, 0],
            j=[1, 2],
            k=[2, 3],
            color="#5d6d7e",
            opacity=0.75,
            name="Road Corridor",
            hoverinfo="skip",
        )
    )

    for b in env.obstacles:
        _add_building_mesh(fig, b)

    # Tx & Rx markers
    tx = env.tx_vec
    rx = env.rx_vec
    fig.add_trace(
        go.Scatter3d(
            x=[tx[0]],
            y=[tx[1]],
            z=[tx[2]],
            mode="markers+text",
            text=["Tx"],
            textposition="top center",
            name=f"Transmitter ({tx[0]:.1f}, {tx[1]:.1f}, {tx[2]:.1f})",
            marker=dict(size=8, color="#1f77b4", symbol="diamond"),
        )
    )
    fig.add_trace(
        go.Scatter3d(
            x=[rx[0]],
            y=[rx[1]],
            z=[rx[2]],
            mode="markers+text",
            text=["Rx"],
            textposition="top center",
            name=f"Receiver ({rx[0]:.1f}, {rx[1]:.1f}, {rx[2]:.1f})",
            marker=dict(size=8, color="#d62728", symbol="circle"),
        )
    )

    if ray_result is None:
        if show_los_guide:
            los = env.check_line_of_sight()
            fig.add_trace(
                go.Scatter3d(
                    x=[tx[0], rx[0]],
                    y=[tx[1], rx[1]],
                    z=[tx[2], rx[2]],
                    mode="lines",
                    name="LoS Clear" if los.is_los else "Blocked LoS",
                    line=dict(
                        color="#2ca02c" if los.is_los else "#d62728",
                        width=5,
                        dash="solid" if los.is_los else "dash",
                    ),
                )
            )
    else:
        refl_pts_x, refl_pts_y, refl_pts_z, refl_labels = [], [], [], []
        for ray in ray_result.rays:
            pts = np.vstack(ray.waypoints)
            if ray.order == 0:
                color, dash, width = "#2ca02c", "solid", 5
            elif ray.order == 1:
                color, dash, width = "#ff7f0e", "dash", 3.5
            else:
                color, dash, width = "#9467bd", "dot", 2.5

            fig.add_trace(
                go.Scatter3d(
                    x=pts[:, 0],
                    y=pts[:, 1],
                    z=pts[:, 2],
                    mode="lines",
                    name=f"Ray {ray.ray_id}: {ray.path_type} ({ray.received_power_dbm:.1f} dBm)",
                    line=dict(color=color, width=width, dash=dash),
                    hovertemplate=(
                        f"<b>Ray {ray.ray_id} ({ray.path_type})</b><br>"
                        f"Length: {ray.path_length_m:.2f} m<br>"
                        f"Delay: {ray.delay_ns:.2f} ns<br>"
                        f"Rx Power: {ray.received_power_dbm:.2f} dBm<extra></extra>"
                    ),
                )
            )
            for idx_w in range(1, len(ray.waypoints) - 1):
                wp = ray.waypoints[idx_w]
                refl_pts_x.append(float(wp[0]))
                refl_pts_y.append(float(wp[1]))
                refl_pts_z.append(float(wp[2]))
                refl_labels.append(ray.reflection_surfaces[idx_w - 1])

        if refl_pts_x:
            fig.add_trace(
                go.Scatter3d(
                    x=refl_pts_x,
                    y=refl_pts_y,
                    z=refl_pts_z,
                    mode="markers",
                    name="Reflection Points",
                    text=refl_labels,
                    marker=dict(size=5, color="#f1c40f", symbol="cross"),
                    hovertemplate="Reflection on %{text}<extra></extra>",
                )
            )

    fig.update_layout(
        title="3D Wireless Propagation Environment & Ray Paths",
        scene=dict(
            xaxis_title="X (m)",
            yaxis_title="Y (m)",
            zaxis_title="Height Z (m)",
            aspectmode="data",
        ),
        template="plotly_white",
        height=540,
        margin=dict(l=10, r=10, t=50, b=10),
    )
    return fig


def plot_power_delay_profile(pdp_df: pd.DataFrame) -> go.Figure:
    """Plot stem-style Power Delay Profile (Received Power dBm vs. Propagation Delay ns)."""
    fig = go.Figure()
    if pdp_df.empty:
        fig.update_layout(title="Power Delay Profile (No Valid Propagation Paths)", template="plotly_white", height=360)
        return fig

    floor_dbm = min(float(pdp_df["received_power_dbm"].min()) - 15.0, -140.0)
    for _, row in pdp_df.iterrows():
        fig.add_trace(
            go.Scatter(
                x=[row["delay_ns"], row["delay_ns"]],
                y=[floor_dbm, row["received_power_dbm"]],
                mode="lines",
                line=dict(color="#1f77b4" if row["order"] == 0 else "#ff7f0e", width=2.5),
                showlegend=False,
                hoverinfo="skip",
            )
        )
    fig.add_trace(
        go.Scatter(
            x=pdp_df["delay_ns"],
            y=pdp_df["received_power_dbm"],
            mode="markers",
            name="Multipath Taps",
            marker=dict(size=9, color="#d62728"),
            text=pdp_df["surfaces"],
            hovertemplate="Delay: %{x:.2f} ns<br>Power: %{y:.2f} dBm<br>Path: %{text}<extra></extra>",
        )
    )
    fig.update_layout(
        title="Multipath Power Delay Profile (PDP)",
        xaxis_title="Propagation Delay (ns)",
        yaxis_title="Ray Received Power (dBm)",
        template="plotly_white",
        height=370,
        margin=dict(l=55, r=25, t=55, b=50),
    )
    return fig


def plot_rt_scenario_comparison(scenario_df: pd.DataFrame) -> go.Figure:
    """Compare MIMO Capacity & SNR across the 5 ray-traced propagation scenarios."""
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=scenario_df["scenario"],
            y=scenario_df["mimo_capacity_gbps"],
            name="Ray-Traced MIMO Capacity (Gbps)",
            marker_color="#1f77b4",
        )
    )
    fig.add_trace(
        go.Bar(
            x=scenario_df["scenario"],
            y=scenario_df["snr_bf_db"],
            name="Beamformed SNR (dB)",
            marker_color="#2ca02c",
        )
    )
    fig.update_layout(
        title="Ray-Traced Scenario Comparison (Capacity & Beamformed SNR)",
        xaxis_title="Propagation Scenario",
        yaxis_title="Value (Gbps / dB)",
        barmode="group",
        template="plotly_white",
        height=400,
        margin=dict(l=55, r=25, t=55, b=75),
    )
    return fig
